# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end usage of ``dietgpu.learned``: build a model, then code against it.

The codec never builds a probability model. You hand it two tensors:

* ``freqs [K, S]`` -- K distributions over an alphabet of S symbols (int counts
  or float probabilities; float is scaled by 65536 and rounded internally).
* ``indexes [B, N]`` -- which distribution each symbol uses.

This file walks through the four practical ways to produce ``freqs``, from a
plain histogram up to a trainable neural entropy model, and shows the two
consistency rules that decide whether decoding works at all. Every scenario
asserts a lossless round trip and reports the real serialized archive ratio.

The headline lesson (``test_model_quality_decides_ratio``): the archive ratio is
roughly the model's cross-entropy divided by the raw symbol width. A model that
does not fit the data makes the archive LARGER than the input -- an untrained
network is worse than not compressing.

Run under pytest::

    .venv/bin/pytest examples/learned_usage_test.py -v -s

or standalone for a readable report::

    .venv/bin/python examples/learned_usage_test.py
"""

import math

import torch

from dietgpu import learned

DEV = torch.device("cuda:0")

# Ratios collected by the scenarios, printed by main().
REPORT = {}


# ---------------------------------------------------------------------------
# Helpers you can copy into your own pipeline
# ---------------------------------------------------------------------------


def discretized_gaussian_pmf(mu, sigma, lo, hi):
    """PMF of N(mu, sigma**2) integrated over each integer in [lo, hi].

    This is what CompressAI's ``GaussianConditional`` does: the entropy model
    predicts mu/sigma, and the probability of an integer symbol is the mass of
    the unit bin around it. ``mu``/``sigma`` broadcast to [K]; returns [K, S].
    """
    k = torch.arange(lo, hi + 1, device=mu.device, dtype=torch.float32)
    z_hi = (k + 0.5 - mu[..., None]) / (sigma[..., None] * math.sqrt(2.0))
    z_lo = (k - 0.5 - mu[..., None]) / (sigma[..., None] * math.sqrt(2.0))
    return 0.5 * (torch.erf(z_hi) - torch.erf(z_lo))


def to_counts(pmf):
    """Float PMF -> int counts, the form ``init_params`` quantizes internally."""
    return (pmf * 65536.0).round().clamp_min(0).to(torch.int32)


def roundtrip(freqs, symbols, indexes, offsets=None, num_freqs=None, pb=12):
    """Encode, serialize, rebuild the model on a fresh coder, decode.

    This mirrors deployment: the decoder is a different process that only has
    the archive plus the ability to recompute the same PMFs.
    """
    enc = learned.TorchANSInterface(freq_precision=pb, device=DEV)
    enc.init_params(freqs, num_freqs=num_freqs, offsets=offsets)
    stream = enc.encode_with_indexes(symbols, indexes)
    assert torch.equal(enc.decode_with_indexes(stream, indexes), symbols)

    blob = stream.to_bytes()
    assert len(blob) == stream.nbytes()

    dec = learned.TorchANSInterface(freq_precision=pb, device=DEV)
    dec.init_params(freqs, num_freqs=num_freqs, offsets=offsets)
    restored = learned.LearnedStream.from_bytes(blob, device=DEV)
    assert torch.equal(dec.decode_with_indexes(restored, indexes), symbols)
    return len(blob) / (symbols.numel() * 4)


def make_channel_latent(c=32, h=64, w=64):
    """A latent whose channels have very different scales -- worth modelling."""
    scale = torch.linspace(0.3, 3.0, c, device=DEV)[:, None, None]
    return torch.randn(c, h, w, device=DEV) * scale


# ---------------------------------------------------------------------------
# 1. Static histogram: one distribution for the whole tensor
# ---------------------------------------------------------------------------


def test_static_histogram():
    torch.manual_seed(0)
    train = torch.randint(0, 64, (1_000_000,), device=DEV)
    freqs = torch.bincount(train, minlength=64).to(torch.int32).unsqueeze(0)

    symbols = torch.randint(0, 64, (256, 1024), dtype=torch.int32, device=DEV)
    indexes = torch.zeros_like(symbols)  # every symbol uses distribution 0
    ratio = roundtrip(freqs, symbols, indexes)
    assert ratio < 0.3, ratio
    REPORT["static"] = ratio


# ---------------------------------------------------------------------------
# 2. Context-conditional empirical model: one distribution per channel
# ---------------------------------------------------------------------------


def test_per_channel_context():
    torch.manual_seed(0)
    c, h, w = 32, 64, 64
    q = make_channel_latent(c, h, w).round().clamp(-64, 63).to(torch.int32) + 64
    s = 128
    # +1 smoothing so symbols absent from the sample still get a slot.
    freqs = (
        torch.stack(
            [torch.bincount(q[i].reshape(-1), minlength=s) for i in range(c)]
        ).to(torch.int32)
        + 1
    )

    symbols = q.reshape(1, -1)
    indexes = (
        torch.arange(c, device=DEV)
        .repeat_interleave(h * w)
        .unsqueeze(0)
        .to(torch.int32)
    )
    ratio = roundtrip(freqs, symbols, indexes)
    assert ratio < 0.15, ratio
    REPORT["channel"] = ratio


# ---------------------------------------------------------------------------
# 3. Analytic model: discretized Gaussian + offsets (no training data needed)
# ---------------------------------------------------------------------------


def test_discretized_gaussian():
    torch.manual_seed(0)
    k, n, lo, hi = 16, 4096, -32, 31
    mu = torch.linspace(-8, 8, k, device=DEV)
    sigma = torch.linspace(0.8, 4.0, k, device=DEV)
    pmf = discretized_gaussian_pmf(mu, sigma, lo, hi)
    freqs = to_counts(pmf)
    # offsets shifts the symbol domain into [0, S); applied inside the kernel.
    offsets = torch.full((k,), lo, dtype=torch.int32, device=DEV)

    indexes = torch.randint(0, k, (1, n), dtype=torch.int32, device=DEV)
    # Sample symbols from the model (in a real pipeline these are your latents).
    cdf = pmf.cumsum(-1)
    u = torch.rand(1, n, device=DEV)
    symbols = (u[..., None] > cdf[indexes.long()]).sum(-1).to(torch.int32) + lo

    ratio = roundtrip(freqs, symbols, indexes, offsets=offsets)
    assert ratio < 0.2, ratio
    REPORT["gaussian"] = ratio


# ---------------------------------------------------------------------------
# 4. Neural entropy model: a tiny trainable network predicting mu/sigma
# ---------------------------------------------------------------------------


class TinyEntropyModel(torch.nn.Module):
    """Predicts per-channel (mu, sigma) from side information.

    Stand-in for a hyperprior / autoregressive entropy model. The real thing is
    a conv net over a downsampled latent; the interface is identical.
    """

    def __init__(self, c):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(c, 2 * c), torch.nn.GELU(), torch.nn.Linear(2 * c, 2 * c)
        )

    def forward(self, side_info):
        mu, log_sigma = self.net(side_info).chunk(2, dim=-1)
        # Clamp in log space BEFORE exp. Clamping after exp lets exp() overflow
        # to inf, and its backward then computes 0 * inf = NaN.
        sigma = log_sigma.clamp(math.log(0.2), math.log(8.0)).exp()
        return mu, sigma


def test_neural_entropy_model():
    torch.manual_seed(0)
    c, h, w = 32, 64, 64
    q = make_channel_latent(c, h, w).round().clamp(-64, 63).to(torch.int32) + 64
    s = 128
    symbols = q.reshape(1, -1)
    indexes = (
        torch.arange(c, device=DEV)
        .repeat_interleave(h * w)
        .unsqueeze(0)
        .to(torch.int32)
    )
    side = q.float().mean(dim=(1, 2))  # side information the decoder also has

    model = TinyEntropyModel(c).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    onehot = torch.nn.functional.one_hot(symbols.long(), s).squeeze(0)

    def nll():
        mu, sigma = model(side)
        # Floor before normalizing: far-tail bins are exactly zero under a
        # Gaussian, and log(0) would produce infinite gradients.
        pmf = discretized_gaussian_pmf(mu, sigma, 0, s - 1).clamp_min(1e-9)
        pmf = pmf / pmf.sum(-1, keepdim=True)
        # cross-entropy of the symbols under the predicted distribution
        return -(onehot * pmf[indexes.squeeze(0).long()].log()).sum(-1).mean()

    before = nll().item()
    model.train()
    for _ in range(400):
        opt.zero_grad()
        loss = nll()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    after = nll().item()
    assert after < before * 0.5, (before, after)

    with torch.no_grad():
        mu, sigma = model(side)
    # Give every symbol at least one count. The quantizer hands out 2^pb slots
    # and a symbol rounded to zero slots cannot be coded: it falls back to
    # bypass at 32 raw bits, which dominates the archive. An overconfident
    # Gaussian leaves exactly such zero-probability tails, so floor the counts.
    freqs = to_counts(discretized_gaussian_pmf(mu, sigma, 0, s - 1)).clamp_min(1)
    ratio = roundtrip(freqs, symbols, indexes)
    assert ratio < 0.35, (ratio, after)
    REPORT["neural"] = (ratio, before, after)


# ---------------------------------------------------------------------------
# 5. The lesson: model quality decides the ratio, a bad model EXPANDS
# ---------------------------------------------------------------------------


def test_model_quality_decides_ratio():
    torch.manual_seed(0)
    c, h, w = 32, 64, 64
    q = make_channel_latent(c, h, w).round().clamp(-64, 63).to(torch.int32) + 64
    s = 128
    symbols = q.reshape(1, -1)
    indexes = (
        torch.arange(c, device=DEV)
        .repeat_interleave(h * w)
        .unsqueeze(0)
        .to(torch.int32)
    )
    onehot = torch.nn.functional.one_hot(symbols.long(), s).squeeze(0)

    def cross_entropy(pmf):
        p = pmf.clamp_min(1e-12)
        p = p / p.sum(-1, keepdim=True)
        return -(onehot * p[indexes.squeeze(0).long()].log2()).sum(-1).mean().item()

    # An unrelated (untrained-style) model: cross-entropy far above 32 bits.
    torch.manual_seed(7)
    bad = discretized_gaussian_pmf(
        torch.randn(c, device=DEV) * 3, torch.rand(c, device=DEV) * 2 + 0.5, 0, s - 1
    )
    # A fitted model: per-channel empirical mean/std.
    good = discretized_gaussian_pmf(
        q.float().mean(dim=(1, 2)), q.float().std(dim=(1, 2)).clamp_min(0.5), 0, s - 1
    )
    ce_bad, ce_good = cross_entropy(bad), cross_entropy(good)
    r_bad = roundtrip(to_counts(bad), symbols, indexes)
    r_good = roundtrip(to_counts(good), symbols, indexes)

    assert ce_bad > 32 > ce_good, (ce_bad, ce_good)
    assert r_bad > 1.0, r_bad  # a mismatched model is worse than not compressing
    assert r_good < 0.15, r_good
    assert abs(r_good - ce_good / 32) < 0.02, (r_good, ce_good / 32)
    REPORT["quality"] = (r_bad, r_good, ce_bad, ce_good)


# ---------------------------------------------------------------------------
# 6. Consistency rule: the decoder must rebuild bit-identical PMFs
# ---------------------------------------------------------------------------


def test_decoder_needs_identical_model():
    """The archive carries no table, so both ends must rebuild identical ones.

    NOTE: this path has no checksum. Decoding with a mismatched model is
    *undefined behaviour* -- the decoder derives how many words to read from the
    tables, so wrong tables can walk off the buffer, not merely return wrong
    symbols. We therefore compare the rebuilt tables instead of decoding with a
    deliberately wrong model.
    """
    torch.manual_seed(0)
    k, s, n = 8, 64, 2048
    mu = torch.randn(k, device=DEV)
    sigma = torch.rand(k, device=DEV) * 2 + 0.5
    freqs = to_counts(discretized_gaussian_pmf(mu, sigma, 0, s - 1))
    indexes = torch.randint(0, k, (1, n), dtype=torch.int32, device=DEV)
    symbols = torch.randint(0, s, (1, n), dtype=torch.int32, device=DEV)

    enc = learned.TorchANSInterface(freq_precision=12, device=DEV)
    enc.init_params(freqs)
    stream = enc.encode_with_indexes(symbols, indexes)
    blob = stream.to_bytes()
    restored = learned.LearnedStream.from_bytes(blob, device=DEV)

    # Same model on a fresh coder -> decodes.
    dec = learned.TorchANSInterface(freq_precision=12, device=DEV)
    dec.init_params(freqs)
    assert torch.equal(dec.decode_with_indexes(restored, indexes), symbols)

    # A different freq_precision rebuilds different tables from the same PMFs.
    t12 = learned.build_tables(freqs, 12, True, -1)
    t10 = learned.build_tables(freqs, 10, True, -1)
    assert not torch.equal(t12[1], t10[1])  # cdf differs
    assert not torch.equal(t12[0], t10[0])  # encode table differs

    # Changing the PMF also changes the tables (a +1 count can be absorbed by
    # the quantizer's rounding, so shift a whole distribution here).
    perturbed = freqs.clone()
    perturbed[0] = perturbed[0].roll(1)
    tp = learned.build_tables(perturbed, 12, True, -1)
    assert not torch.equal(t12[1], tp[1])


# ---------------------------------------------------------------------------
# 7. Consistency rule: indexes are side information the decoder must also have
# ---------------------------------------------------------------------------


def test_indexes_are_side_information():
    """``indexes`` is not stored in the archive; the decoder must supply it.

    As above, decoding with wrong indexes is undefined behaviour (no checksum),
    so we show the archive is index-dependent without decoding against a wrong
    index tensor.
    """
    torch.manual_seed(0)
    k, s = 8, 64
    freqs = torch.randint(1, 1000, (k, s), dtype=torch.int32, device=DEV)
    symbols = torch.randint(0, s, (4, 512), dtype=torch.int32, device=DEV)
    indexes = torch.randint(0, k, (4, 512), dtype=torch.int32, device=DEV)

    enc = learned.TorchANSInterface(freq_precision=12, device=DEV)
    enc.init_params(freqs)
    stream = enc.encode_with_indexes(symbols, indexes)
    assert torch.equal(enc.decode_with_indexes(stream, indexes), symbols)

    # Same symbols, different routing -> a different archive. The routing is
    # therefore information the decoder needs, and it is not in the blob.
    other = (indexes + 1) % k
    stream2 = enc.encode_with_indexes(symbols, other)
    assert stream.to_bytes() != stream2.to_bytes()
    assert torch.equal(enc.decode_with_indexes(stream2, other), symbols)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("DietGPU requires a CUDA device")
    print(f"device: {torch.cuda.get_device_name(0)}  torch: {torch.__version__}\n")

    test_static_histogram()
    print(f"1 static histogram           ratio={REPORT['static']:.4f}")
    test_per_channel_context()
    print(f"2 per-channel empirical      ratio={REPORT['channel']:.4f}")
    test_discretized_gaussian()
    print(f"3 discretized Gaussian       ratio={REPORT['gaussian']:.4f}")
    test_neural_entropy_model()
    r, b, a = REPORT["neural"]
    print(
        f"4 neural entropy model       ratio={r:.4f}  (NLL {b:.2f} -> {a:.2f} bit/sym)"
    )
    test_model_quality_decides_ratio()
    rb, rg, cb, cg = REPORT["quality"]
    print("5 model quality decides ratio:")
    print(
        f"    mismatched model  cross-entropy {cb:.2f} bit -> ratio {rb:.4f}  (EXPANDS)"
    )
    print(f"    fitted model      cross-entropy {cg:.2f} bit -> ratio {rg:.4f}")
    test_decoder_needs_identical_model()
    print("6 decoder must rebuild identical PMFs: verified")
    test_indexes_are_side_information()
    print("7 indexes are side information: verified")
    print("\nall learned usage scenarios passed")


if __name__ == "__main__":
    main()
