# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Measure batched vs learned compression and render the decision figure.

Produces ``images/dietgpu_learned_vs_batched.png`` (2x2) plus a stdout table:

(a) archive ratio per data scenario -- when does learned actually win?
(b) encode/decode wall time vs payload size -- what does each path cost?
(c) learned ratio vs model cross-entropy -- how good must the model be?
(d) archive ratio vs number of contexts -- what does per-symbol routing buy?

Every ratio is the REAL serialized archive (``len(to_bytes())`` for learned,
the GPU-reported ``sizes`` for the batched path) divided by the raw input bytes,
and every round trip is asserted lossless. Timings are per-call wall clock with
a sync around each call, i.e. what a caller actually experiences.

Run::

    .venv/bin/python examples/benchmark/learned_vs_batched.py
    .venv/bin/python examples/benchmark/learned_vs_batched.py --quick
"""

import argparse
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import dietgpu
from dietgpu import learned

DEV = "cuda:0"
# Script lives in examples/benchmark/; the figure goes to the repo-root images/.
OUT = (
    Path(__file__).resolve().parent.parent.parent
    / "images"
    / "dietgpu_learned_vs_batched.png"
)

# Figure style mirrors test.py: LaTeX / Times, 8 pt body, 600 dpi, muted palette.
plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "text.latex.preamble": r"""
            \usepackage{times}
            \usepackage{amsmath}
        """,
        "font.size": 8,
        "legend.fontsize": 7,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)
PALETTE = ["#884499", "#BB6688", "#8888CC", "#CCAA88", "#DDAACC"]


def wall(fn, iters):
    torch.cuda.synchronize()
    s = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        s.append(time.perf_counter() - t0)
    return statistics.median(s)


class Bench:
    def __init__(self, iters):
        self.iters = iters
        self.temp = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=DEV)

    # ---- batched path ----------------------------------------------------
    def batched(self, tensors, as_float, iters=None):
        iters = iters or self.iters
        raw = sum(t.numel() * t.element_size() for t in tensors)
        comp, sizes, _ = dietgpu.compress_data(
            as_float, tensors, checksum=True, temp_mem=self.temp
        )
        sizes_cpu = sizes.cpu()
        comp_list = [
            comp[i].narrow(0, 0, int(sizes_cpu[i])) for i in range(len(tensors))
        ]
        out = [torch.empty_like(t) for t in tensors]
        dietgpu.decompress_data(
            as_float, comp_list, out, checksum=True, temp_mem=self.temp
        )
        for o, t in zip(out, tensors):
            assert torch.equal(
                o.view(torch.uint8).reshape(-1), t.view(torch.uint8).reshape(-1)
            )
        enc = wall(
            lambda: dietgpu.compress_data(
                as_float, tensors, checksum=True, temp_mem=self.temp
            ),
            iters,
        )
        dec = wall(
            lambda: dietgpu.decompress_data(
                as_float, comp_list, out, checksum=True, temp_mem=self.temp
            ),
            iters,
        )
        return int(sizes_cpu.sum()) / raw, enc, dec

    # ---- learned path ----------------------------------------------------
    def learned(self, freqs, symbols, indexes, iters=None, pb=12, raw_bytes=None):
        iters = iters or self.iters
        coder = learned.TorchANSInterface(freq_precision=pb, device=DEV)
        coder.init_params(freqs)
        st = coder.encode_with_indexes(symbols, indexes)
        assert torch.equal(coder.decode_with_indexes(st, indexes), symbols)
        blob = st.to_bytes()
        rt = learned.LearnedStream.from_bytes(blob, device=DEV)
        assert torch.equal(coder.decode_with_indexes(rt, indexes), symbols)
        # Normalize against the SAME raw byte count the batched path uses: an
        # int32 symbol costs 4 bytes, but a byte payload coded as int32 symbols
        # still only had 1 raw byte per symbol.
        raw = symbols.numel() * 4 if raw_bytes is None else raw_bytes
        enc = wall(lambda: coder.encode_with_indexes(symbols, indexes), iters)
        dec = wall(lambda: coder.decode_with_indexes(st, indexes), iters)
        return len(blob) / raw, enc, dec


def symbols_from_pmf(pmf, indexes, rows, n):
    """Draw symbols per position from its own distribution.

    Samples one context at a time: gathering ``pmf[indexes]`` would materialize
    a [num_symbols, alphabet] float tensor (tens of GiB at 64 MiB payloads).
    """
    flat_idx = indexes.reshape(-1)
    out = torch.empty(flat_idx.numel(), dtype=torch.int32, device=DEV)
    for c in range(pmf.size(0)):
        sel = flat_idx == c
        nr = int(sel.sum())
        if nr == 0:
            continue
        out[sel] = (
            torch.multinomial(pmf[c].expand(nr, -1), 1).squeeze(1).to(torch.int32)
        )
    return out.reshape(rows, n).contiguous()


def skewed_pmf(k, s, skew=0.05):
    p = torch.rand(k, s, device=DEV) * skew + 0.001
    p[:, 0] += 1.0
    return p / p.sum(1, keepdim=True)


def heterogeneous_pmf(k, s):
    """K genuinely DIFFERENT contexts: per-channel mean and scale.

    A single global table must model the mixture (high entropy); per-context
    tables stay sharp. This is what per-symbol routing actually exploits.
    """
    mu = torch.linspace(s * 0.2, s * 0.8, k, device=DEV)
    sigma = torch.linspace(s * 0.02, s * 0.08, k, device=DEV).clamp_min(0.8)
    grid = torch.arange(s, device=DEV, dtype=torch.float32)
    z_hi = (grid + 0.5 - mu[:, None]) / (sigma[:, None] * 2.0**0.5)
    z_lo = (grid - 0.5 - mu[:, None]) / (sigma[:, None] * 2.0**0.5)
    p = 0.5 * (torch.erf(z_hi) - torch.erf(z_lo))
    return p / p.sum(1, keepdim=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    torch.manual_seed(0)
    b = Bench(5 if args.quick else args.iters)
    print(f"device: {torch.cuda.get_device_name(0)}  torch {torch.__version__}\n")

    # ---------------- (a) ratio per data scenario ----------------
    print("=== (a) archive ratio per scenario ===")
    scenarios = []

    w = (torch.randn(32 * 1024 * 1024, device=DEV) * 0.02).to(torch.bfloat16)
    rf, _, _ = b.batched([w], True)
    rb, _, _ = b.batched([w], False)
    # learned has no float exponent split, but it can code the byte view. The
    # natural model is two contexts -- the high (exponent) byte vs the low
    # (mantissa) byte. It approaches, but does not beat, the float codec.
    wb = w.view(torch.uint8)
    nb = 4096
    wsyms = wb.reshape(-1, nb).to(torch.int32)
    widx = (
        (torch.arange(wsyms.numel(), device=DEV) % 2)
        .reshape(wsyms.shape)
        .to(torch.int32)
    )
    wh = (
        torch.stack(
            [
                torch.bincount(wb.reshape(-1)[i::2].long(), minlength=256)
                for i in range(2)
            ]
        ).to(torch.int32)
        + 1
    )
    rlw, _, _ = b.learned(wh, wsyms, widx, raw_bytes=wb.numel())
    scenarios.append(("bf16, 2 byte ctx\n64 MiB", rf, rb, rlw))
    print(
        f"bf16 weights      float={rf:.4f} byte={rb:.4f} learned(2 byte ctx)={rlw:.4f}"
    )

    fp8 = (torch.randn(64 * 1024 * 1024, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    payload = fp8.view(torch.uint8)
    rb8, _, _ = b.batched([payload], False)
    n = 4096
    syms8 = payload.reshape(-1, n).to(torch.int32)
    idx8 = torch.zeros_like(syms8)
    h8 = torch.bincount(payload.reshape(-1).long(), minlength=256).to(torch.int32) + 1
    rl8, _, _ = b.learned(h8.unsqueeze(0), syms8, idx8, raw_bytes=payload.numel())
    scenarios.append(("FP8 e4m3, 1 ctx\n64 MiB", None, rb8, rl8))
    print(f"FP8 e4m3 payload  byte={rb8:.4f} learned(1 ctx)={rl8:.4f}")

    k, s, rows, n = 64, 256, 2048, 1024
    pmf = skewed_pmf(k, s)
    idx = (torch.arange(rows, device=DEV) % k).unsqueeze(1).expand(rows, n)
    idx = idx.contiguous().to(torch.int32)
    syms = symbols_from_pmf(pmf, idx, rows, n)
    rbs, _, _ = b.batched([syms], False)
    rls, _, _ = b.learned((pmf * 65536).round().to(torch.int32), syms, idx)
    scenarios.append(("int32, 64 ctx\n8 MiB", None, rbs, rls))
    print(f"int32 symbols     byte={rbs:.4f} learned(64 ctx)={rls:.4f}")

    # ---------------- (b) latency vs payload size ----------------
    print("\n=== (b) wall time vs payload size (int32 symbols, 64 contexts) ===")
    sizes_kib = [4, 16, 64, 256, 1024, 4096, 16384, 65536]
    if args.quick:
        sizes_kib = [4, 64, 1024, 16384]
    lat = {"batched_enc": [], "batched_dec": [], "learned_enc": [], "learned_dec": []}
    print(
        f"{'KiB':>8}{'batch enc us':>14}{'batch dec us':>14}"
        f"{'learn enc us':>14}{'learn dec us':>14}"
    )
    for kib in sizes_kib:
        nrows = max(1, kib * 1024 // (4 * n))
        ix = (torch.arange(nrows, device=DEV) % k).unsqueeze(1).expand(nrows, n)
        ix = ix.contiguous().to(torch.int32)
        sy = symbols_from_pmf(pmf, ix, nrows, n)
        _, be, bd = b.batched([sy], False)
        _, le, ld = b.learned((pmf * 65536).round().to(torch.int32), sy, ix)
        lat["batched_enc"].append(be * 1e6)
        lat["batched_dec"].append(bd * 1e6)
        lat["learned_enc"].append(le * 1e6)
        lat["learned_dec"].append(ld * 1e6)
        print(
            f"{kib:>8}{be * 1e6:>14.1f}{bd * 1e6:>14.1f}{le * 1e6:>14.1f}{ld * 1e6:>14.1f}"
        )

    # ---------------- (c) ratio vs model cross-entropy ----------------
    # Heterogeneous per-channel data: a fitted model is sharp, a mismatched one
    # is not. Sweeping the mismatch covers both the winning and expanding regimes.
    print("\n=== (c) learned ratio vs model quality ===")
    kc, sc, rows_c, n_c = 32, 128, 512, 1024
    true_c = heterogeneous_pmf(kc, sc)
    ixc = (torch.arange(rows_c, device=DEV) % kc).unsqueeze(1).expand(rows_c, n_c)
    ixc = ixc.contiguous().to(torch.int32)
    syc = symbols_from_pmf(true_c, ixc, rows_c, n_c)
    onehot = torch.nn.functional.one_hot(syc.long(), sc).float()
    base_r, _, _ = b.batched([syc], False)
    # A deliberately wrong model: same shape, centre shifted to the far end.
    far_c = true_c.roll(sc // 2, dims=1)
    ce_list, lr_list, lr_nofloor = [], [], []
    print(f"{'mismatch':>10}{'cross-entropy bit':>20}{'floored':>12}{'no floor':>12}")
    for a in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        mixed = (1 - a) * true_c + a * far_c
        ce = -(onehot * mixed[ixc.long()].clamp_min(1e-12).log2()).sum(-1).mean().item()
        counts = (mixed * 65536).round().to(torch.int32)
        r, _, _ = b.learned(counts.clamp_min(1), syc, ixc)
        # Without a floor, symbols quantized to zero slots fall back to bypass
        # at 32 raw bits each -- this is where a bad model starts expanding.
        rnf, _, _ = b.learned(counts, syc, ixc)
        ce_list.append(ce)
        lr_list.append(r)
        lr_nofloor.append(rnf)
        print(f"{a:>10.2f}{ce:>20.2f}{r:>12.4f}{rnf:>12.4f}")

    # ---------------- (d) ratio vs number of contexts ----------------
    print("\n=== (d) ratio vs number of contexts ===")
    rows_d, n_d = 1024, 1024
    ks = [1, 2, 4, 8, 16, 32, 64, 128]
    bd_list, ld_list = [], []
    print(f"{'K':>6}{'batched byte':>15}{'learned':>12}{'gain':>9}")
    for kk in ks:
        pk = heterogeneous_pmf(kk, s)
        ixk = (torch.arange(rows_d, device=DEV) % kk).unsqueeze(1).expand(rows_d, n_d)
        ixk = ixk.contiguous().to(torch.int32)
        syk = symbols_from_pmf(pk, ixk, rows_d, n_d)
        rbk, _, _ = b.batched([syk], False)
        rlk, _, _ = b.learned(
            (pk * 65536).round().clamp_min(1).to(torch.int32), syk, ixk
        )
        bd_list.append(rbk)
        ld_list.append(rlk)
        print(f"{kk:>6}{rbk:>15.4f}{rlk:>12.4f}{rbk / rlk:>8.2f}x")

    # ---------------- render ----------------
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4))
    C_F, C_B, C_L, C_NF = PALETTE[0], PALETTE[2], PALETTE[1], PALETTE[3]
    REF = "0.35"  # neutral reference lines, outside the data palette

    # (a)
    a0 = ax[0][0]
    labels = [s[0] for s in scenarios]
    x = range(len(labels))
    wf = [s[1] if s[1] is not None else 0 for s in scenarios]
    wb = [s[2] if s[2] is not None else 0 for s in scenarios]
    wl = [s[3] if s[3] is not None else 0 for s in scenarios]
    a0.bar([i - 0.25 for i in x], wf, 0.25, label="batched float", color=C_F)
    a0.bar(list(x), wb, 0.25, label="batched byte", color=C_B)
    a0.bar([i + 0.25 for i in x], wl, 0.25, label="learned", color=C_L)
    for i, s in enumerate(scenarios):
        for off, v in ((-0.25, s[1]), (0.0, s[2]), (0.25, s[3])):
            if v is None:
                a0.text(i + off, 0.02, "n/a", ha="center", va="bottom")
                continue
            # stagger near-equal neighbours so value labels don't collide
            dy = 0.015
            if off == 0.25 and s[2] is not None and abs(v - s[2]) < 0.03:
                dy = 0.06
            a0.text(i + off, v + dy, f"{v:.3f}", ha="center")
    a0.axhline(1.0, color=REF, ls="--", lw=0.8)
    a0.text(-0.42, 1.02, "no gain", color=REF, ha="left")
    a0.set_xticks(list(x))
    a0.set_xticklabels(labels)
    a0.set_ylabel("archive bytes / raw bytes (lower is better)")
    a0.set_title("(a) Compression effect by data scenario")
    a0.legend(loc="upper right")
    a0.set_ylim(0, 1.15)

    # (b)
    a1 = ax[0][1]
    for key, c, ls, lab in (
        ("batched_enc", C_B, "-", "batched encode"),
        ("batched_dec", C_B, "--", "batched decode"),
        ("learned_enc", C_L, "-", "learned encode"),
        ("learned_dec", C_L, "--", "learned decode"),
    ):
        a1.plot(sizes_kib, lat[key], ls, marker="o", ms=2.5, lw=1, color=c, label=lab)
    a1.set_xscale("log", base=2)
    a1.set_yscale("log")
    a1.set_yticks([30, 40, 60, 100, 200, 300])
    a1.set_yticklabels(["30", "40", "60", "100", "200", "300"])
    a1.minorticks_off()
    a1.set_xlabel("payload size (KiB of int32 symbols)")
    a1.set_ylabel("wall time per call (us)")
    a1.set_title("(b) Overhead: per-call latency vs size")
    a1.legend()
    a1.set_xticks(sizes_kib)
    a1.set_xticklabels([str(v) for v in sizes_kib])

    # (c)
    a2 = ax[1][0]
    a2.plot(
        ce_list,
        lr_list,
        "o-",
        ms=2.5,
        lw=1,
        color=C_L,
        label="learned, counts floored to 1",
    )
    a2.plot(
        ce_list,
        lr_nofloor,
        "s--",
        ms=2.5,
        lw=1,
        color=C_NF,
        label="learned, no floor (zero-prob bypass)",
    )
    a2.axhline(base_r, color=C_B, ls="-", lw=1, label=f"batched byte = {base_r:.3f}")
    a2.axhline(1.0, color=REF, ls=":", lw=0.8, label="no gain (1.0)")
    a2.set_xlabel("model cross-entropy (bits / int32 symbol)")
    a2.set_ylabel("archive bytes / raw bytes")
    a2.set_title("(c) learned only wins if the model fits")
    a2.legend(loc="upper left")
    a2.annotate(
        "no floor: bypass at 32 bits\nexpands the data",
        xy=(ce_list[-1], lr_nofloor[-1]),
        xytext=(ce_list[-1] - 9, 0.85),
        arrowprops={"arrowstyle": "->", "lw": 0.6},
    )

    # (d)
    a3 = ax[1][1]
    a3.plot(
        ks, bd_list, "o-", ms=2.5, lw=1, color=C_B, label="batched byte (one table)"
    )
    a3.plot(ks, ld_list, "s-", ms=2.5, lw=1, color=C_L, label="learned (K contexts)")
    a3.set_xscale("log", base=2)
    a3.set_xlabel("number of contexts K (per-symbol routing)")
    a3.set_ylabel("archive bytes / raw bytes")
    a3.set_title("(d) What per-symbol context buys")
    a3.set_xticks(ks)
    a3.set_xticklabels([str(v) for v in ks])
    a3.legend()

    fig.suptitle(
        r"\textsc{DietGPU}: batched vs learned codec"
        f"(RTX 4090, torch {torch.__version__}; ratios = real serialized archive)"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
