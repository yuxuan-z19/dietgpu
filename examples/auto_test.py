# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Automatic-policy tests: round trips plus the quantitative gates that keep
the policies conservative (dense data never silently inflates; the default
path never enables the cooperative single-kernel mode).

Run under pytest::

    .venv/bin/pytest examples/auto_test.py -v -s

or standalone::

    .venv/bin/python examples/auto_test.py
"""

import torch

import dietgpu

DEV = torch.device("cuda:0")


def _bytes_equal(a, b):
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


def test_auto_roundtrip_policies():
    ts = [
        torch.randn(100000, dtype=torch.float16, device=DEV),
        torch.randn(100000, dtype=torch.bfloat16, device=DEV),
        torch.randn(100000, dtype=torch.float32, device=DEV),
        torch.randint(-1000, 1000, (100000,), dtype=torch.int32, device=DEV),
        torch.randint(0, 256, (100003,), dtype=torch.uint8, device=DEV),
        (torch.randn(10000, device=DEV) * 3).to(torch.float8_e4m3fn),
        torch.empty(0, dtype=torch.uint8, device=DEV),
        torch.tensor(3.5, dtype=torch.float16, device=DEV),
    ]
    for t in ts:
        for pol in ("fast", "balanced", "ratio"):
            blob = dietgpu.auto.compress(t, policy=pol, checksum=True)
            out = dietgpu.auto.decompress(blob, checksum=True)
            assert out.dtype == t.dtype and out.shape == t.shape, (t.dtype, pol)
            assert _bytes_equal(out, t), (t.dtype, pol)


def test_auto_fast_matches_plain():
    # fast is exactly the plain codec path (no cooperative single-kernel).
    # The v3 container adds a few metadata bytes over v2 (stream count +
    # lengths); the underlying ANS archive is unchanged, so allow only that
    # small container delta.
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        t = torch.randn(1 << 19, dtype=dt, device=DEV)
        fast = dietgpu.auto.compress(t, "fast")
        plain = dietgpu.compress_to_bytes(True, [t])
        assert 0 <= len(fast) - len(plain) <= 16, (len(fast), len(plain))
    t = torch.randint(0, 65, (1 << 20,), dtype=torch.uint8, device=DEV)
    delta = len(dietgpu.auto.compress(t, "fast")) - len(
        dietgpu.compress_to_bytes(False, [t])
    )
    assert 0 <= delta <= 16


def test_auto_dense_no_inflation():
    # Quantitative gate: on dense ML data, no policy may silently inflate
    # the archive beyond a small tolerance over the plain float codec.
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        t = torch.randn(1 << 20, dtype=dt, device=DEV)
        fast = len(dietgpu.auto.compress(t, "fast"))
        bal = len(dietgpu.auto.compress(t, "balanced"))
        rat = len(dietgpu.auto.compress(t, "ratio"))
        assert bal <= fast * 1.02, (dt, fast, bal)
        assert rat <= fast * 1.02, (dt, fast, rat)


def test_auto_sparse_balanced_wins():
    t = torch.zeros(1 << 20, dtype=torch.uint8, device=DEV)
    t[::16384] = 1  # 75% of 4 KiB blocks all-zero
    fast = len(dietgpu.auto.compress(t, "fast"))
    bal = len(dietgpu.auto.compress(t, "balanced"))
    assert bal < fast * 0.5, (fast, bal)


def test_auto_ratio_integer_wins():
    t = torch.arange(1 << 18, dtype=torch.int32, device=DEV) // 4
    fast = len(dietgpu.auto.compress(t, "fast"))
    rat = len(dietgpu.auto.compress(t, "ratio"))
    assert rat < fast * 0.5, (fast, rat)


def test_auto_rejects_bad_policy():
    t = torch.zeros(100, dtype=torch.uint8, device=DEV)
    try:
        dietgpu.auto.compress(t, policy="turbo")
        raise AssertionError("bad policy accepted")
    except ValueError:
        pass


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("DietGPU requires a CUDA device")
    print(f"device: {torch.cuda.get_device_name(0)}")
    for test in [
        test_auto_roundtrip_policies,
        test_auto_fast_matches_plain,
        test_auto_dense_no_inflation,
        test_auto_sparse_balanced_wins,
        test_auto_ratio_integer_wins,
        test_auto_rejects_bad_policy,
    ]:
        test()
        print(f"  {test.__name__} passed")
    print("\nall auto-policy checks passed")


if __name__ == "__main__":
    main()
