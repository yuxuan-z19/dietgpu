# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Quick-start UX contract: everything works right after ``import dietgpu``.

These tests pin the user-facing surface, not the internals: the one-call
``dietgpu.compress`` / ``dietgpu.decompress`` policy API, the batch bytes
containers, the composable Pipeline, the sparsity presets, the codec
submodules and checkpoint storage -- all reachable from the top-level package
with no extra imports. Dual-mode: pytest collects the test_* functions, and
running the file directly prints a report.

    .venv/bin/pytest examples/quickstart_test.py
    .venv/bin/python examples/quickstart_test.py
"""

import os
import tempfile

import torch

import dietgpu

DEV = torch.device("cuda:0")


def _bytes_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(
            a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
        )
    )


def test_one_call_roundtrip():
    """dietgpu.compress / decompress restore exact tensors for every policy."""
    g = torch.Generator(device=DEV).manual_seed(3)
    cases = [
        torch.randn(8192, device=DEV, generator=g, dtype=torch.float16),
        torch.randn(8192, device=DEV, generator=g, dtype=torch.bfloat16),
        torch.randn(8192, device=DEV, generator=g, dtype=torch.float32),
        torch.randint(-1000, 1000, (8192,), device=DEV, dtype=torch.int32),
        torch.randint(0, 256, (8192,), device=DEV, dtype=torch.uint8),
        torch.zeros(16384, device=DEV, dtype=torch.uint8),  # sparse
        torch.randn(3, 128, 64, device=DEV, generator=g),  # shape restore
        torch.empty(0, device=DEV, dtype=torch.uint8),  # empty
    ]
    for policy in dietgpu.auto.POLICIES:
        for t in cases:
            blob = dietgpu.compress(t, policy=policy, checksum=True)
            out = dietgpu.decompress(blob, checksum=True)
            assert _bytes_equal(t, out), (policy, t.dtype, t.shape)


def test_one_call_is_the_policy_engine():
    """The headline API is the auto policy itself, not a second codec."""
    assert dietgpu.compress is dietgpu.auto.compress
    assert dietgpu.decompress is dietgpu.auto.decompress
    t = torch.randn(4096, device=DEV, dtype=torch.bfloat16)
    a = dietgpu.compress(t, "fast")
    b = dietgpu.auto.compress(t, "fast")
    # ANS archive layout is not byte-reproducible (warp completion order);
    # compare sizes and decoded bytes, never raw archive bytes.
    assert len(a) == len(b)
    assert _bytes_equal(dietgpu.decompress(a), dietgpu.decompress(b))


def test_public_surface():
    """__all__ is complete and the submodules are reachable from the package."""
    for name in dietgpu.__all__:
        assert hasattr(dietgpu, name), name
    for mod in ("auto", "checkpoint", "learned", "lz4", "transform"):
        assert hasattr(dietgpu, mod), mod
    assert isinstance(dietgpu.__version__, str)
    # The batch API and the presets are top-level too.
    for fn in (
        "compress_data",
        "compress_data_simple",
        "decompress_data",
        "decompress_data_simple",
        "compress_to_bytes",
        "decompress_from_bytes",
        "compress_data_sparse_2to4",
        "compress_data_zeroskip",
        "measure_block_size",
        "max_uncompressed_size",
    ):
        assert callable(getattr(dietgpu, fn)), fn
    assert dietgpu.Pipeline is not None


def test_batch_bytes_container():
    """Mixed-dtype batches round-trip through one self-describing container."""
    ts = [
        torch.randn(4096, device=DEV, dtype=torch.float16),
        torch.randint(0, 256, (4096,), device=DEV, dtype=torch.uint8),
        torch.empty(0, device=DEV, dtype=torch.uint8),
    ]
    blob = dietgpu.compress_to_bytes(False, ts, checksum=True)
    outs = dietgpu.decompress_from_bytes(blob, checksum=True)
    assert len(outs) == len(ts)
    for t, out in zip(ts, outs, strict=True):
        assert _bytes_equal(t, out)


def test_pipeline_and_presets():
    """The composable runtime and the legacy presets are top-level reachable."""
    t = torch.arange(4096, dtype=torch.int32, device=DEV) // 4
    pipe = dietgpu.Pipeline().transform("delta", element_size=4).codec("ans_byte")
    (out,) = pipe.decompress(pipe.compress([t], checksum=True), checksum=True)
    assert _bytes_equal(t, out)

    sparse = torch.zeros(4096, dtype=torch.uint8, device=DEV)
    sparse[::2] = 7  # 2:4 pattern
    arch = dietgpu.compress_data_sparse_2to4(sparse)
    assert torch.equal(dietgpu.decompress_data_sparse_2to4(arch), sparse)

    zb = torch.zeros(16384, dtype=torch.uint8, device=DEV)
    zb[:64] = 1
    arch = dietgpu.compress_data_zeroskip(zb)
    assert torch.equal(dietgpu.decompress_data_zeroskip(arch), zb)


def test_lz4_submodule():
    """dietgpu.lz4 compresses/decompresses without any extra import."""
    phrase = b"the quick brown fox jumps over the lazy dog. "
    data = torch.frombuffer(bytearray(phrase * 4096), dtype=torch.uint8).to(DEV)
    arch = dietgpu.lz4.compress(data)
    assert arch.numel() < data.numel() // 4
    assert torch.equal(dietgpu.lz4.decompress(arch), data)


def test_checkpoint_roundtrip():
    """dietgpu.checkpoint stores and restores a state dict from the package."""
    sd = {
        "w": torch.randn(256, 256, device=DEV),
        "b": torch.zeros(256, device=DEV),
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ckpt.dgc")
        dietgpu.checkpoint.save_state_dict(sd, path)
        back = dietgpu.checkpoint.load_state_dict(path)
        for k, v in sd.items():
            assert _bytes_equal(v, back[k])


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("DietGPU requires a CUDA device")
    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"dietgpu {dietgpu.__version__}")
    for test in [
        test_one_call_roundtrip,
        test_one_call_is_the_policy_engine,
        test_public_surface,
        test_batch_bytes_container,
        test_pipeline_and_presets,
        test_lz4_submodule,
        test_checkpoint_roundtrip,
    ]:
        test()
        print(f"  {test.__name__} passed")
    print("\nquick-start UX contract: all checks passed")


if __name__ == "__main__":
    main()
