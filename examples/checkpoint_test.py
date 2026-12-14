# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Checkpoint integration tests: state-dict / module round trips, incremental
(XOR) checkpoints with reference side information, torch.save / safetensors
style hooks, and corruption handling.

Run under pytest::

    .venv/bin/pytest examples/checkpoint_test.py -v -s

or standalone::

    .venv/bin/python examples/checkpoint_test.py
"""

import os
import tempfile

import torch

import dietgpu

DEV = torch.device("cuda:0")


def _sd():
    return {
        "w": torch.randn(50000, dtype=torch.float32, device=DEV),
        "b": torch.zeros(1000, dtype=torch.float32, device=DEV),
        "idx": torch.arange(4096, dtype=torch.int64, device=DEV),
        "q": (torch.randn(10000, device=DEV) * 3).to(torch.float8_e4m3fn),
    }


def _equal_sd(a, b):
    assert set(a) == set(b)
    for k in a:
        assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
        assert torch.equal(
            a[k].reshape(-1).view(torch.uint8), b[k].reshape(-1).view(torch.uint8)
        ), k


def test_checkpoint_roundtrip():
    sd = _sd()
    with tempfile.TemporaryDirectory() as tmp:
        for pol in ("fast", "balanced", "ratio"):
            p = os.path.join(tmp, f"ckpt_{pol}.dgc")
            dietgpu.checkpoint.save_state_dict(sd, p, policy=pol)
            back = dietgpu.checkpoint.load_state_dict(p)
            _equal_sd(back, sd)


def test_checkpoint_module():
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 128), torch.nn.ReLU(), torch.nn.Linear(128, 64)
    ).to(DEV)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "model.dgc")
        dietgpu.checkpoint.torch_save(model, p)
        sd = dietgpu.checkpoint.torch_load(p)
        fresh = torch.nn.Sequential(
            torch.nn.Linear(64, 128), torch.nn.ReLU(), torch.nn.Linear(128, 64)
        ).to(DEV)
        fresh.load_state_dict(sd)
        x = torch.randn(8, 64, device=DEV)
        assert torch.equal(model(x), fresh(x))


def test_checkpoint_incremental():
    sd = _sd()
    fp32ish = (torch.float16, torch.bfloat16, torch.float32)
    sd2 = {
        k: v + 0.001 * torch.randn_like(v) if v.dtype in fp32ish else v
        for k, v in sd.items()
    }
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "inc.dgc")
        dietgpu.checkpoint.save_incremental(sd2, sd, p)
        back = dietgpu.checkpoint.load_state_dict(p, references=sd)
        _equal_sd(back, sd2)
        # missing reference is a clear error
        try:
            dietgpu.checkpoint.load_state_dict(p)
            raise AssertionError("missing reference accepted")
        except ValueError:
            pass
        # a new key without reference falls back to full and still loads
        sd3 = dict(sd2)
        sd3["new"] = torch.randn(100, device=DEV)
        p2 = os.path.join(tmp, "inc2.dgc")
        dietgpu.checkpoint.save_incremental(sd3, sd, p2)
        back2 = dietgpu.checkpoint.load_state_dict(p2, references=sd)
        _equal_sd(back2, sd3)


def test_checkpoint_safetensors_style():
    sd = _sd()
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "model.safetensors.dgc")
        dietgpu.checkpoint.save_file(sd, p, metadata={"note": "ignored"})
        _equal_sd(dietgpu.checkpoint.load_file(p), sd)


def test_checkpoint_rejects_non_tensors():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "bad.dgc")
        try:
            dietgpu.checkpoint.save_state_dict({"a": 1}, p)
            raise AssertionError("non-tensor accepted")
        except TypeError:
            pass


def test_checkpoint_corrupt_raises():
    sd = {"w": torch.randn(10000, device=DEV)}
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "c.dgc")
        dietgpu.checkpoint.save_state_dict(sd, p, checksum=True)
        with open(p, "rb") as f:
            data = bytearray(f.read())
        # Single-byte flip mid-payload: the checksum is a byte XOR, so an
        # even number of identical flips would cancel and go undetected.
        mid = len(data) // 2
        data[mid] ^= 0x40
        bad = os.path.join(tmp, "bad.dgc")
        with open(bad, "wb") as f:
            f.write(bytes(data))
        try:
            dietgpu.checkpoint.load_state_dict(bad, checksum=True)
            raise AssertionError("corrupt checkpoint accepted")
        except (ValueError, RuntimeError):
            pass


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("DietGPU requires a CUDA device")
    print(f"device: {torch.cuda.get_device_name(0)}")
    for test in [
        test_checkpoint_roundtrip,
        test_checkpoint_module,
        test_checkpoint_incremental,
        test_checkpoint_safetensors_style,
        test_checkpoint_rejects_non_tensors,
        test_checkpoint_corrupt_raises,
    ]:
        test()
        print(f"  {test.__name__} passed")
    print("\nall checkpoint checks passed")


if __name__ == "__main__":
    main()
