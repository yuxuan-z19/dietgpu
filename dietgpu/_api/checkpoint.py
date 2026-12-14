# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Checkpoint integration: compressed state-dict storage.

File format (``dietgpu-checkpoint-v1``)::

    [u64 meta_len][meta JSON][per tensor: u64 blob_len + DGPC container]

Each tensor is compressed independently (policy per tensor recorded in the
metadata), so a checkpoint restores with no external configuration. Two
hooks into the wider ecosystem:

- :func:`torch_save` / :func:`torch_load`: drop-in replacements for
  ``torch.save`` / ``torch.load`` on state dicts and modules (tensor payloads
  only; other objects raise ``TypeError`` -- use plain ``torch.save``).
- :func:`save_file` / :func:`load_file`: safetensors-style API.

Incremental checkpoints (:func:`save_incremental`) store ``XOR(tensor,
reference)`` per tensor -- the reference is side information the loader must
supply (the previous checkpoint). The Phase 1 measurement gate found XOR on
realistic fp32 training pairs does NOT shrink the archive (flatter byte
histogram), so incremental mode is opt-in and measured, not a default.
"""

import json
import struct

import torch
from torch import Tensor

from dietgpu._api import strategies as auto
from dietgpu._api.pipeline import Pipeline
from dietgpu._core.container import DEFAULT_TEMP_MEM

__all__ = [
    "load_file",
    "load_state_dict",
    "save_file",
    "save_incremental",
    "save_state_dict",
    "torch_load",
    "torch_save",
]

_FORMAT = "dietgpu-checkpoint-v1"


def _as_state_dict(obj) -> dict[str, Tensor]:
    if isinstance(obj, torch.nn.Module):
        return dict(obj.state_dict())
    if isinstance(obj, dict) and all(
        isinstance(k, str) and isinstance(v, Tensor) for k, v in obj.items()
    ):
        return dict(obj)
    raise TypeError(
        "dietgpu.checkpoint handles state dicts (str -> Tensor) and "
        "nn.Module only; use torch.save for other objects"
    )


def _write(path, names, blobs, incremental_modes):
    meta = {
        "format": _FORMAT,
        "names": names,
        "modes": incremental_modes,  # "full" or "xor" per tensor
    }
    meta_bytes = json.dumps(meta).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(meta_bytes)))
        f.write(meta_bytes)
        for blob in blobs:
            f.write(struct.pack("<Q", len(blob)))
            f.write(blob)


def _read(path):
    with open(path, "rb") as f:
        (meta_len,) = struct.unpack("<Q", f.read(8))
        meta = json.loads(f.read(meta_len).decode("utf-8"))
        if meta.get("format") != _FORMAT:
            raise ValueError(f"not a dietgpu checkpoint: {path}")
        blobs = []
        for _ in meta["names"]:
            (n,) = struct.unpack("<Q", f.read(8))
            blobs.append(f.read(n))
    return meta, blobs


def save_state_dict(
    sd,
    path,
    policy: str = "balanced",
    checksum: bool = True,
    temp_mem: int | Tensor = DEFAULT_TEMP_MEM,
) -> None:
    """Compress a state dict (or module) into a dietgpu checkpoint file."""
    sd = _as_state_dict(sd)
    names = list(sd.keys())
    blobs = [
        auto.compress(
            sd[k].contiguous(), policy=policy, checksum=checksum, temp_mem=temp_mem
        )
        for k in names
    ]
    _write(path, names, blobs, ["full"] * len(names))


def save_incremental(
    sd,
    references,
    path,
    policy: str = "balanced",
    checksum: bool = True,
    temp_mem: int | Tensor = DEFAULT_TEMP_MEM,
) -> None:
    """Store XOR(tensor, reference) where a matching reference exists.

    ``references`` is the previous state dict. Tensors without a
    shape/dtype-matching reference fall back to full compression; the mode
    per tensor is recorded so loading is unambiguous.
    """
    sd = _as_state_dict(sd)
    references = _as_state_dict(references)
    names = list(sd.keys())
    blobs, modes = [], []
    for k in names:
        t = sd[k].contiguous()
        ref = references.get(k)
        if ref is not None and ref.shape == t.shape and ref.dtype == t.dtype:
            pipe = Pipeline().transform("xor").codec("ans_byte")
            blobs.append(
                pipe.compress(
                    [t],
                    checksum=checksum,
                    temp_mem=temp_mem,
                    references=[ref.contiguous()],
                )
            )
            modes.append("xor")
        else:
            blobs.append(
                auto.compress(t, policy=policy, checksum=checksum, temp_mem=temp_mem)
            )
            modes.append("full")
    _write(path, names, blobs, modes)


def load_state_dict(
    path,
    device: torch.device | str = "cuda",
    checksum: bool = True,
    temp_mem: int | Tensor = DEFAULT_TEMP_MEM,
    references=None,
) -> dict[str, Tensor]:
    """Restore a checkpoint. Incremental entries need ``references`` (the
    previous state dict); missing references raise ``ValueError``."""
    meta, blobs = _read(path)
    refs = _as_state_dict(references) if references is not None else {}
    out = {}
    for name, blob, mode in zip(meta["names"], blobs, meta["modes"], strict=True):
        if mode == "xor":
            if name not in refs:
                raise ValueError(
                    f"incremental checkpoint: missing reference for {name!r}"
                )
            pipe = Pipeline()  # chain is recorded in the container
            (t,) = pipe.decompress(
                blob,
                checksum=checksum,
                temp_mem=temp_mem,
                device=device,
                references=[refs[name].contiguous()],
            )
        else:
            t = auto.decompress(
                blob, checksum=checksum, temp_mem=temp_mem, device=device
            )
        out[name] = t
    return out


def torch_save(obj, path, policy: str = "balanced", **kw) -> None:
    """Drop-in ``torch.save`` for modules / state dicts (compressed)."""
    save_state_dict(obj, path, policy=policy, **kw)


def torch_load(path, device: torch.device | str = "cuda", **kw) -> dict[str, Tensor]:
    """Drop-in ``torch.load`` for dietgpu checkpoints (returns a state dict)."""
    return load_state_dict(path, device=device, **kw)


def save_file(tensors: dict[str, Tensor], path, metadata=None, **kw) -> None:
    """safetensors-style ``save_file`` (metadata is accepted and ignored)."""
    save_state_dict(tensors, path, **kw)


def load_file(path, device: torch.device | str = "cuda", **kw) -> dict[str, Tensor]:
    """safetensors-style ``load_file``."""
    return load_state_dict(path, device=device, **kw)
