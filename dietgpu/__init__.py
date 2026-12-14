# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""DietGPU: GPU lossless compression for PyTorch tensors.

Everything below works right after ``import dietgpu`` -- no extra imports,
no configuration:

    import torch
    import dietgpu

    t = torch.randn(1 << 20, device="cuda", dtype=torch.bfloat16)

    # One call, automatic policy, self-describing bytes:
    blob = dietgpu.compress(t)                 # policy="fast"|"balanced"|"ratio"
    t2 = dietgpu.decompress(blob)              # exact dtype/shape restore

    # A batch of tensors as one host-side container:
    blob = dietgpu.compress_to_bytes(False, [t, t], checksum=True)
    outs = dietgpu.decompress_from_bytes(blob, checksum=True)

    # Full buffer control (preallocated outputs, scratch, block size):
    comp, sizes, _ = dietgpu.compress_data(True, [t], checksum=True)

    # Composable transform chain + terminal codec:
    pipe = (
        dietgpu.Pipeline()
        .transform("delta", element_size=4)
        .codec("ans_byte")
    )

    # Compressed checkpoints:
    dietgpu.checkpoint.save_state_dict(model.state_dict(), "ckpt.dgc")
    sd = dietgpu.checkpoint.load_state_dict("ckpt.dgc")

Public surface: everything in ``__all__`` is reachable as ``dietgpu.<name>``.
Specialised families remain reachable through their submodule attributes --
``dietgpu.learned``, ``dietgpu.lz4``, ``dietgpu.transform``,
``dietgpu.checkpoint`` and, for backward compatibility, ``dietgpu.auto``
and ``dietgpu.presets`` (both now aliased to the merged
``dietgpu._api.strategies``).

Package layout: this file is a thin facade over two internal sub-packages.
``dietgpu._core`` holds infrastructure (the extension loader in
``_core.runtime``, the DGPC container format in ``_core.container`` and the
batch tensor API in ``_core.bulk``). ``dietgpu._api`` holds user-facing
modules (``strategies`` for the auto policy and legacy sparsity presets,
``pipeline`` for the transform chain runtime, plus ``learned``, ``lz4``,
``transform`` and ``checkpoint``). Neither sub-package is public API; go
through ``dietgpu.<name>`` from user code.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _metadata_version

# `pipeline` is imported for the backward-compat attribute (`dietgpu.pipeline`)
# only; the class is re-exported via `Pipeline` below. `# noqa: F401` keeps
# ruff's pre-commit --fix from stripping it.
from dietgpu._api import (
    checkpoint,
    learned,
    lz4,
    pipeline,  # noqa: F401
    strategies,
    transform,
)
from dietgpu._api.pipeline import Pipeline
from dietgpu._api.strategies import (
    compress,
    compress_data_sparse_2to4,
    compress_data_zeroskip,
    decompress,
    decompress_data_sparse_2to4,
    decompress_data_zeroskip,
)

# Import order matters: the _api modules reach back into _core (bulk /
# container) at load time, so _core is fully imported first. The remaining
# intra-_api dependencies (strategies <-> pipeline <-> {lz4, transform})
# are resolved on demand by Python's import machinery.
# `bulk` and `container` are imported for their attribute bindings
# (`dietgpu.bulk`, `dietgpu.container`) so pre-restructure user code keeps
# resolving; they are not advertised in __all__.
from dietgpu._core import bulk, container, runtime  # noqa: F401
from dietgpu._core.bulk import (
    compress_data,
    compress_data_simple,
    compress_data_split_size,
    compress_to_bytes,
    decompress_data,
    decompress_data_simple,
    decompress_data_split_size,
    decompress_from_bytes,
    max_any_compressed_output_size,
    max_any_compressed_size,
    max_float_compressed_output_size,
    max_float_compressed_size,
    max_uncompressed_size,
    measure_block_size,
)

# Backward-compat aliases for the pre-restructure submodule names. `auto.py`
# and `presets.py` were merged into `_api/strategies.py`; both old names
# resolve to the same module so `dietgpu.auto.compress(...)` and
# `dietgpu.presets.compress_data_sparse_2to4(...)` continue to work without
# changes to existing callers.
auto = strategies
presets = strategies

# Load the compiled extension before any API call. The API modules above only
# define functions at import time (torch.ops.dietgpu.* resolves at call time),
# so this runs after the import block and still precedes every user call.
runtime.load_library()

# Package version, read from the installed distribution metadata so that it is
# spelled out in exactly one place (pyproject.toml). A source checkout that was
# never installed has no metadata to read, which is not worth failing an import
# over.
try:
    __version__ = _metadata_version("dietgpu")
except PackageNotFoundError:
    __version__ = "unknown"

__all__ = [
    "Pipeline",
    "__version__",
    "auto",
    "checkpoint",
    "compress",
    "compress_data",
    "compress_data_simple",
    "compress_data_sparse_2to4",
    "compress_data_split_size",
    "compress_data_zeroskip",
    "compress_to_bytes",
    "decompress",
    "decompress_data",
    "decompress_data_simple",
    "decompress_data_sparse_2to4",
    "decompress_data_split_size",
    "decompress_data_zeroskip",
    "decompress_from_bytes",
    "learned",
    "lz4",
    "max_any_compressed_output_size",
    "max_any_compressed_size",
    "max_float_compressed_output_size",
    "max_float_compressed_size",
    "max_uncompressed_size",
    "measure_block_size",
    "presets",
    "transform",
]
