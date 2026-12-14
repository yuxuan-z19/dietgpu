# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Locate and load the compiled torch extension (libdietgpu.so).

Imported first by the package facade so every ``torch.ops.dietgpu.*`` call
anywhere in the package resolves. Kept separate from the API modules so the
search logic has one home.
"""

import os
from pathlib import Path

import torch


def load_library() -> None:
    """Load the dietgpu C++ library, trying the usual install/build layouts."""
    search_paths = []

    # 1. Environment variable (for custom builds)
    if "DIETGPU_BUILD_PATH" in os.environ:
        build_path = Path(os.environ["DIETGPU_BUILD_PATH"])
        search_paths.append(build_path / "lib/libdietgpu.so")

    # 2. Installed package location (when installed via pip/uv). This module
    #    lives at <site-packages>/dietgpu/_core/runtime.py; the wheel layout
    #    puts libdietgpu.so one directory up (parallel to __init__.py), so
    #    we resolve to the package directory here rather than this file's
    #    directory.
    package_dir = Path(__file__).resolve().parent.parent
    search_paths.extend(
        [
            package_dir / "libdietgpu.so",  # Direct install in package dir
            package_dir / "lib/libdietgpu.so",  # Installed with lib subdir
        ]
    )

    # 3. Development build locations
    search_paths.extend(
        [
            package_dir / "build/lib/libdietgpu.so",
            package_dir.parent / "build/lib/libdietgpu.so",
            Path("build/lib/libdietgpu.so"),
        ]
    )

    # 4. scikit-build-core build directory (build/cp*/lib/)
    project_root = package_dir.parent
    search_paths.extend(project_root.glob("build/cp*/lib/libdietgpu.so"))

    for lib_path in search_paths:
        if lib_path.exists():
            torch.ops.load_library(str(lib_path))
            return

    raise RuntimeError(
        "Cannot find libdietgpu.so. Please either:\n"
        "1. Install the package: pip install -e . (or uv pip install -e .)\n"
        "2. Build manually: mkdir build && cd build && cmake .. && make\n"
        "3. Set DIETGPU_BUILD_PATH environment variable"
    )
