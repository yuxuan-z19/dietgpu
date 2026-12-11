# DietGPU: GPU-based lossless compression for numerical data

**Original Author:** Jeff Johnson (@wickedfoo), `jhj _at_ fb.com`  
**Fork Maintainer:** Yee Hin Chong (@yuxuan-z19), `yuxuan-z19 _at_ qq.com`

> **Note:** This is a fork of the original [DietGPU](https://github.com/facebookresearch/dietgpu) project by Meta Platforms (now archived), with modernization updates, improved packaging, and support for CUDA-compatible accelerators beyond NVIDIA (e.g. Alibaba T-Head PPU).

DietGPU is a library for fast specialized lossless compression of data on CUDA-compatible devices, meant for ML/HPC applications. It contains the first publicly available GPU-based generalized [asymmetric numeral system (ANS)](https://en.wikipedia.org/wiki/Asymmetric_numeral_systems) compressor and decompressor, a GPU analogue to Yann Collet's [FSE](https://github.com/Cyan4973/FiniteStateEntropy) library. It consists of two parts:

- **ANS entropy codec**: a byte-oriented rANS entropy coder operating at ~250-410 GB/s on an A100 for reasonable data sizes.
- **Floating point codec**: fast lossless compression of unstructured floating point data (the high byte of each word goes through ANS, the rest is stored raw), operating at ~250-600 GB/s on an A100.

Both are available as C++ (raw device pointers) and Python/PyTorch (tensor) APIs. The emphasis is speed over compression ratio: spending GPU compute to shrink data sent over PCIe / NVLink / Ethernet / InfiniBand can raise effective interconnect speed by 10-30%, which translates into end-to-end gains for large-scale distributed training.

## Installation

dietgpu is distributed as an **sdist only** (no pre-built wheels). It links `libtorch` directly and must be compiled against the *same* PyTorch that will later import it, so **build isolation must be off**: with PEP 517 isolation the build pulls a different torch, and the package installs fine but fails on import with `undefined symbol` errors.

Requirements:

- Python >= 3.11, PyTorch >= 2.0 (with CUDA), CUDA Toolkit >= 11.0
- CMake >= 3.22, Ninja (or GNU Make), a C++20-capable compiler
- A CUDA-compatible GPU: tested on NVIDIA A100 / RTX 4090; also compatible with Alibaba T-Head PPU and other CUDA-compatible accelerators

uv installs the build toolchain (scikit-build-core / cmake / ninja) for you; pip users install it once by hand.

### From PyPI or a local tarball

```bash
# uv
uv pip install dietgpu --no-build-isolation
uv pip install --no-build-isolation /path/to/dietgpu-0.1.0.tar.gz

# pip
pip install scikit-build-core ninja cmake
pip install dietgpu --no-build-isolation   # or the tarball path
```

If your own project depends on dietgpu, add this once to its `pyproject.toml` so uv never needs the flag by hand (it does not apply inside a downloaded tarball, which has no workspace config):

```toml
[tool.uv]
no-build-isolation-package = ["dietgpu"]
```

### From source (development mode)

```bash
git clone --recursive https://github.com/yuxuan-z19/dietgpu.git
cd dietgpu
uv pip install -e .    # this repo's [tool.uv] disables isolation automatically

# or with pip (build tools must already be present):
pip install scikit-build-core ninja cmake
pip install -e . --no-build-isolation
```

No manual CMake or make commands needed.

### Build options

Set these as environment variables before installing:

- `TORCH_CUDA_ARCH_LIST="8.9"` — target GPU architecture, PyTorch dotted form. **Recommended**: one knob drives both torch's and dietgpu's flags. `DIETGPU_CUDA_ARCHITECTURES="89"` is the CMake numeric alternative (for `-real`/`-virtual` suffixes), but setting only it lets torch append an architecture of its own. Multiple architectures: `"7.0;8.0;8.9"` / `"70;80;89"`; each one multiplies build time and size.
- `CMAKE_BUILD_PARALLEL_LEVEL=8` — cap parallel compile jobs (Ninja defaults to roughly one per core). `MAX_JOBS` is a `torch.utils.cpp_extension` convention and is **ignored** here.
- `CMAKE_ARGS="-DDIETGPU_BUILD_TESTS=OFF"` — skip building the gtest executables and googletest.

By default the build probes the local GPUs and targets exactly those (a homogeneous multi-GPU machine is de-duplicated to one architecture). With no GPU visible *and* neither architecture variable set, it falls back to **every** architecture nvcc supports — much slower build, much larger binaries. Pin one of the two variables for CI, containers, cross compilation, or non-NVIDIA accelerators.

### Manual CMake build

```bash
git clone --recursive https://github.com/yuxuan-z19/dietgpu.git
cd dietgpu && mkdir build && cd build
cmake .. -G Ninja
cmake --build .
```

- `TorchConfig.cmake` not found: add the output of `python -c 'import torch;print(torch.utils.cmake_prefix_path)'` to `CMAKE_PREFIX_PATH`.
- `third_party/ng-log ... does not contain a CMakeLists.txt`: the submodules are missing — run `git submodule update --init --recursive`.

## Quick start

### Simple API

```python
import torch
import dietgpu

dev = torch.device("cuda:0")
tensors = [
    torch.randn(10000, dtype=torch.float16, device=dev),
    torch.randn(20000, dtype=torch.float16, device=dev),
]

compressed = dietgpu.compress_data_simple(True, tensors, checksum=True)
decompressed = dietgpu.decompress_data_simple(True, compressed, checksum=True)

for orig, decomp in zip(tensors, decompressed):
    assert torch.equal(orig, decomp)
```

### Batch API with full control

```python
# continues from the example above
tensors = [torch.randn(10000, dtype=torch.bfloat16, device=dev) for _ in range(5)]
temp = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=dev)

comp, sizes, mem_usage = dietgpu.compress_data(
    True, tensors, checksum=True, temp_mem=temp
)

# comp is a [numInBatch, maxCompressedSize] matrix: trim each row to the byte
# count the GPU reported in sizes (whatever follows in a row is padding).
sizes_cpu = sizes.cpu()
comp_list = [comp[i].narrow(0, 0, int(sizes_cpu[i])) for i in range(len(tensors))]

out = [torch.empty_like(t) for t in tensors]
dietgpu.decompress_data(True, comp_list, out, checksum=True, temp_mem=temp)

for orig, decomp in zip(tensors, out):
    assert torch.equal(orig, decomp)
```

`compress_data_split_size` / `decompress_data_split_size` compress one tensor as several independently compressed parts and reassemble them into a single output. See [examples/](examples/) for these and more (float8 payloads, MXFP two-member layout, 2:4 sparsity, preallocated buffers, profiling, and `low_precision_bench.py` for reproducible FP8/FP4 ratio and throughput numbers), and the upstream [wiki](https://github.com/facebookresearch/dietgpu/wiki) for design documentation. Verify the install with `dietgpu.__version__` and the round trip above.

## Supported data types

With `compress_as_float=True` (float codec): `torch.float16`, `torch.bfloat16`, `torch.float32`. The high byte of each word (sign + exponent, plus 2 mantissa bits for float16) goes through ANS; the remaining bytes are stored raw.

With `compress_as_float=False` (byte codec): the dtype is not inspected — the tensor is consumed as `numel * element_size` raw bytes and comes back as a flat `torch.uint8` tensor, so restore dtype and shape with `view`. Any dtype works, but data whose redundancy lives above the byte level will not compress well.

- **float8** (`e4m3fn`, `e4m3fnuz`, `e5m2`, `e5m2fnuz`) must use the byte path: a 1-byte word has nothing to split, and the float codec rejects float8 outright. Compare round trips as bytes rather than with `torch.equal` (NaN is not equal to itself); see `test_uint8_float8_payload` in [examples/uint8_test.py](examples/uint8_test.py).
- **Packed sub-byte / block-scaled formats** (FP4 E2M1, MXFP8, MXFP4, NVFP4) arrive as a packed `uint8` payload plus a separate `uint8` scale tensor. Pass them as **two batch members**, not concatenated: each member gets its own ANS table, and the near-pure-exponent scale stream compresses far better with its own table (measured ~2.9% better overall). Splitting 1-byte words into exponent/raw streams was measured and does not pay off — the byte codec already exploits the joint byte statistics.

## Usage notes

- **Pass `temp_mem` to decompression too.** With `None`, a scratch region is allocated and freed on every call, which dominates wall clock. Compression staging is ~1.25 bytes per input byte on the byte path and ~0.625 for float16/bfloat16; decompression needs only O(batch size).
- **Shard along tensor/layer boundaries.** Each batch member gets its own ANS table, so splitting heterogeneous data (different layers, outlier channels, sparse vs dense) is free ratio — measured up to +28% on a mixed-distribution batch, ~0% on homogeneous data. Over-sharding a homogeneous tensor does cost: each member pays a ~544 B fixed header plus per-block state.
- **Member size limit.** A single batch member is capped at `dietgpu.max_uncompressed_size()` bytes (~1.56 GiB on the byte path; the float path counts words and binds tighter). Above it, compression raises a `RuntimeError`. Shard larger tensors:

  ```python
  limit = dietgpu.max_uncompressed_size()
  flat = weight.view(torch.uint8).reshape(-1)
  shards = [flat[i : i + limit] for i in range(0, flat.numel(), limit)]
  comp, sizes, _ = dietgpu.compress_data(False, shards, checksum=True, temp_mem=temp)
  ```

- **Alignment**: byte-path inputs must start on a 4-byte boundary; float decompression outputs must be aligned to the float word size (2 or 4 bytes). Both are checked. No path requires 16-byte alignment.
- **`checksum=True`** verifies data integrity at small overhead.
- **`single_kernel=True`** (opt-in) compresses in one cooperative launch: ~11-14% faster up to ~16 MiB per member, ~8% slower at 64 MiB (RTX 4090, single member), and it holds the whole device while running. Requests that cannot run cooperatively fall back to the multi-launch path with a one-time warning. Only applies at the default block size.
- **`block_size=` (byte path, opt-in)**: 4096 (default), 8192 or 32768 bytes per block. A larger block amortizes the per-block header, improving the ratio most on sparse data (measured ~13% smaller archive at 99.9% zeros, 256 MiB) at the cost of decode latency — and on small inputs it starves the decode grid of warps, so keep 4096 there. Call `dietgpu.measure_block_size(ts_in)` on representative data to get the ratio/latency per size and a recommendation, then pass the chosen `block_size` yourself; nothing changes if you never call it. The archive records its block size, so decompression needs no `block_size` and a batch may mix sizes. The float path is fixed at 4096.
- **2:4 structured sparsity**: `dietgpu.compress_data_sparse_2to4(t)` / `decompress_data_sparse_2to4(arch)` losslessly compress a tensor whose every aligned group of 4 bytes has exactly 2 non-zeros (the Ampere+ sparse tensor-core layout). It splits the data into a pattern-index stream and a non-zero byte stream, each compressed with its own ANS table — measured ~12% smaller than the plain byte path on e4m3 2:4 data (the gain varies with the non-zero byte distribution). Non-2:4 input is rejected with `ValueError`.
- **Zero-block skipping**: `dietgpu.compress_data_zeroskip(t)` / `decompress_data_zeroskip(arch)` records which fixed-size blocks are entirely zero in a bitmap (a sparsity-aware header) and compresses only the non-zero blocks. Measured ~26% smaller on 50% block-structured sparsity and ~66% at 99.99% random zeros; neutral on moderate random sparsity (90–99.9%), whose blocks hold a few non-zeros — use a larger `block_size` for that case instead. `zero_block_size` sets the granularity (default 4096).
- **Archives are not byte-for-byte reproducible**: blocks land in warp completion order, so two runs over the same input produce different bytes. Compressed sizes and decoded output are reproducible, and compression is bit-exact lossless.
- **ANS precision is fixed at 10 bits** in this build; archives written by older dietgpu at precision 9 or 11 cannot be decoded here — re-compress them.

## How it works

The library is batch-oriented: compression and decompression operate on batches of independent, arbitrarily sized arrays, each with its own ANS statistics and independently decompressible output (float batches must share one dtype). Batch size 1 performs well too — for sufficiently large data it is currently somewhat faster than large batches due to work imbalance. Data is treated as unstructured 1-D arrays, so dimensionality does not matter; below ~512 KiB total, compression overheads usually make DietGPU not worth it.

Input is processed in blocks assigned to individual warps — 4 KiB by default, with 8192 and 32768 available opt-in on the byte path (`block_size=`). Block size is a ratio/latency trade-off: larger blocks amortize per-block headers but lengthen each lane's serial rANS chain and measurably hurt decode latency, especially on small inputs. The archive records its block size and decode selects the matching fast path per block, so sizes can be mixed within a batch and old 4096-only archives still decode. Compression and decompression are each fused into a single kernel by default, and all computation stays on device: with properly sized outputs and enough scratch memory, everything runs asynchronously except copying the per-member compressed sizes back to the host. Since the final compressed size is only known on the GPU, `max_any_compressed_size` / `max_float_compressed_size` (and the `*_output_size` batch variants) bound the output region to allocate up front; the byte-path bounds take the same `block_size`.

The design targets CC 3.5+ GPUs; the optional cooperative single-kernel path needs CC 6.0+ and falls back where unsupported. Upstream was developed on V100/A100; this fork is developed and tested on RTX 4090 (sm_89).

## Performance

Performance depends on input entropy, SM count, and batch/data sizes. For typical quasi-Gaussian ML data the exponent carries only ~2.7 bits of entropy, so compressing just the high byte yields ~0.67x for bfloat16 and ~0.85x for float16. Sample runs on an A100, batch size 1, sync/alloc-free PyTorch API:

![non-batch bfloat16 performance](images/dietgpu_bfloat16_nb.png)
![non-batch float16 performance](images/dietgpu_float16_nb.png)

These charts predate the fused single-kernel implementation: the compression ratios still hold exactly, the absolute times do not.

## Planned extensions

- float64 support
- specialized compression of semi-sparse floating point data (>10% zero values)
- persistent NCCL-like all-reduce built on the single-kernel codecs (requires a device-initiated peer path: P2P, NVSHMEM or IBGDA)
- CUB-like APIs for fusing warp-oriented ANS coding into arbitrary user kernels
- int32/int64 compression with a fixed-word LZ-type window history
- embedding table compression with sparse reads/row gathers

## References

Prior GPU-based ANS implementations [to my knowledge](https://encode.su/threads/2078-List-of-Asymmetric-Numeral-Systems-implementations):

- [GST: GPU-decodable Supercompressed Textures](https://gamma.cs.unc.edu/GST/) (part of a texture compression scheme, not a generalized ANS codec)
- Weissenberger and Schmidt, [Massively Parallel ANS Decoding on GPUs](https://dl.acm.org/doi/10.1145/3337821.3337888) (decoder only)

Related GPU entropy coder work:

- Yamamoto et al., [Huffman Coding with Gap Arrays for GPU Acceleration](https://dl.acm.org/doi/10.1145/3404397.3404429)

Related lossless floating point compression work:

- Lindstrom and Isenburg, [Fast and Efficient Compression of Floating-Point Data](https://computing.llnl.gov/projects/fpzip) (CPU-based)
- Yang et al. (Martin Burtscher's group), [MPC: A Massively Parallel Compression Algorithm for Scientific Data](https://www.semanticscholar.org/paper/MPC%3A-A-Massively-Parallel-Compression-Algorithm-for-Yang-Mukka/1ab6910c90ad714e29954ccd69d569eb2003eb20)

Some of these target HPC grid data with local/dimensional correlations. See also [nvCOMP](https://github.com/NVIDIA/nvcomp), NVIDIA's GPU lossless compression library.

## License

DietGPU is licensed with the MIT license, available in the LICENSE file at the top level.

The original work is Copyright (c) Meta Platforms, Inc. and affiliates.
Modifications in this fork are Copyright (c) 2026 Yee Hin Chong (yuxuan-z).

This is an unofficial fork maintained by an individual contributor. It is not endorsed by, sponsored by, or affiliated with Meta Platforms, Inc.
For the upstream project, see https://github.com/facebookresearch/dietgpu.