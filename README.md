# DietGPU: GPU-based lossless compression for numerical data

**Original Author:** Jeff Johnson (@wickedfoo), `jhj _at_ fb.com`  
**Fork Maintainer:** Yee Hin Chong (@yuxuan-z19), `yuxuan-z19 _at_ qq.com`

> **Note:** This is a fork of the original [DietGPU](https://github.com/facebookresearch/dietgpu) project by Meta Platforms (now archived), with modernization updates, improved packaging, and support for CUDA-compatible accelerators beyond NVIDIA (e.g. Alibaba T-Head PPU).

DietGPU is a library for fast specialized lossless compression of data on CUDA-compatible devices, meant for ML/HPC applications. It contains the first publicly available GPU-based generalized [asymmetric numeral system (ANS)](https://en.wikipedia.org/wiki/Asymmetric_numeral_systems) compressor and decompressor, a GPU analogue to Yann Collet's [FSE](https://github.com/Cyan4973/FiniteStateEntropy) library. It consists of three parts:

- **ANS entropy codec**: a byte-oriented rANS entropy coder operating at ~250-410 GB/s on an A100 for reasonable data sizes.
- **Floating point codec**: fast lossless compression of unstructured floating point data (the high byte of each word goes through ANS, the rest is stored raw), operating at ~250-600 GB/s on an A100.
- **Learned / context codec** (`dietgpu.learned`): rANS and tANS over int32 symbols against **externally supplied** probability models, with a per-symbol distribution index — the entropy-coding layer for learned / neural compression ([CompressAI](https://github.com/InterDigitalInc/CompressAI) / [torchac](https://github.com/fab-jul/torchac) / [torch_ans](https://github.com/worldlife123/torch_ans) style). See [when to use it instead of the bulk path](#when-to-use-learned-vs-the-bulk-path).

All three are available as C++ (raw device pointers) and Python/PyTorch (tensor) APIs. The emphasis is speed over compression ratio: spending GPU compute to shrink data sent over PCIe / NVLink / Ethernet / InfiniBand can raise effective interconnect speed by 10-30%, which translates into end-to-end gains for large-scale distributed training.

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

`compress_data_split_size` / `decompress_data_split_size` split one tensor into independently compressed parts and reassemble a single output. See [examples/](examples/) for these and more (float8, MXFP two-member layout, 2:4 sparsity, preallocated buffers, `low_precision_bench.py`), and the upstream [wiki](https://github.com/facebookresearch/dietgpu/wiki). Verify the install with `dietgpu.__version__` and the round trip above.

### Serialization to bytes

For checkpoints or any storage that speaks Python bytes rather than CUDA tensors, `compress_to_bytes` / `decompress_from_bytes` wrap the archives in a small self-describing container that records each member's dtype and shape, so the restored tensors need no `view` / `reshape`:

```python
data = dietgpu.compress_to_bytes(True, tensors, checksum=True)   # -> bytes
restored = dietgpu.decompress_from_bytes(data, checksum=True)    # -> list[Tensor]
# restored matches the originals in dtype, shape and values; device= can
# place the results elsewhere (decompression itself runs on CUDA).
```

### Learned / context API

For learned / neural compression, where the probability model comes from your
network rather than from the data's own histogram:

```python
# continues from the example above
from dietgpu import learned

pmf = torch.rand(64, 256, device=dev)          # your model's PMFs [num_dist, alphabet]
pmf = pmf / pmf.sum(dim=1, keepdim=True)
coder = learned.TorchANSInterface(freq_precision=12, device=dev)
coder.init_params(pmf)                        # quantize once, reuse across calls

symbols = torch.randint(0, 256, (2048, 1024), dtype=torch.int32, device=dev)
indexes = torch.randint(0, 64, (2048, 1024), dtype=torch.int32, device=dev)
stream = coder.encode_with_indexes(symbols, indexes)   # indexes routes each symbol
assert torch.equal(coder.decode_with_indexes(stream, indexes), symbols)

blob = stream.to_bytes()                      # compact archive, no table inside
# the decoder rebuilds the SAME pmf, then:
# learned.LearnedStream.from_bytes(blob, device=dev)
```

For one-shot use there is a functional form mirroring `dietgpu.compress_data_simple`
— no instance to manage, at the cost of rebuilding the tables on every call (keep a
`TorchANSInterface` when coding repeatedly against the same model):

```python
# continues from the example above
stream = learned.compress_data_simple(pmf, symbols, indexes)
restored = learned.decompress_data_simple(stream, pmf, indexes)
assert torch.equal(restored, symbols)
# coding parameters travel in the stream; the decoder only needs the same pmf
# and indexes. Serialize with stream.to_bytes() as above.
```

See [when to choose it over the bulk path](#when-to-use-learned-vs-the-bulk-path)
and [examples/learned_usage_test.py](examples/learned_usage_test.py) for building
real models (histograms, discretized Gaussians, trainable entropy nets).

## Supported data types

With `compress_as_float=True` (float codec): `torch.float16`, `torch.bfloat16`, `torch.float32`. The high byte of each word (sign + exponent, plus 2 mantissa bits for float16) goes through ANS; the remaining bytes are stored raw.

With `compress_as_float=False` (byte codec): the dtype is not inspected — the tensor is consumed as `numel * element_size` raw bytes and comes back as a flat `torch.uint8` tensor, so restore dtype and shape with `view`. Any dtype works, but data whose redundancy lives above the byte level will not compress well.

- **float8** (`e4m3fn`, `e4m3fnuz`, `e5m2`, `e5m2fnuz`) must use the byte path (a 1-byte word has nothing to split; the float codec rejects it). Compare round trips as bytes, not `torch.equal` (NaN != NaN); see [examples/uint8_test.py](examples/uint8_test.py).
- **Packed sub-byte / block-scaled formats** (FP4 E2M1, MXFP8, MXFP4, NVFP4): pass the packed `uint8` payload and the `uint8` scale tensor as **two batch members**, not concatenated — each gets its own table and the near-pure-exponent scale stream compresses better alone (~2.9% measured). Splitting 1-byte words into exponent/raw streams does not pay off.

## Usage notes

- **Pass `temp_mem` to compression *and* decompression.** With `None` a scratch region is allocated and freed per call, dominating wall clock. Staging is ~1.25 B per input byte (byte path) / ~0.625 (fp16/bf16); decompression needs only O(batch).
- **Shard along tensor/layer boundaries.** Each member gets its own ANS table, so splitting heterogeneous data is free ratio (up to +28% measured); over-sharding homogeneous data costs a ~544 B header per member.
- **Member size limit**: `dietgpu.max_uncompressed_size()` bytes (~1.56 GiB byte path). Above it compression raises; shard with `flat[i : i + limit]` over `t.view(torch.uint8).reshape(-1)`.
- **`histogram=` (byte path, opt-in)**: exact per-member byte counts `[len(ts_in), 256]` int32 skip the histogram kernel. Counts must match the data exactly or the archive corrupts; disables `single_kernel`.
- **Alignment**: byte inputs on a 4-byte boundary; float outputs aligned to the word size. Checked; no 16-byte requirement.
- **`checksum=True`** verifies integrity at small overhead.
- **`single_kernel=True`** (opt-in): one cooperative launch, ~11-14% faster up to ~16 MiB/member but ~8% slower at 64 MiB and holds the whole device; falls back with a warning where unsupported. Default block size only.
- **`block_size=` (byte path, opt-in)**: 4096 / 8192 / 32768. Larger amortizes per-block headers (best on sparse data, ~13% smaller at 99.9% zeros) but hurts decode latency and starves small grids. Tune with `dietgpu.measure_block_size(ts_in)`; the archive records its size so decode needs no argument and batches may mix. Float path fixed at 4096.
- **2:4 sparsity**: `compress_data_sparse_2to4` / `decompress_data_sparse_2to4` for the Ampere+ layout (2 non-zeros per aligned 4 bytes); ~12% smaller than the byte path on e4m3 2:4. Non-2:4 input raises `ValueError`.
- **Zero-block skipping**: `compress_data_zeroskip` / `decompress_data_zeroskip` bitmap-skips all-zero blocks; ~26% smaller at 50% block sparsity, ~66% at 99.99% random zeros, neutral at 90-99.9% (use a larger `block_size` there). `zero_block_size` sets granularity.
- **Archives are not byte-for-byte reproducible** (warp completion order); sizes and decoded output are, and compression is bit-exact lossless.
- **ANS precision is fixed at 10 bits** here; older precision-9/11 archives cannot be decoded — re-compress.

## Learned / context compression mode

`dietgpu.learned` is a separate codec for **learned / neural compression** (the
CompressAI / torchac / torch_ans use case), distinct from the bulk byte/float
fast path above. It codes int32 symbols against **externally supplied
distributions** (a model's PMFs), with a per-symbol `indexes` tensor selecting the
distribution. The decoder rebuilds the same tables from the same PMFs, so the
bitstream carries no table.

### When to use `learned` vs the bulk path

The deciding question is **where the probability model comes from**. The bulk path
builds its own histogram of the data and stores the resulting table in the archive;
`learned` takes the model from you and stores no table, so the decoder must be able to
rebuild the same PMFs.

|                                                        | bulk `compress_data`                      | `dietgpu.learned`                      |
| ------------------------------------------------------ | ----------------------------------------- | -------------------------------------- |
| Probability model                                      | built from the data's own histogram       | **supplied by you** (a model's PMFs)   |
| Distribution per symbol                                | one table per batch member                | **per symbol**, selected by `indexes`  |
| Symbol type                                            | `uint8` bytes, or fp16/bf16/fp32 exponent | **int32**; alphabet not capped at 256  |
| Table in the archive                                   | yes (~544 B header per member)            | **no** — rebuilt from the same PMFs    |
| Decoder needs                                          | the archive alone                         | the archive **and the identical PMFs** |
| Float exponent split                                   | yes (`compress_as_float=True`)            | no                                     |
| Sparsity transforms (2:4, zero-block, `block_size=`)   | yes                                       | no                                     |
| `checksum=` integrity check, `temp_mem=` scratch reuse | yes                                       | no (needs no scratch; no checksum)     |
| C++ raw-pointer API                                    | yes (`GpuANSCodec.h`)                     | yes (`learned/LearnedCodec.h`)         |
| Input shape                                            | arbitrary 1-D members, ~1.56 GiB each     | `[B, N]` rows, one warp per row        |

**Reach for `learned` when:** the entropy-coding stage of a learned / neural
compressor (a hyperprior or autoregressive model emits a PMF per position —
`TorchANSInterface` mirrors the CompressAI / torchac contract); different
positions need different distributions (`indexes` routes each symbol); or the
symbols are not bytes (int32 indices, alphabet > 256, per-distribution `offsets`
/ `num_freqs`). In-stream bypass makes any int32 round-trip exactly.

**Stay on the bulk path when:** compressing weights / activations / gradients for
transfer or all-reduce (no model, byte-level redundancy); the data is fp16 / bf16
/ fp32 (float exponent split) or FP8 / FP4 / MXFP / NVFP4 (byte path, payload +
scales as two members); you need the sparsity transforms, `checksum=`,
`temp_mem=` or the large member cap; or the decoder cannot reproduce the PMFs.

**Measured head to head** (RTX 4090, identical data, both round trips verified lossless):

| Data                                                                                   | bulk path                                     | `learned`                                       |
| -------------------------------------------------------------------------------------- | --------------------------------------------- | ----------------------------------------------- |
| 8 MiB of int32 symbols drawn from 64 known skewed PMFs (alphabet 256, per-row context) | 2,856,080 B (0.340x), 61 us enc / 60 us dec   | **2,110,238 B (0.252x), 34 us enc / 37 us dec** |
| 64 MiB quasi-Gaussian bf16 weights, no model                                           | **float 0.674x, 220 us**; byte 0.808x, 342 us | byte-view, 2 ctx: 0.696x (no exponent split)    |

On the symbol data `learned` is **1.35x smaller and ~1.7x faster** both ways (the byte
path models four bytes per int32 with one table); on bf16 weights the float codec's
exponent split wins instead. Ratios are data-dependent — measure your own with
[examples/learned_bench.py](examples/learned_bench.py).

![batched vs learned: compression effect and overhead](images/dietgpu_learned_vs_batched.png)

Reading the figure (RTX 4090, real serialized archives, all round trips lossless;
regenerate with `.venv/bin/python examples/learned_vs_batched.py`):
**(a)** `learned` wins only with a model to exploit (0.252 vs 0.341 at 64 contexts);
with a single global histogram it ties the byte path (0.834 vs 0.833). On bf16 it can
code the byte view with a 2-context (high/low byte) model, reaching 0.696 — close to
but above the float codec's 0.674, since `learned` has no exponent split.
**(b)** Both paths have a tens-of-us per-call floor; `learned`
is cheaper to ~16 MiB here, batched decode overtakes past ~64 MiB — pick by your
typical size. **(c)** Ratio tracks model cross-entropy; without a count floor,
zero-probability symbols bypass at 32 bits and the archive **expands past 1.0**.
**(d)** With genuinely different contexts the gain grows with K (~1.9x here); with
K=1 expect little.

Caveats: `learned` is row-oriented (needs thousands of rows to saturate; below that
you pay a flat ~14-20 us dispatch), and `use_bypass=False` makes out-of-range symbols
a contract violation.

### API and options

The [Quick start](#learned--context-api) shows the high-level `TorchANSInterface`
(`init_params` / `encode_with_indexes` / `decode_with_indexes`). Low-level tensor ops
(`build_tables` / `encode` / `decode`, and `tans_*`) expose the buffers directly and
accept caller-supplied `words_out` / `states_out` / `num_words_out` / `out`.
`init_params` takes float PMFs or int counts plus optional per-distribution `offsets`
(applied in-kernel) and `num_freqs` (per-distribution alphabet sizes).

- **Variants**: `impl="rans32_16"` (default, warp-interleaved, one warp per row) for
  large batches; `impl="tans32"` / `"tans16"` / `"tans8"` (FSE table-driven,
  single-access decode) for decode-heavy small-alphabet workloads. The three tANS
  names differ only in the table-log cap they enforce (15 / 15 / 7) and share one kernel.
- **tANS interleave**: `num_interleaves` in `{1,2,4,8,32}` lets G lanes share a row's
  payload cursor, trading archive size for throughput; default 1 is the smallest
  archive. rANS accepts only 32.
- **Buffer reuse**: `reuse_buffers=True` caches outputs keyed by `(B, N)`; a returned
  tensor is **overwritten by the next same-shape call**, so consume or serialize it
  first. Off by default.
- **Precision**: `freq_precision` in `[7, 15]`, runtime-parameterized (kernels stay a
  single instantiation). Decode inverse-CDF table log via `inverse_cdf_precision`
  (`"auto"` / `-1`, or an int); auto is tuned to the per-distribution row footprint.
- **Bypass is in-stream**: `use_bypass=True` (default) reserves a sentinel slot; an
  out-of-range or zero-probability symbol codes as sentinel + `bypass_precision` raw
  bits (32 default so any int32 round-trips; 16 sign-extends). No per-position side
  arrays, and in-range symbols cost zero extra bits.
- **Compact serialization**: `to_bytes()` writes a header, per-row byte lengths, then
  each row's valid payload only — never the device buffers' worst-case padding.
  `nbytes()` reports the exact size. Format v2; the pre-release v1 layout is rejected.

### Building the probability model

The codec never builds a model — you supply `freqs [K, S]` and `indexes [B, N]`.
Sources, cheapest first: a static histogram (`torch.bincount`, `indexes` all zero);
per-channel / group histograms with `+1` smoothing; an analytic discretized
distribution (CompressAI `GaussianConditional` style, no training statistics); or a
hyperprior / autoregressive net trained on the symbols' negative log-likelihood.
[examples/learned_usage_test.py](examples/learned_usage_test.py) runs all four end to
end, including a trained tiny entropy model and the `discretized_gaussian_pmf` helper.

Three rules decide success: **the model must fit** (ratio ≈ cross-entropy / 32 bits;
a mismatched model expands past 1.0 — floor counts to 1 so no symbol quantizes to
zero slots and bypasses); **both ends must rebuild bit-identical tables**
(deterministic inference, matching `freq_precision` / `use_bypass` / `offsets` /
`num_freqs`; this path has **no checksum**, so a mismatched decode is undefined
behaviour, not an error); and **`indexes` is side information** the decoder must also
have (transmit it or recompute it).

Throughput / ratio: `examples/learned_bench.py` (rANS ~147 / ~103 Gsymbol/s enc / dec
amortized at 2048 rows; real archive ~0.25 rANS / ~0.23 tANS of raw int32).

## How it works

Batch-oriented: each member is an independent, arbitrarily sized 1-D array with its
own ANS statistics and independently decompressible output (float batches share one
dtype); dimensionality is irrelevant, and below ~512 KiB total the overheads usually
make compression not worth it. Input is processed in per-warp blocks (4 KiB default,
8192 / 32768 opt-in via `block_size=`) — a ratio/latency trade-off recorded in the
archive, so batches may mix sizes. Compression and decompression are each fused into
a single kernel by default and stay on device; with sized outputs and enough scratch,
everything is asynchronous except copying per-member compressed sizes to the host.
`max_any_compressed_size` / `max_float_compressed_size` (and `*_output_size` variants)
bound the output region to allocate up front.

Targets CC 3.5+; the optional cooperative single-kernel path needs CC 6.0+ and falls
back where unsupported. Upstream developed on V100/A100; this fork on RTX 4090 (sm_89).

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