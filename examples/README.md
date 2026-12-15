# DietGPU Examples

This directory contains example scripts and tests demonstrating how to use the dietgpu library.

## Running Examples

All dependencies (`dietgpu`, `torch`, **and `pytest`**) live in the project's
virtual environment `.venv`, which is **not activated by default**, and `pytest`
is not installed system-wide. That is why a bare `pytest examples/...` fails with
`command not found` while `python examples/...` still works. Run tests through
the venv. Two safe, equivalent ways:

```bash
# 1. venv binaries directly (recommended: never mutates the environment)
.venv/bin/pytest examples/float_test.py

# 2. activate once, then bare `pytest` / `python` work
source .venv/bin/activate
pytest examples/float_test.py
```

The whole functional suite at once — `[tool.pytest.ini_options]` sets
`testpaths = ["examples"]`, so from the repo root `pytest` alone is the same as
`pytest examples/`:

```bash
.venv/bin/pytest examples/ -v -s
```

> ⚠️ **Avoid `uv run` / `uv sync` on this machine.** They re-resolve `.venv`
> against `uv.lock`, which currently pins `torch` to the default-PyPI build
> (`2.15.0+cu132`, i.e. CUDA 13.2). This host's driver (550.x → CUDA 12.4)
> cannot load a cu132 torch, so a single `uv run` silently swaps torch, flips
> `torch.cuda.is_available()` to `False`, and breaks the compiled `dietgpu`
> extension with an ABI `undefined symbol` error. The working combo is
> **`torch 2.6.0+cu124`**. Prefer `.venv/bin/pytest` (it does not touch the env);
> if an `uv run` has already broken it, restore with:
>
> ```bash
> uv pip install 'torch==2.6.0+cu124' --index-url https://download.pytorch.org/whl/cu124
> uv pip install -e . --no-build-isolation   # rebuild the extension against torch 2.6
> ```

### Which file runs under what

| Group                                                                                                                                                                                                                                                          | `.venv/bin/python <file>`                             | `.venv/bin/pytest <file>`                                                          | auto-collected by `pytest examples/` |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- | ---------------------------------------------------------------------------------- | ------------------------------------ |
| `float_test.py`, `ans_test.py`, `uint8_test.py`, `bytes_test.py`, `pipeline_test.py`, `lz4_test.py`, `auto_test.py`, `checkpoint_test.py`, `quickstart_test.py`, `learned_test.py`, `learned_usage_test.py`                                                    | ✅ standalone report (via `if __name__ == "__main__"`) | ✅ collects `def test_*()`                                                          | ✅ yes (matches `*_test.py`)          |
| `float_test_profiling.py`                                                                                                                                                                                                                                      | ✅ runs `unittest.main()`                              | ⚠️ works only when the file is passed explicitly (collected as `unittest.TestCase`) | ❌ no (name is `*_profiling.py`)      |
| `benchmark/benchmark.py`, `benchmark/learned_bench.py`, `benchmark/learned_vs_batched.py`, `benchmark/low_precision_bench.py`, `benchmark/transform_bench.py`, `benchmark/checkpoint_bench.py`, `benchmark/offload_bench.py`, `benchmark/distributed_bench.py` | ✅ runs the benchmark                                  | ⚠️ `0 items collected` (no `test_*`; pytest skips it)                               | ❌ no                                 |
| `model_comp/compress_model.py`, `model_comp/verify_model.py` (+ shared `model_contract.py`)                                                                                                                                                                    | ✅ packs / verifies a model directory                  | ⚠️ `0 items collected` (no `test_*`; pytest skips it)                               | ❌ no                                 |

In short: the eleven `*_test.py` files are **dual-mode** (both runners work),
`float_test_profiling.py` is dual-mode **if you name the file** under pytest,
and the eight benchmark scripts are **python-only**. All benchmark/bench
scripts, their gitignored `benchmark/fragments/*.md` outputs and the merged
[`benchmark/BENCHMARKS.md`](benchmark/BENCHMARKS.md) live together in
[`examples/benchmark/`](benchmark/); functional tests stay in `examples/`.
Regenerate the merged view with `.venv/bin/python
examples/benchmark/collect_reports.py` after any bench.

### Quick start (the whole public surface)

Everything works right after `import dietgpu` — `quickstart_test.py` pins this
contract:

```python
import torch
import dietgpu

t = torch.randn(1 << 20, device="cuda", dtype=torch.bfloat16)
blob = dietgpu.compress(t)  # one call, automatic policy
t2 = dietgpu.decompress(blob)  # exact dtype/shape restore

dietgpu.compress_to_bytes(False, [t, t])  # batch -> one self-describing container
dietgpu.Pipeline().transform("delta", element_size=4).codec("ans_byte")
dietgpu.checkpoint.save_state_dict(sd, "ckpt.dgc")
dietgpu.lz4.compress(data)  # codec submodules: lz4 / learned / transform
```

```bash
.venv/bin/pytest examples/quickstart_test.py
.venv/bin/python examples/quickstart_test.py
```

### Float Compression Test

```bash
# pytest
.venv/bin/pytest examples/float_test.py -v

# or standalone, which prints a per-check report
.venv/bin/python examples/float_test.py
```

### ANS Compression Test

```bash
# pytest
.venv/bin/pytest examples/ans_test.py

# or standalone, which prints a per-check report
.venv/bin/python examples/ans_test.py
```

### uint8 Compression Test

```bash
# pytest (functional tests)
.venv/bin/pytest examples/uint8_test.py -v -s

# or standalone, which prints a per-check report
.venv/bin/python examples/uint8_test.py
```

The uint8 tests cover the byte-wise ANS codec (`compress_as_float=False`):
- Simple, batched, preallocated-buffer and split-size API round-trips
- Compression ratio vs. byte distribution (zeros / skewed / uniform random)
- Checksum detection of a corrupted archive
- Shape flattening to a byte stream, empty tensors, non-multiple-of-4 sizes
- float8 (e4m3fn / e5m2 / fnuz) payloads, including the NaN verification pitfall
- Opt-in `block_size` (4096 / 8192 / 32768): byte-exact round-trips, self-describing
  decode, mixed-size batches, and the `measure_block_size` tuning interface
- MXFP8 / NVFP4 payload+scale as two batch members (beats concatenation)
- 2:4 structured sparsity codec: lossless round-trips over all 6 patterns, ratio
  gain vs the plain byte path, rejection of non-2:4 input
- Zero-block skipping codec: sparsity-aware bitmap, gain on structured / very-high
  sparsity, neutrality on moderate random sparsity, edge cases
- Input requirements (contiguous CUDA tensors) and 64 MB throughput

### Bytes Serialization Test

```bash
.venv/bin/pytest examples/bytes_test.py -v -s

# or standalone
.venv/bin/python examples/bytes_test.py
```

Covers `compress_to_bytes` / `decompress_from_bytes`: byte- and float-path
round-trips with dtype/shape restoration, float8 payloads, empty / 0-dim /
non-contiguous inputs, the `device=` argument, file persistence, and rejection
of truncated or bad-magic containers.

### Performance Profiling

```bash
# Run all profiling tests (recommended: unittest.main() standalone report)
.venv/bin/python examples/float_test_profiling.py 2>/dev/null

# Or with pytest (the *_profiling.py name does NOT match pytest's default
# *_test.py glob, so `pytest examples/` skips it — pass the file explicitly)
.venv/bin/pytest examples/float_test_profiling.py -v -s

# Run specific profiling tests
.venv/bin/pytest examples/float_test_profiling.py::TestFloatCodecProfiling::test_multi_size_serial_compression -v -s
.venv/bin/pytest examples/float_test_profiling.py::TestFloatCodecProfiling::test_multi_size_batch_compression -v -s
.venv/bin/pytest examples/float_test_profiling.py::TestFloatCodecProfiling::test_pipeline_compression_mode -v -s
```

The profiling tests include:
- **Multi-size serial compression**: Tests 128MB to 2048MB data sizes in single tensor mode
- **Multi-size batch compression**: Tests batch mode with batch_size=10
- **Pipeline compression mode**: Tests sequential compression/decompression of multiple tensors
- All tests cover bfloat16, float16, and float32 data types
- Each test measures compression/decompression time, throughput, compression ratio, and peak memory usage

### Benchmark Script

```bash
# Run benchmark (standalone script, not pytest)
.venv/bin/python examples/benchmark/benchmark.py
```

### Low-Precision Benchmark

Reproducible FP8/FP4 ratio and throughput numbers for the byte path, plus the
block-size sweep, MXFP8 two-member layout, and 2:4 structured sparsity:

```bash
.venv/bin/python examples/benchmark/low_precision_bench.py
.venv/bin/python examples/benchmark/low_precision_bench.py --sizes 16 256 --iters 20
```

### Learned / Context Compression

`dietgpu.learned` codes int32 symbols against **externally supplied** probability
models. Start with the usage guide, which shows how to build those models:

```bash
# usage guide: four model sources, end to end, with a readable report
.venv/bin/python examples/learned_usage_test.py
.venv/bin/pytest examples/learned_usage_test.py -v -s

# functional coverage of the codec itself
.venv/bin/pytest examples/learned_test.py -v -s

# throughput / real-archive-ratio benchmark
.venv/bin/python examples/benchmark/learned_bench.py
.venv/bin/python examples/benchmark/learned_bench.py --interleaves 32 --reuse-buffers

# batched-vs-learned decision figure (writes images/dietgpu_learned_vs_batched.png)
.venv/bin/python examples/benchmark/learned_vs_batched.py
.venv/bin/python examples/benchmark/learned_vs_batched.py --quick
```

## Model Directory rANS Archive (cross-device check)

`model_comp/` packs a whole model directory through the byte rANS path into
`assets/…` as DGPC v2 containers plus a sha256 manifest, so an archive written
on one CUDA configuration can be decoded and hash-checked on a second one:

```bash
.venv/bin/python examples/model_comp/compress_model.py --src MODEL_DIR --out ASSETS_DIR
.venv/bin/python examples/model_comp/verify_model.py --assets ASSETS_DIR
```

Instead of `--src`, `compress_model.py` accepts `--model org/name --platform
modelscope|huggingface` and resolves the model's local cache directory (its
`MODELSCOPE_CACHE` / `HF_HUB_CACHE` / `HF_HOME` env vars first). With
`--restore-out`, `verify_model.py` then hashes the restored files against that same
cache as an end-to-end check.

`model_contract.py` in the same folder holds the manifest schema and the helpers
both CLIs use, so the packer cannot write a field the verifier would misread.
See [`model_comp/README.md`](model_comp/README.md) for the workload, the measured
numbers, the failure-attribution table and the tuning knobs.

## Available Examples

- **quickstart_test.py** - Dual-mode UX contract tests: the one-call
  `dietgpu.compress` / `dietgpu.decompress` policy API across dtypes and
  policies, the batch bytes containers, Pipeline, sparsity presets, codec
  submodules and checkpoint storage — all reachable right after `import dietgpu`
- **float_test.py** - Dual-mode (`pytest` + standalone) checks for float16,
  bfloat16, and float32 compression (functional tests)
- **ans_test.py** - Dual-mode (`pytest` + standalone) checks for byte-level ANS
  compression (functional tests), including the opt-in external `histogram=`
  input and mixed-dtype batches
- **uint8_test.py** - Pytest tests and a standalone report for compressing `torch.uint8`
  tensors with the byte-wise ANS codec: correctness, compression ratio per byte
  distribution, checksum behavior, shape handling, float8 payloads and edge cases
- **bytes_test.py** - Pytest tests and a standalone report for the
  `compress_to_bytes` / `decompress_from_bytes` serialization helpers
- **pipeline_test.py** - Pytest tests and a standalone report for the
  Pipeline runtime: transform chains (shuffle/delta/xor/rle/bitpack/2:4/
  zero-block), terminal codecs, DGPC v3 containers, XOR reference contract,
  validation errors, legacy container compatibility
- **lz4_test.py** - Pytest tests and a standalone report for the LZ4 codec:
  round trips, CPU liblz4 interoperability in both directions (skips without
  the `lz4` package), corrupt-stream handling, Pipeline transform chains
- **auto_test.py** - Pytest tests and a standalone report for the automatic
  compression policies (fast/balanced/ratio), including the quantitative
  no-inflation gates on dense data
- **checkpoint_test.py** - Pytest tests and a standalone report for checkpoint
  integration: state-dict/module round trips, incremental XOR checkpoints,
  torch.save / safetensors-style hooks, corruption handling
- **benchmark/transform_bench.py** - Python-only benchmark: the Phase 1/2 measurement
  gates (shuffle matrix, XOR on real training checkpoint pairs, delta +
  bitpacking, LZ4 vs byte ANS / CPU liblz4); writes
  `benchmark/fragments/transform.md`
- **benchmark/checkpoint_bench.py** - Python-only benchmark: checkpoint storage and
  save/restore time (torch.save vs dietgpu full vs incremental); writes
  `benchmark/fragments/checkpoint.md` (~1M-param default); `--hidden/--layers`
  scale the trained model up (`--hidden 9216 --layers 8` ≈ 0.51B params,
  output in `benchmark/fragments/checkpoint_large.md` via `--report`), and
  `--state-dict` measures a saved production snapshot
- **benchmark/offload_bench.py** - Python-only benchmark: effective PCIe offload
  bandwidth, raw vs compressed; writes `benchmark/fragments/offload.md`
- **benchmark/distributed_bench.py** - Python-only benchmark: 2-rank gloo gradient
  exchange, baseline all_reduce vs compressed send/recv; writes
  `benchmark/fragments/distributed.md`
- **learned_test.py** - Pytest tests and a standalone report for the learned /
  context compression mode (`dietgpu.learned`): rANS and tANS round-trips,
  CompressAI-style `TorchANSInterface`, inverse-CDF lookup, in-stream sentinel
  bypass (including the full int32 range and 16-bit sign extension), offsets,
  per-distribution `num_freqs`, tANS lane-group interleave factors, opt-in output
  buffer reuse, caller-supplied output buffers, compact stream serialization, and
  guards that the **default** configuration really compresses (ratio measured on
  the serialized archive, not on payload bits)
- **learned_usage_test.py** - End-to-end **usage guide** for `dietgpu.learned`:
  how to build the probability model the codec consumes. Four model sources
  (static histogram, per-channel context histogram, discretized Gaussian with
  `offsets`, and a trainable neural entropy model), each verified lossless through
  encode → serialize → decode on a fresh coder. Also demonstrates the two
  consistency rules (bit-identical PMFs at both ends, `indexes` as side
  information) and the headline lesson that **model quality decides the ratio** —
  a mismatched model makes the archive larger than the input. Includes the
  `discretized_gaussian_pmf` helper and the numerical traps (clamp in log space
  before `exp`; floor counts so no symbol quantizes to zero slots)
- **model_comp/model_contract.py** - Shared library for the two scripts below: the
  `manifest.json` schema as dataclasses (`Manifest` / `Codec` / `FileEntry` /
  `Part`), size and sha256 helpers, scratch sizing, the environment probe with
  its drift comparison, and the `--model` / `--platform` / `--revision` lookup that
  maps an `org/name` id onto a modelscope or huggingface cache directory
- **model_comp/compress_model.py** - Python-only: pack a model directory into
  `assets/…` DGPC v2 containers (byte rANS, one ANS table per `--chunk-size`
  member, `--block-size` honoured via `compress_data_simple` + `container.write_v2`,
  undersized files copied raw) plus a sha256 manifest, then decode-everything as
  a self check on the packing machine; the source is `--src`, else the local cache
  of `--model`, else the built-in default
- **model_comp/verify_model.py** - Python-only: the other half of a cross-device
  test — re-read the containers from disk, decode with the local build, compare
  every file against the manifest hashes; `--archives-only` checks transfer
  integrity without a GPU, `--restore-out` emits a usable model directory and,
  when the platform cache is present, gets hashed against it as an end-to-end check
- **benchmark/learned_vs_batched.py** - Generates the **batched-vs-learned decision figure**
  (`images/dietgpu_learned_vs_batched.png`, 2x2): archive ratio per data scenario,
  per-call latency vs payload size, learned ratio vs model cross-entropy (with and
  without a count floor, showing the bypass expansion cliff), and ratio vs number
  of contexts. All ratios are real serialized archives and every round trip is
  asserted lossless; prints the underlying tables. `--quick` for a fast pass
- **benchmark/learned_bench.py** - Standalone throughput / ratio benchmark for the learned
  mode (rANS vs tANS across batch size, distribution count and precision).
  Reports the real serialized archive ratio separately from pure payload
  entropy efficiency; `--bypass` enables in-stream bypass, `--interleaves G`
  selects the tANS lane-group width, `--reuse-buffers` enables buffer caching
- **float_test_profiling.py** - Comprehensive performance profiling with timing, throughput, compression ratio, and memory metrics
  - Multi-size serial/batch compression tests (128MB - 2048MB)
  - Pipeline compression mode tests
  - Coverage for bfloat16, float16, float32 with/without temp memory
- **benchmark/benchmark.py** - Standalone benchmarking script for performance evaluation (run directly with Python)
- **benchmark/low_precision_bench.py** - Standalone FP8/FP4 byte-path benchmark: ratio and
  throughput vs data form, block-size sweep, MXFP8 two-member layout, and 2:4
  structured sparsity (run directly with Python)

## Installation

See the main [README.md](../README.md) for installation instructions.

## API Documentation

See the main [README.md](../README.md) for complete API documentation and usage examples.
