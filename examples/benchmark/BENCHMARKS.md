# DietGPU Benchmark Reports

Merged view of every measurement produced by the scripts under
`examples/benchmark/`. Each script writes its own fragment into
`examples/benchmark/fragments/` (gitignored); re-run
`.venv/bin/python examples/benchmark/collect_reports.py` after any bench to
refresh this file.

Last regenerated: 2026-12-14

## PCIe offload end-to-end

Device: NVIDIA GeForce RTX 4090; 256 MiB payloads, pinned staging.
Effective GB/s = original bytes / wall time (compress+copy+decompress).
Regenerate: `.venv/bin/python examples/benchmark/offload_bench.py`.

| dtype | raw MB | archive ratio | raw GB/s | compressed effective GB/s |
|---|---|---|---|---|
| torch.float16 | 268.4 | 0.861 | 12.9 | 12.7 |
| torch.bfloat16 | 268.4 | 0.674 | 12.9 | 15.8 |
| torch.float32 | 268.4 | 0.837 | 12.9 | 13.2 |


---

## Distributed gradient exchange (gloo, host staging)

Device: NVIDIA GeForce RTX 4090; 2 ranks, 17 MB fp32/rank.
Regenerate: `.venv/bin/python examples/benchmark/distributed_bench.py`.

| path | ms/iter |
|---|---|
| baseline all_reduce | 18.49 |
| compressed send/recv | 18.11 |

Persistent device-initiated all-reduce remains blocked on this
machine (no P2P); this is the host-staging alternative.


---

## Transform layer (Phase 1/2 gates and throughput)

Device: NVIDIA GeForce RTX 4090, torch 2.6.0+cu124.
Regenerate: `.venv/bin/python examples/benchmark/transform_bench.py`.
All configurations verified lossless before measurement.

### Gate 1: shuffle / delta matrix (4 MiB inputs, archive bytes)

Order-0 byte entropy is permutation-invariant: shuffle with a single
ANS table cannot gain; per-plane tables (`split_planes`) are the lever.

| case | byte ANS | float codec | shuffle 1-table | shuffle planes | bitshuffle | delta |
|---|---|---|---|---|---|---|
| torch.float16_gaussian | 3984706 | 3609666 | 3984428 | 3677733 | 4140015 | 4083707 |
| torch.bfloat16_gaussian | 3372630 | 2825110 | 3372896 | 2896569 | 3736323 | 3529167 |
| torch.float32_gaussian | 3976323 | 3510003 | 3976845 | 3615176 | 4099952 | 4040172 |
| fp8_e4m3_dense | 3527163 | - | - | - | - | - |
| fp8_e4m3_sparse90 | 765915 | - | - | - | - | - |
| int32_index | 2037329 | - | 2038155 | 1433590 | 667998 | 549850 |
| int32_quantized | 1485249 | - | 1481563 | 1153862 | 4290334 | 1634490 |
| int32_ramp | 3118289 | - | 3118427 | 2500822 | 644446 | 270938 |

### Gate 2: XOR-delta on real training checkpoint pairs

| lr | pair | base best | xor+ANS | xor+zeroskip | reduction | zero bytes |
|---|---|---|---|---|---|---|
| 0.001 | 100->200 | 1756723 | 1887591 | 1889097 | -7.5% | 20.8% |
| 0.001 | 200->300 | 1756451 | 1841863 | 1843433 | -4.9% | 23.4% |
| 1e-05 | 100->200 | 1741699 | 1821847 | 1823289 | -4.6% | 23.7% |
| 1e-05 | 200->300 | 1742371 | 1829623 | 1831289 | -5.0% | 23.5% |

**Verdict**: XOR < 10% on realistic pairs: stays experimental opt-in, no dedicated kernel (roadmap gate)

### Gate 3: delta + bitpacking (integer data)

| case | byte ANS | delta | bitpack | delta+bitpack | best gain |
|---|---|---|---|---|---|
| int32_ramp | 3118289 | 270938 | 2431242 | | 5102 | +99.8% |
| int32_index | 2037329 | 549850 | 1288426 | | 549998 | +73.0% |
| int32_smooth | 1300641 | 165914 | 1301754 | | 166046 | +87.2% |
| int16_small | 2888387 | 2975516 | 2888604 | | 2975664 | -0.0% |

### Gate 4: LZ4 (standard blocks) vs byte ANS and CPU liblz4 (4 MiB inputs, archive bytes)

LZ4 fills the repetition gap ANS cannot: near-incompressible for byte ANS, tiny for LZ4. Every archive verified lossless (GPU round-trip; CPU interop in examples/lz4_test.py).

| case | raw | byte ANS | GPU LZ4 | CPU LZ4 | shuffle+LZ4 |
|---|---|---|---|---|---|
| text_repeats | 4194304 | 2433619 | 20170 | 16504 | - |
| csv_like | 4194304 | 2302547 | 19476 | 16492 | - |
| random | 4194304 | 4330403 | 4211090 | 4210754 | - |
| fp32_weights_bytes | 4194304 | 3976627 | 4211008 | 4210754 | 3917311 |

### LZ4 throughput (64 MiB, amortized; CPU = single-thread liblz4)

Encode is a serial per-chunk scan (honest: below nvCOMP's warp-cooperative encoder); decode is warp-cooperative.

| data | GPU enc GB/s | GPU dec GB/s | CPU enc GB/s | CPU dec GB/s |
|---|---|---|---|---|
| random | 0.4 | 89.3 | 0.96 | 0.97 |
| repetitive | 2.7 | 177.5 | 10.14 | 0.92 |

### Transform throughput (64 MiB, amortized)

| op | GB/s |
|---|---|
| byte_shuffle(4) | 449.4 |
| bit_shuffle(4,4096) | 37.0 |
| delta(4) | 450.7 |
| xor | 308.2 |
| rle_encode | 4.2 |
| bitpack_encode(1) | 41.4 |


---

## Checkpoint save/load (small model, 0.79M params)

Device: NVIDIA GeForce RTX 4090; model 0.79M params.
Regenerate: `.venv/bin/python examples/benchmark/checkpoint_bench.py`.

| step | method | bytes | save ms | load ms |
|---|---|---|---|---|
| 100 | torch.save | 3155520 | 13.26 | 3.91 |
| 100 | dietgpu balanced | 2624489 | 7.94 | 4.67 |
| 100 | dietgpu ratio | 2623193 | 155.40 | 3.38 |
| 200 | torch.save | 3155520 | 7.86 | 1.99 |
| 200 | dietgpu balanced | 2627177 | 6.39 | 2.06 |
| 200 | dietgpu ratio | 2625913 | 151.35 | 2.19 |
| 200 | dietgpu incremental(XOR) | 2797913 | 7.48 | 3.62 |
| 300 | torch.save | 3155520 | 8.20 | 2.01 |
| 300 | dietgpu balanced | 2628585 | 5.93 | 2.06 |
| 300 | dietgpu ratio | 2627353 | 152.43 | 2.14 |
| 300 | dietgpu incremental(XOR) | 2710249 | 6.36 | 3.45 |

Incremental (XOR) is opt-in: the Phase 1 gate measured negative
reduction on realistic early-training fp32 pairs; it only pays when
consecutive snapshots differ in few bytes (e.g. frozen layers or
late-training convergence).


---

## Checkpoint save/load (large model, 514.39M params)

Device: NVIDIA GeForce RTX 4090; model 514.39M params.
Regenerate: `.venv/bin/python examples/benchmark/checkpoint_bench.py --hidden 9216 --layers 8 --report examples/benchmark/fragments/checkpoint_large.md`.

| step | method | bytes | save ms | load ms |
|---|---|---|---|---|
| 100 | torch.save | 2057569830 | 8771.53 | 1283.40 |
| 100 | dietgpu balanced | 1711788967 | 9185.82 | 2949.13 |
| 100 | dietgpu ratio | 1711788500 | 13267.09 | 2806.67 |
| 200 | torch.save | 2057569830 | 7676.53 | 1223.67 |
| 200 | dietgpu balanced | 1712214183 | 9503.17 | 2821.49 |
| 200 | dietgpu ratio | 1712213716 | 12583.39 | 2863.41 |
| 200 | dietgpu incremental(XOR) | 1039136855 | 6384.23 | 2972.42 |
| 300 | torch.save | 2057569830 | 8266.62 | 1199.68 |
| 300 | dietgpu balanced | 1712664583 | 9458.15 | 2800.99 |
| 300 | dietgpu ratio | 1712664116 | 13864.27 | 2771.92 |
| 300 | dietgpu incremental(XOR) | 222675847 | 2267.63 | 1502.96 |

Incremental (XOR) is opt-in: the Phase 1 gate measured negative
reduction on realistic early-training fp32 pairs; it only pays when
consecutive snapshots differ in few bytes (e.g. frozen layers or
late-training convergence).


---
