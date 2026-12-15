# Model-directory rANS archive: pack on config A, decode on config B

Archives a whole model directory through DietGPU's **byte rANS path**
(`dietgpu.compress_to_bytes`, `compress_as_float=False`) into self-describing
DGPC containers plus a sha256 index, so an archive written on one machine
(**config A**) can be decoded and checked on another (**config B**). The one
question it answers: **does config B's build restore config A's bitstream
byte-for-byte?**

```
config A  --compress_model.py-->  <assets>/{archives,raw,manifest.json}
                                        |  rsync / scp (whole folder)
                                        v
config B  --verify_model.py----->  decode + sha256  ->  PASS / FAIL
```

## Layout

| File                | Role                                                                                                                                                                                |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model_contract.py` | the on-disk contract: manifest schema (dataclasses), size/hash helpers, environment probe, platform cache lookup. The packer and the verifier share it, so they cannot drift apart. |
| `compress_model.py` | packing CLI: resolve source → slice → encode → write containers → write manifest → self-verify                                                                                      |
| `verify_model.py`   | verifying CLI: read containers from disk → decode → compare hashes → optionally compare against the platform cache                                                                  |

All three are plain scripts: their names do not match pytest's `test_*.py` /
`*_test.py` glob, so `pytest examples/` skips them; run them with
`.venv/bin/python`.

## 0. Prerequisites (on each config)

Both sides must be able to `import dietgpu` (built from the same commit -- see
the attribution table below for why that matters):

```bash
cd /path/to/dietgpu
.venv/bin/python -c "import torch, dietgpu; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), dietgpu.__version__)"
```

Build instructions, including `TORCH_CUDA_ARCH_LIST` /
`DIETGPU_CUDA_ARCHITECTURES` and the mandatory `--no-build-isolation`, are in the
repository root [README.md](../../README.md); they are not repeated here.

> ⚠️ Do not use `uv run` / `uv sync` to execute these scripts on a machine whose
> driver predates the CUDA version pinned in `uv.lock`: uv silently re-resolves
> `torch`, which breaks both `torch.cuda.is_available()` and the compiled
> extension. Use `.venv/bin/python` (it never mutates the environment).

## 0.1 Where the model directory comes from

`--src` is the explicit answer and the only way to pack something no client knows
about. If the model was pulled with `modelscope` or `huggingface` already, name it
and the snapshot directory is resolved instead -- **nothing is downloaded**, the
lookup only reads what is on disk:

```bash
.venv/bin/python examples/model_comp/compress_model.py \
    --model Qwen/Qwen3-0.6B --platform modelscope --out assets/qwen3-0.6b-rans
```

Precedence for the packing source: explicit `--src` > the cache directory of
`--model` > the built-in `DEFAULT_SRC`. The cache root comes from each platform's
own environment variables **before** any `$HOME` guess, because a data-volume cache
(`export HF_HOME="$WORK_TOOLS/hf"`) is the normal setup on a shared machine:

| Platform      | Root, probed in order                                                                             | Snapshot layout                                     |
| ------------- | ------------------------------------------------------------------------------------------------- | --------------------------------------------------- |
| `modelscope`  | `$MODELSCOPE_CACHE`, else `${XDG_CACHE_HOME:-~/.cache}/modelscope` (plus its legacy `hub/` level) | `<root>/models/<org>--<name>/snapshots/<revision>`  |
| `huggingface` | `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `${XDG_CACHE_HOME:-~/.cache}/huggingface/hub`          | `<root>/models--<org>--<name>/snapshots/<revision>` |

Values go through `expandvars`/`expanduser`, exactly as the clients do, so a literal
`$WORK_TOOLS` or `~` inside an env file still resolves. `--platform auto` (default)
tries modelscope first, then huggingface; the order only decides which copy wins when
both exist. `--revision` takes a branch name, a full sha or a unique prefix
(huggingface names directories by commit sha, so `--revision main` finds `main`'s
commit). With no `--revision` the tool prefers `master`/`main` -- what the client
itself would pick -- then a lone snapshot, then the newest of several, and prints
which one it chose.

A candidate only counts as a model if it holds `config.json` **and** at least one
`*.safetensors` / `*.bin` / `*.pt` / `*.pth` / `*.gguf`. That guards against an
interrupted download, which leaves the snapshot directory in place with no weights:
packing it would produce a plausible-looking archive of a few JSON files. On a miss
the tool names the roots it checked and the command to run:

```
no usable snapshot of Qwen/Qwen3-0.6B for platform modelscope
checked these snapshot roots (MODELSCOPE_CACHE honoured):
  /data/works/ms/models/Qwen--Qwen3-0.6B/snapshots
  /data/works/ms/models/Qwen/Qwen3-0___6B/snapshots
fetch it first, e.g.
  modelscope download --model Qwen/Qwen3-0.6B
```

Whenever `--model` resolves, the id lands in `manifest.json` under `source`
(`model` / `platform` / `revision`) -- even if `--src` overrode the directory -- which
is what lets the second machine run the end-to-end compare of section 3.4 without
being told the id again.

## 1. Pack on config A

```bash
.venv/bin/python examples/model_comp/compress_model.py \
    --src /path/to/model/snapshot \
    --out assets/qwen3-0.6b-rans \
    --report-json assets/qwen3-0.6b-rans/self_verify_configA.json
```

Measured output for the Qwen3-0.6B snapshot (11 files, 1 519 209 873 B):

```bash
  model.safetensors: 1.4 GiB -> 1.1 GiB (0.8131) [rans] 5462 ms, 3 part(s)
  tokenizer.json: 10.9 MiB -> 5.6 MiB (0.5179) [rans] 33 ms, 1 part(s)
  config.json: 726 B -> 726 B (1.0000) [raw] 0 ms, 0 part(s)
  ...
11 files: 1.4 GiB -> 1.1 GiB (ratio 0.8106) in 5.5 s = 0.27 GB/s (including host<->device copies)
peak GPU memory reserved: 2.3 GiB

self-verify: decoding every archive back on this machine
  ok   model.safetensors: 1.4 GiB, 3969 ms, 361.2 MiB/s
  ...
self-verify PASS: 11/11 files, 4.0 s, 0.38 GB/s
```

Per-file archive ratios actually observed (device name redacted here, printed by
the tool itself):

| File                    | Raw           | Archive       | Ratio      | Store |
| ----------------------- | ------------- | ------------- | ---------- | ----- |
| `model.safetensors`     | 1 503 300 328 | 1 222 304 600 | **0.8131** | rans  |
| `tokenizer.json`        | 11 422 654    | 5 916 147     | 0.5179     | rans  |
| `vocab.json`            | 2 776 833     | 2 024 675     | 0.7291     | rans  |
| `merges.txt`            | 1 671 853     | 1 206 387     | 0.7216     | rans  |
| `README.md`             | 13 965        | 9 843         | 0.7048     | rans  |
| `tokenizer_config.json` | 9 732         | 6 467         | 0.6645     | rans  |
| `LICENSE`               | 11 343        | 7 251         | 0.6392     | rans  |
| 4 files below 4 KiB     | 3 165         | 3 165         | 1.0000     | raw   |

The self check is not optional decoration: it decodes every container the run
just wrote. If it does not PASS, the archive is wrong *before* it leaves config
A, and a later failure on config B cannot be attributed to anything.

Output structure (`assets/` is gitignored -- it is a pure artifact directory):

```
assets/qwen3-0.6b-rans/
├── manifest.json                     # per-file sha256 + per-container sha256 + codec + packing environment
├── archives/                         # 9 DGPC v2 containers covering the 7 rANS-stored files
│   ├── model.safetensors.0001.dgpc   # <= 32 members of 16 MiB each (this file spans 3 containers)
│   └── ...
└── raw/                              # files below --raw-under, copied verbatim
```

`manifest.json` carries everything config B needs to decode: the codec settings
(`checksum` genuinely must match, `block_size` is informational because it is
also recorded inside every archive) and the packing machine's `environment`
(dietgpu version, git commit, torch, CUDA).

## 2. Transfer to config B

Copy the folder as a whole, and take the scripts with it (or check out the same
commit on the other side):

```bash
rsync -a --info=progress2 assets/qwen3-0.6b-rans/ user@configB:/data/assets/qwen3-0.6b-rans/
```

Immediately after the copy, check **only the container hashes** -- no GPU, pure
I/O. This is what separates "the copy is broken" from "the decode is wrong":

```bash
.venv/bin/python examples/model_comp/verify_model.py --assets /data/assets/qwen3-0.6b-rans --archives-only
```

## 3. Verify on config B

```bash
# 3.1 decode every file and compare sha256 -- this is the verdict
.venv/bin/python examples/model_comp/verify_model.py \
    --assets /data/assets/qwen3-0.6b-rans \
    --report-json /data/assets/verify_configB.json

# 3.2 additionally produce a usable model directory (permissions + mtime too)
.venv/bin/python examples/model_comp/verify_model.py \
    --assets /data/assets/qwen3-0.6b-rans --restore-out /data/restored

# 3.3 if the original directory is reachable here, a final byte-level confirmation
cmp /data/restored/model.safetensors /path/to/model/snapshot/model.safetensors

# 3.4 the same thing, automated: hash every restored file against the platform cache
.venv/bin/python examples/model_comp/verify_model.py \
    --assets /data/assets/qwen3-0.6b-rans --restore-out /data/restored \
    --model Qwen/Qwen3-0.6B --platform modelscope
```

3.4 needs `--restore-out` (there must be restored files on disk to hash) and runs
after the staged check. `--model` can be dropped when `compress_model.py` recorded
one: the manifest's `source.model` is used. If this machine has no such cache the
step prints the roots it checked, skips itself and leaves the verdict untouched --
the manifest hashes alone are still a complete answer to the cross-config question.

How to read the result:

* `PASS: 11/11 file(s) byte-identical to the source on the packing machine`,
  exit code 0 → cross-config decode works.
* any `FAIL` → exit code 1. `--report-json` contains the per-file
  `path/ok/bytes/sha256` plus both environments, so the two reports can be
  diffed later.
* `--restore-out` streams each file as it decodes: a mid-run failure leaves a
  partial file behind. Delete the directory before retrying.

Observed for the 3.4 run above (config A, whole snapshot packed):

```
cache   : Qwen/Qwen3-0.6B @ master on modelscope -> /data/…/models/Qwen--Qwen3-0.6B/snapshots/master
cache cmp: 11/11 restored file(s) byte-identical to the cache, 1.4 GiB in 5.3 s -> MATCH
```

The compare is deliberately kept out of the exit code and out of
`report["ok"]`: once every file matched the manifest, a cache difference can only
mean this machine's cache is not the snapshot that was packed. It reports as
`MISMATCH`, lists the files, and `--report-json` keeps it under `cache_compare`
(`files_ok`, `bytes_compared`, `failures`, `not_packed`). `not_packed` names cache
files the archive never carried -- expected with `--include`, worth seeing otherwise.

## 4. Attributing a failure

| Symptom                                                   | Layer            | Action                                                                                                              |
| --------------------------------------------------------- | ---------------- | ------------------------------------------------------------------------------------------------------------------- |
| `--archives-only` already fails                           | transfer         | nothing to do with the codec; re-copy, e.g. `rsync -c`                                                              |
| `archive ... is corrupt or truncated`                     | transfer         | same; the container hash disagrees with the manifest                                                                |
| `unsupported manifest format ...`                         | tool version     | the two checkouts disagree; use the same commit                                                                     |
| `container was compressed without checksums` (or inverse) | parameter        | `checksum` must match; both CLIs read it from `manifest.json`, do not hand-edit                                     |
| `ANSDecode: checksum mismatch seen on decoded data`       | decode           | also raised when the output buffer is too small -- check sizes before suspecting the kernels                        |
| `illegal memory access` / crash                           | kernel / arch    | usually a `TORCH_CUDA_ARCH_LIST` mismatch with the device, or an extension built against a different torch          |
| ratios differ between the two runs                        | not possible     | archive sizes are fixed by the manifest; you are comparing a different pack                                         |
| `cache cmp ... MISMATCH`                                  | cache, not codec | the decode matched the manifest, so this machine's snapshot is another revision or a damaged copy; pin `--revision` |
| `no usable snapshot of ...`                               | cache absent     | only the end-to-end compare is skipped; the verdict still rests on the manifest hashes                              |

Two things that look like bugs and are not:

1. **Archives are not byte-reproducible.** The fused encoder appends each block
   in warp-completion order, so packing the same input twice gives different
   container bytes (same length, same decoded content). The manifest therefore
   indexes the hash of the **decoded** bytes. Never `cmp` the `.dgpc` files
   between machines.
2. **Wall-clock throughput depends on the cache.** The same verification read
   0.38 GB/s right after packing (containers still in the page cache) and
   0.15 GB/s from a cold cache. Kernel-only numbers are in section 5.

## 4.1 Prove that the check can actually fail

A verification that never goes red verifies nothing. Copy the archive, flip one
byte in the middle of a container, and sync the container hash in the manifest so
the first layer is fooled:

```bash
.venv/bin/python - <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path
sys.path.insert(0, "examples/model_comp")
import model_contract as mc
import verify_model as vm

root = Path("assets/_tamper"); shutil.rmtree(root, ignore_errors=True)
shutil.copytree("assets/qwen3-0.6b-rans", root)   # needs ~1.2 GiB of free disk
raw = json.loads((root / "manifest.json").read_text())
part = next(f for f in raw["files"] if f["path"] == "vocab.json")["archives"][0]
arch = root / part["name"]
data = bytearray(arch.read_bytes()); data[len(data) // 2] ^= 0xFF
arch.write_bytes(bytes(data))
part["sha256"] = hashlib.sha256(bytes(data)).hexdigest()   # bypass layer 1
(root / "manifest.json").write_text(json.dumps(raw))
report = vm.verify_manifest(mc.read_manifest(root), root, device="cuda:0")
print(report["ok"], report["failures"])
shutil.rmtree(root)
PY
```

Observed on config A:

```
False ['vocab.json: RuntimeError: ANSDecode: checksum mismatch seen on decoded data; archive cannot be unpacked']
```

Leaving the manifest hash alone instead reports
`archive archives/vocab.json.0001.dgpc is corrupt or truncated (transfer damage,
not a codec failure)`. Both layers fire. If config B returns `True` for the same
snippet, its checksum path is not effective and a "decode matches" result from
that machine is not trustworthy.

## 5. Tuning (measured on config A, kernel-only medians from `measure_block_size`)

| `--block-size` | Weights, 16 x 16 MiB members | Encode GB/s | Decode GB/s | Single 11 MiB member | Decode GB/s |
| -------------- | ---------------------------- | ----------- | ----------- | -------------------- | ----------- |
| 4096 (default) | 0.8113                       | 187.7       | 192.7       | 0.5179               | 164.4       |
| 8192           | 0.7977                       | 185.8       | 178.6       | 0.5044               | 132.2       |
| 32768          | **0.7876**                   | 160.5       | 161.3       | 0.4942               | 56.7        |

* `--block-size` **is honoured** by the packer: `compress_to_bytes` has no block
  size argument, so the tool calls `compress_data_simple(block_size=...)` and
  frames the result with `container.write_v2`, which produces byte-identical DGPC
  v2 containers at the default. Verified end to end: `tokenizer.json` packs at
  0.5179 (4096) vs 0.4942 (32768) and both decode exactly.
* Bigger blocks compress better (each 4096 B block pays a 136 B header) but
  produce fewer blocks, so a small single member loses decode parallelism --
  32768 costs 3x decode throughput on an 11 MiB member. Keep 4096 for a
  correctness run; use `dietgpu.measure_block_size()` to decide otherwise.
* `--chunk-size` only moves the ratio when members *differ* (weights vs text);
  on a homogeneous 256 MiB weight prefix, 1 MiB and 256 MiB members both land at
  ~0.811. Keep it for the per-member cap: `dietgpu.max_uncompressed_size()` is
  1 673 531 392 B (1.56 GiB) at 4096, 1 712 291 840 B (1.59 GiB) at 32768.
* `--members-per-archive` (default 32) sets container granularity and thus peak
  memory: this run held 2.3 GiB. Lower it on a memory-constrained device.
* `--temp-mem` defaults to `chunk x members x 1.6 + 1 MiB`. Undershooting makes
  `StackDeviceMemory` cudaMalloc/cudaFree per call, which dominates small
  batches.
* `--no-checksum` saves a handful of bytes and turns corruption silent. Keep it
  on for a correctness test.

## 6. Regenerating

The tool refuses to overwrite a non-empty target; `--force` clears only
`<out>/archives` and `<out>/raw`, then rewrites the manifest:

```bash
.venv/bin/python examples/model_comp/compress_model.py --out assets/qwen3-0.6b-rans --force
```

To compare settings side by side, pack into two different `--out` directories;
each manifest is self-contained and independently verifiable.
