# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Checkpoint end-to-end benchmark (python-only).

    .venv/bin/python examples/benchmark/checkpoint_bench.py

Trains a small MLP on synthetic regression and snapshots the weights at
consecutive steps (real training dynamics, not noise). Measures storage size
and save/restore wall time for: raw torch.save, dietgpu full checkpoints
(balanced / ratio policies), and dietgpu incremental (XOR) checkpoints.

Scale note: the default model is ~1M parameters so the bench runs anywhere;
pass --hidden / --layers to scale up, or point --state-dict at a saved
state_dict of a 0.5-1B model to measure at production scale. The XOR
incremental verdict from the Phase 1 gate (negative on realistic fp32 pairs)
is re-checked here at checkpoint granularity.
"""

import argparse
import os
import tempfile
import time

import torch

import dietgpu

DEV = torch.device("cuda:0")


def train_snapshots(hidden, layers, steps=(100, 200, 300), lr=1e-3):
    torch.manual_seed(7)
    mods = [torch.nn.Linear(256, hidden), torch.nn.ReLU()]
    for _ in range(layers - 2):
        mods += [torch.nn.Linear(hidden, hidden), torch.nn.ReLU()]
    mods += [torch.nn.Linear(hidden, 256)]
    model = torch.nn.Sequential(*mods).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x = torch.randn(4096, 256, device=DEV)
    w_true = torch.randn(256, 256, device=DEV) / 16
    y = x @ w_true + 0.01 * torch.randn(4096, 256, device=DEV)
    snaps = {}
    step = 0
    while step < max(steps):
        opt.zero_grad()
        ((model(x) - y) ** 2).mean().backward()
        opt.step()
        step += 1
        if step in steps:
            snaps[step] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return snaps


def timeit(fn, n=3):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument(
        "--state-dict",
        type=str,
        default=None,
        help="path to a torch.save'd state_dict for production-scale runs",
    )
    ap.add_argument(
        "--report",
        type=str,
        default=None,
        help="report output path (default: fragments/checkpoint.md next to "
        "this script; use fragments/checkpoint_large.md for large-scale "
        "runs), then run examples/benchmark/collect_reports.py to refresh "
        "BENCHMARKS.md",
    )
    args = ap.parse_args()

    if args.state_dict:
        sd = torch.load(args.state_dict, map_location=DEV)
        snaps = {0: sd, 1: {k: v + 0.001 * torch.randn_like(v) for k, v in sd.items()}}
    else:
        snaps = train_snapshots(args.hidden, args.layers)
    keys = sorted(snaps)
    n_params = sum(v.numel() for v in snaps[keys[0]].values())
    raw_bytes = sum(v.numel() * v.element_size() for v in snaps[keys[0]].values())
    print(f"model: {n_params / 1e6:.2f}M params, {raw_bytes / 1e6:.1f} MB fp32")

    # Persistent scratch sized for the largest tensor: the default 64 MiB
    # temp falls back to per-call cudaMalloc/cudaFree on production-scale
    # tensors, which would charge allocation overhead to the codec.
    max_bytes = max(v.numel() * v.element_size() for v in snaps[keys[0]].values())
    temp = torch.empty(2 * max_bytes + 1024 * 1024, dtype=torch.uint8, device=DEV)

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, k in enumerate(keys):
            sd = snaps[k]
            # raw torch.save
            p_raw = os.path.join(tmp, f"raw_{k}.pt")
            t_save = timeit(lambda sd=sd, p_raw=p_raw: torch.save(sd, p_raw))
            t_load = timeit(lambda p_raw=p_raw: torch.load(p_raw, map_location=DEV))
            rows.append(
                {
                    "step": k,
                    "method": "torch.save",
                    "bytes": os.path.getsize(p_raw),
                    "save_ms": t_save * 1e3,
                    "load_ms": t_load * 1e3,
                }
            )
            # dietgpu full
            for pol in ("balanced", "ratio"):
                p = os.path.join(tmp, f"full_{pol}_{k}.dgc")
                t_save = timeit(
                    lambda sd=sd, p=p, pol=pol: dietgpu.checkpoint.save_state_dict(
                        sd, p, policy=pol, temp_mem=temp
                    )
                )
                t_load = timeit(
                    lambda p=p: dietgpu.checkpoint.load_state_dict(p, temp_mem=temp)
                )
                rows.append(
                    {
                        "step": k,
                        "method": f"dietgpu {pol}",
                        "bytes": os.path.getsize(p),
                        "save_ms": t_save * 1e3,
                        "load_ms": t_load * 1e3,
                    }
                )
            # incremental vs previous snapshot
            if i > 0:
                prev = snaps[keys[i - 1]]
                p = os.path.join(tmp, f"inc_{k}.dgc")
                t_save = timeit(
                    lambda sd=sd, prev=prev, p=p: dietgpu.checkpoint.save_incremental(
                        sd, prev, p, temp_mem=temp
                    )
                )
                t_load = timeit(
                    lambda p=p, prev=prev: dietgpu.checkpoint.load_state_dict(
                        p, references=prev, temp_mem=temp
                    )
                )
                rows.append(
                    {
                        "step": k,
                        "method": "dietgpu incremental(XOR)",
                        "bytes": os.path.getsize(p),
                        "save_ms": t_save * 1e3,
                        "load_ms": t_load * 1e3,
                    }
                )

    print(f"{'step':>5} {'method':26} {'bytes':>12} {'save ms':>9} {'load ms':>9}")
    for r in rows:
        print(
            f"{r['step']:>5} {r['method']:26} {r['bytes']:>12} "
            f"{r['save_ms']:>9.2f} {r['load_ms']:>9.2f}"
        )

    regen = ".venv/bin/python examples/benchmark/checkpoint_bench.py"
    if args.state_dict:
        regen += f" --state-dict {args.state_dict}"
    elif args.hidden != 512 or args.layers != 4:
        regen += f" --hidden {args.hidden} --layers {args.layers}"
    if args.report:
        regen += f" --report {args.report}"
    lines = [
        "# Checkpoint end-to-end report",
        "",
        f"Device: {torch.cuda.get_device_name(0)}; model {n_params / 1e6:.2f}M params.",
        f"Regenerate: `{regen}`.",
        "",
        "| step | method | bytes | save ms | load ms |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['step']} | {r['method']} | {r['bytes']} | "
            f"{r['save_ms']:.2f} | {r['load_ms']:.2f} |"
        )
    lines += [
        "",
        "Incremental (XOR) is opt-in: the Phase 1 gate measured negative",
        "reduction on realistic early-training fp32 pairs; it only pays when",
        "consecutive snapshots differ in few bytes (e.g. frozen layers or",
        "late-training convergence).",
        "",
    ]
    out = args.report or os.path.join(
        os.path.dirname(__file__), "fragments", "checkpoint.md"
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print(f"report: {out}")


if __name__ == "__main__":
    main()
