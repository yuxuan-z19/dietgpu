"""Aggregate per-bench fragments into a single examples/benchmark/BENCHMARKS.md.

Each benchmark script writes its own fragment into
`examples/benchmark/fragments/<name>.md`. Those fragments are intermediate
artifacts (gitignored); `BENCHMARKS.md` is the merged, committed view.

Workflow:
    1. Run any subset of benches, e.g.:
         .venv/bin/python examples/benchmark/transform_bench.py
         .venv/bin/python examples/benchmark/checkpoint_bench.py
    2. Refresh the merged doc:
         .venv/bin/python examples/benchmark/collect_reports.py

Add a new bench: drop a fragment file under `examples/benchmark/fragments/`
and append `(filename, label)` to `SECTIONS` below. Missing fragments render
as a placeholder so a partial run never blanks the merged doc.
"""

from __future__ import annotations

import datetime
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_FRAG_DIR = _HERE / "fragments"
_OUT = _HERE / "BENCHMARKS.md"

# (fragment filename, section title in BENCHMARKS.md) -- order matters.
SECTIONS: list[tuple[str, str]] = [
    ("offload.md", "PCIe offload end-to-end"),
    ("distributed.md", "Distributed gradient exchange (gloo, host staging)"),
    ("transform.md", "Transform layer (Phase 1/2 gates and throughput)"),
    ("checkpoint.md", "Checkpoint save/load (small model, 0.79M params)"),
    (
        "checkpoint_large.md",
        "Checkpoint save/load (large model, 514.39M params)",
    ),
]

_HEADER = """\
# DietGPU Benchmark Reports

Merged view of every measurement produced by the scripts under
`examples/benchmark/`. Each script writes its own fragment into
`examples/benchmark/fragments/` (gitignored); re-run
`.venv/bin/python examples/benchmark/collect_reports.py` after any bench to
refresh this file.

Last regenerated: {date}
"""


def _render_section(label: str, text: str) -> str:
    """Drop the fragment's own top-level `# title`, then bump every remaining
    heading by one `#` so the merged doc keeps a single H1 and per-bench `##`
    sections."""
    lines = text.splitlines()
    # Skip leading blank lines, then consume a single `# ` heading if present.
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i < len(lines) and lines[i].startswith("# ") and not lines[i].startswith("##"):
        i += 1
    out = [f"## {label}", ""]
    for line in lines[i:]:
        # Trim any additional leading blank lines that followed the H1.
        if not out[-1] and not line.strip():
            continue
        out.append("#" + line if line.startswith("#") else line)
    return "\n".join(out).rstrip() + "\n"


def _missing(label: str, fname: str) -> str:
    return (
        f"## {label}\n\n"
        f"_Fragment not found: `examples/benchmark/fragments/{fname}`. "
        f"Run the corresponding bench script to produce it._\n"
    )


def main() -> None:
    parts = [_HEADER.format(date=datetime.date.today().isoformat())]
    for fname, label in SECTIONS:
        path = _FRAG_DIR / fname
        if path.exists():
            parts.append(_render_section(label, path.read_text()))
        else:
            parts.append(_missing(label, fname))
        parts.append("\n---\n")
    body = "\n".join(parts).rstrip() + "\n"
    _OUT.write_text(body)
    print(f"wrote {_OUT} ({len(body.splitlines())} lines)")


if __name__ == "__main__":
    main()
