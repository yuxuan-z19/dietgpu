# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Decode + hash-verify a model directory packed by ``compress_model.py``.

The verifying half of the cross-machine check. It re-reads the containers from
disk, decodes them with **this** machine's dietgpu build and compares the
resulting bytes against the hashes in ``manifest.json``. A PASS therefore means
exactly one useful thing: the bitstream written on machine A is byte-exactly
restored on machine B.

The check is staged so a failure says where it came from:

1. **container hash** -- every part is hashed before it is decoded. A mismatch
   here is transfer damage, not a codec problem (``--archives-only`` stops at
   this layer and never touches the GPU).
2. **ANS checksum** -- ``decompress_from_bytes(checksum=True)`` raises on a
   damaged or mis-parameterised archive.
3. **decoded hash + length** -- the payload reassembled from all parts must
   match the source file's recorded sha256 and byte count.

Python-only script (no ``test_`` name, so ``pytest examples/`` skips it)::

    .venv/bin/python examples/model_comp/verify_model.py --assets ASSETS_DIR
    .venv/bin/python examples/model_comp/verify_model.py \
        --assets ASSETS_DIR --restore-out DIR

With ``--restore-out`` and a local platform cache for the packed model (named via
``--model``, or taken from the provenance ``compress_model.py`` recorded), one
more, independent step runs: every restored file is hashed against the cache copy
of the same name, which is the end-to-end statement -- cache -> compress ->
transfer -> decode -> cache. It carries its own verdict and does not change the
PASS/FAIL of the staged check, because a mismatch there can only mean this
machine's cache is not the snapshot that was packed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from model_contract import (
    STORE_RAW,
    FileEntry,
    Manifest,
    ModelCache,
    Part,
    add_platform_args,
    apply_metadata,
    cache_miss_hint,
    env_drift,
    find_model_cache,
    format_bytes,
    local_env,
    parse_size,
    read_manifest,
    sha256_file,
)

__all__ = [
    "VerifyOptions",
    "compare_with_cache",
    "main",
    "report_line",
    "verify_manifest",
]

DEFAULT_ASSETS = "assets/qwen3-0.6b-rans"


# ============================================================================
# Options and results
# ============================================================================


@dataclass
class VerifyOptions:
    """What to check, where to decode it and whether to keep the output."""

    device: str = "cuda"
    temp_mem: int = 0  # 0 -> manifest.codec.temp_mem()
    restore_out: Path | None = None
    archives_only: bool = False
    only: str | None = None  # substring filter on source-relative paths

    @staticmethod
    def from_args(args: argparse.Namespace) -> VerifyOptions:
        return VerifyOptions(
            device=args.device,
            temp_mem=parse_size(args.temp_mem) if args.temp_mem else 0,
            restore_out=Path(args.restore_out) if args.restore_out else None,
            archives_only=args.archives_only,
            only=args.only,
        )


@dataclass
class FileResult:
    """Outcome for one source file."""

    path: str
    store: str
    ok: bool = False
    bytes: int = 0
    ms: float = 0.0
    sha256: str | None = None
    error: str | None = None

    def as_dict(self) -> dict:
        return {
            "path": self.path,
            "store": self.store,
            "ok": self.ok,
            "bytes": self.bytes,
            "ms": self.ms,
            "sha256": self.sha256,
            "error": self.error,
        }


# ============================================================================
# Decoding
# ============================================================================


def _codec():
    """The dietgpu module, imported only when decoding is actually requested."""
    import dietgpu

    return dietgpu


def _check_part(assets: Path, part: Part) -> bytes:
    """Read one container from disk and confirm it is the one that was written."""
    blob = (assets / part.name).read_bytes()
    if len(blob) != part.bytes or hashlib.sha256(blob).hexdigest() != part.sha256:
        raise RuntimeError(
            f"archive {part.name} is corrupt or truncated "
            "(transfer damage, not a codec failure)"
        )
    return blob


def _decode_part(blob: bytes, opts: VerifyOptions, checksum: bool, temp_mem: int):
    """Yield the decoded bytes of one container, one member at a time."""
    for tensor in _codec().decompress_from_bytes(
        blob, checksum=checksum, temp_mem=temp_mem, device=opts.device
    ):
        # The byte path always rebuilds flat uint8; hashing bytes rather than
        # tensors also sidesteps torch.equal's NaN semantics.
        yield tensor.reshape(-1).view(torch.uint8).cpu().numpy().tobytes()


class _RestoreSink:
    """Append decoded bytes to ``<restore_out>/<path>``; a no-op if not set."""

    def __init__(self, directory: Path | None, name: str) -> None:
        self._path = directory / name if directory is not None else None
        self._fh = None
        if directory is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self._path.open("wb")

    def feed(self, buf: bytes) -> None:
        if self._fh is not None:
            self._fh.write(buf)

    def close(self, entry: FileEntry) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            apply_metadata(self._path, entry)


# ============================================================================
# Verification
# ============================================================================


def verify_file(
    entry: FileEntry,
    manifest: Manifest,
    assets: Path,
    opts: VerifyOptions,
) -> FileResult:
    """Check one source file: containers first, then the decoded payload."""
    result = FileResult(path=entry.path, store=entry.store)
    started = time.perf_counter()
    restore = None if opts.archives_only else opts.restore_out
    try:
        if entry.store == STORE_RAW:
            _verify_raw(entry, assets, result, restore)
        elif opts.archives_only:
            for part in entry.parts:
                _check_part(assets, part)
        else:
            _verify_coded(entry, manifest, assets, opts, result, restore)
    except (OSError, ValueError, RuntimeError) as exc:
        # The failure families this stage can actually produce: container and
        # restore-dir I/O (OSError), DGPC framing (ValueError), the codec and its
        # CUDA allocations (RuntimeError, which torch.OutOfMemoryError joins).
        # Anything else is a bug in the verifier and must not be reported as a
        # damaged archive.
        result.error = f"{type(exc).__name__}: {exc}"
        return result

    result.ms = (time.perf_counter() - started) * 1e3
    if opts.archives_only and entry.store != STORE_RAW:
        # This mode asks nothing of the codec: intact containers are the verdict.
        result.ok = True
        return result
    result.ok = result.sha256 == entry.sha256 and result.bytes == entry.bytes
    return result


def _verify_raw(
    entry: FileEntry, assets: Path, result: FileResult, restore: Path | None
) -> None:
    """A verbatim copy: hashing the copy is the whole check."""
    src = assets / entry.parts[0].name
    result.bytes = src.stat().st_size
    result.sha256 = sha256_file(src)
    if restore is not None:
        dst = restore / entry.path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        apply_metadata(dst, entry)


def _verify_coded(
    entry: FileEntry,
    manifest: Manifest,
    assets: Path,
    opts: VerifyOptions,
    result: FileResult,
    restore: Path | None,
) -> None:
    """Decode every container of a rANS-stored file into the sink + hasher."""
    checksum = manifest.codec.checksum
    temp_mem = opts.temp_mem or manifest.codec.temp_mem()
    digest = hashlib.sha256()
    sink = _RestoreSink(restore, entry.path)
    try:
        for part in entry.parts:
            blob = _check_part(assets, part)
            for buf in _decode_part(blob, opts, checksum, temp_mem):
                digest.update(buf)
                result.bytes += len(buf)
                sink.feed(buf)
    finally:
        sink.close(entry)
    result.sha256 = digest.hexdigest()


def verify_manifest(
    manifest: Manifest,
    assets: Path,
    *,
    device: str = "cuda",
    temp_mem: int = 0,
    restore_out: Path | None = None,
    archives_only: bool = False,
    only: str | None = None,
    on_file=None,
) -> dict:
    """Verify every file in the manifest; the engine behind ``main``.

    ``compress_model.py`` calls this too, as the packing machine's self check, so
    a bad archive never leaves the machine that produced it unseen. Failures are
    data, not exceptions: they land in ``report["failures"]`` and flip
    ``report["ok"]``.
    """
    opts = VerifyOptions(
        device=device,
        temp_mem=temp_mem,
        restore_out=restore_out,
        archives_only=archives_only,
        only=only,
    )
    if restore_out is not None and not archives_only:
        if restore_out.exists() and any(restore_out.iterdir()):
            raise SystemExit(f"--restore-out {restore_out} is not empty")
        restore_out.mkdir(parents=True, exist_ok=True)
    if not archives_only and device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit(
                f"device={device!r} but torch.cuda.is_available() is False; "
                "run --archives-only to check the transfer on its own"
            )
        # Fail on a bad build before the first decode, not inside a generator.
        _codec()

    results: list[FileResult] = []
    failures: list[str] = []
    for entry in manifest.files:
        if opts.only and opts.only not in entry.path:
            continue
        result = verify_file(entry, manifest, Path(assets), opts)
        results.append(result)
        if result.error:
            failures.append(f"{result.path}: {result.error}")
        elif not result.ok:
            failures.append(
                f"{result.path}: decoded {result.bytes} B / sha256 "
                f"{(result.sha256 or '')[:16]}..., manifest says "
                f"{entry.bytes} B / {entry.sha256[:16]}..."
            )
        if on_file is not None:
            on_file(entry, result)

    decoded = sum(r.bytes for r in results)
    seconds = sum(r.ms for r in results) / 1e3
    return {
        "environment": local_env(),
        "mode": "archives-only" if archives_only else "decode",
        "device": None if archives_only else device,
        "restore_out": str(restore_out) if restore_out else None,
        "files_checked": len(results),
        "files_ok": sum(1 for r in results if r.ok),
        "decoded_bytes": decoded,
        "decode_seconds": seconds,
        "decode_gbps": decoded / seconds / 1e9 if seconds else 0.0,
        "results": [r.as_dict() for r in results],
        "failures": failures,
        "ok": not failures,
    }


def report_line(entry: FileEntry, result: FileResult) -> None:
    """Per-file progress line, shared by both CLIs."""
    if result.error:
        print(f"  FAIL {result.path}: {result.error}")
        return
    if result.sha256 is None:
        print(f"  {'ok  ' if result.ok else 'FAIL'} {result.path}: archives verified")
        return
    print(
        f"  {'ok  ' if result.ok else 'FAIL'} {result.path}: "
        f"{format_bytes(result.bytes)}, {result.ms:.0f} ms, "
        f"{format_bytes(result.bytes / max(result.ms / 1e3, 1e-9))}/s"
    )


# ============================================================================
# Cache compare (end to end)
# ============================================================================


def _cache_extras(cache: ModelCache, manifest: Manifest) -> list[str]:
    """Cache files this archive does not carry.

    The compare can only vouch for what was packed, so an uncovered file is
    reported rather than scored -- ``--include`` on the packing side makes
    partial coverage perfectly normal.
    """
    packed = {e.path for e in manifest.files}
    found = []
    for path in cache.path.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(cache.path).as_posix()
        if rel not in packed:
            found.append(rel)
    return sorted(found)


def compare_with_cache(
    manifest: Manifest,
    restore_out: Path,
    cache: ModelCache,
    verified: set[str],
) -> dict:
    """Hash each restored file against the cache copy of the same name.

    ``verified`` holds the paths whose decode already matched the manifest; the
    rest are left out, since their bytes are known to be wrong and a cache
    difference on top of that would blur two separate failures into one.
    """
    started = time.perf_counter()
    checked = ok = total = 0
    failures: list[str] = []
    for entry in manifest.files:
        if entry.path not in verified:
            continue
        restored = restore_out / entry.path
        original = cache.path / entry.path
        if not original.is_file():
            failures.append(f"{entry.path}: absent from the {cache.platform} cache")
            continue
        if not restored.is_file():
            failures.append(f"{entry.path}: was not restored to {restored}")
            continue
        checked += 1
        total += restored.stat().st_size
        # size first: it is free, and a length difference already settles it
        same = original.stat().st_size == restored.stat().st_size and (
            sha256_file(original) == sha256_file(restored)
        )
        ok += int(same)
        if not same:
            failures.append(f"{entry.path}: differs from {original}")
    return {
        "platform": cache.platform,
        "model": cache.model,
        "revision": cache.revision,
        "path": str(cache.path),
        "files_checked": checked,
        "files_ok": ok,
        "bytes_compared": total,
        "seconds": time.perf_counter() - started,
        "not_packed": _cache_extras(cache, manifest),
        "failures": failures,
        "ok": not failures,
    }


def _run_cache_compare(args, manifest: Manifest, report: dict) -> dict | None:
    """Decide whether the end-to-end compare applies, then run and print it."""
    model = args.model or manifest.source.get("model")
    if not model:
        return None  # nothing identifies a platform snapshot to compare against
    if args.archives_only:
        print("cache   : end-to-end compare skipped (--archives-only never decodes)")
        return None
    if not report["restore_out"]:
        print("cache   : end-to-end compare skipped (it needs --restore-out)")
        return None
    cache = find_model_cache(model, args.platform, args.revision)
    if cache is None:
        print(cache_miss_hint(model, args.platform, args.revision))
        print("          compare skipped: the verdict rests on the manifest hashes")
        return None
    note = f" ({cache.note})" if cache.note else ""
    print(
        f"\ncache   : {cache.model} @ {cache.revision} on {cache.platform} "
        f"-> {cache.path}{note}"
    )
    result = compare_with_cache(
        manifest,
        Path(report["restore_out"]),
        cache,
        {r["path"] for r in report["results"] if r["ok"]},
    )
    print(
        f"cache cmp: {result['files_ok']}/{result['files_checked']} restored "
        f"file(s) byte-identical to the cache, "
        f"{format_bytes(result['bytes_compared'])} in {result['seconds']:.1f} s "
        f"-> {'MATCH' if result['ok'] else 'MISMATCH'}"
    )
    for line in result["failures"]:
        print(f"           - {line}")
    if result["not_packed"]:
        shown = ", ".join(result["not_packed"][:8])
        extra = len(result["not_packed"]) - 8
        if extra > 0:
            shown += f" (+{extra} more)"
        print(f"           - not covered by this pack: {shown}")
    if not result["ok"]:
        print(
            "           the decode itself matched the manifest, so this cache is "
            "not the snapshot that was packed (revision drift or a damaged copy)"
        )
    return result


# ============================================================================
# CLI
# ============================================================================


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Decode and hash-verify a compress_model.py model archive.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--assets", default=DEFAULT_ASSETS, help="archive directory")
    add_platform_args(
        ap,
        model_help="model id 'org/name' to hash the restored files against; "
        "default: the id recorded in the manifest, if any",
    )
    ap.add_argument("--device", default="cuda", help="decode device")
    ap.add_argument(
        "--temp-mem",
        default=None,
        help="decode scratch bytes (default: taken from the manifest)",
    )
    ap.add_argument(
        "--restore-out",
        default=None,
        help="also write the restored files here (yields a usable model dir)",
    )
    ap.add_argument(
        "--archives-only",
        action="store_true",
        help="check container hashes only; no GPU, no decoding",
    )
    ap.add_argument("--only", default=None, help="substring filter on file paths")
    ap.add_argument(
        "--report-json", default=None, help="write the machine-readable report here"
    )
    return ap


def _print_header(manifest: Manifest, assets: Path, archives_only: bool) -> dict:
    recorded = manifest.environment
    local = local_env()
    print(f"archive : {assets}")
    print(f"source  : {manifest.source['path']}")
    print(
        f"codec   : byte rANS in DGPC v2 containers block_size="
        f"{manifest.codec.block_size} chunk="
        f"{format_bytes(manifest.codec.chunk_bytes)} checksum="
        f"{manifest.codec.checksum}"
    )
    print(f"packed  : {_env_line(recorded)}")
    print(f"here    : {_env_line(local)}")
    if not archives_only:
        drift = env_drift(recorded, local)
        if drift:
            print("environment differs from the packing machine:")
            print("\n".join(drift))
    return local


def _env_line(env: dict) -> str:
    return (
        f"{env.get('device')} / dietgpu {env.get('dietgpu')} @ "
        f"{env.get('commit')} / torch {env.get('torch')}"
    )


def _print_verdict(manifest: Manifest, report: dict, archives_only: bool) -> None:
    totals = manifest.totals
    if archives_only:
        print(
            f"\narchive side: {format_bytes(totals['archive_bytes'])} holding "
            f"{format_bytes(totals['uncompressed_bytes'])} "
            f"(ratio {totals['ratio']:.4f})"
        )
    else:
        print(
            f"\nrestored {format_bytes(report['decoded_bytes'])} from "
            f"{report['files_checked']} of {len(manifest.files)} file(s); whole "
            f"archive {format_bytes(totals['archive_bytes'])} holding "
            f"{format_bytes(totals['uncompressed_bytes'])} "
            f"(ratio {totals['ratio']:.4f}), {report['decode_gbps']:.2f} GB/s decode"
        )
    for line in report["failures"]:
        print(f"  - {line}")
    verdict = (
        "container hashes match the manifest (transfer intact)"
        if archives_only
        else "byte-identical to the source on the packing machine"
    )
    head = "PASS" if report["ok"] else "FAIL"
    print(f"{head}: {report['files_ok']}/{report['files_checked']} file(s) {verdict}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    assets = Path(args.assets)
    manifest = read_manifest(assets)
    _print_header(manifest, assets, args.archives_only)
    print(
        f"verify  : {'container hashes' if args.archives_only else 'decode + sha256'}"
    )
    report = verify_manifest(
        manifest,
        assets,
        device=args.device,
        temp_mem=parse_size(args.temp_mem) if args.temp_mem else 0,
        restore_out=Path(args.restore_out) if args.restore_out else None,
        archives_only=args.archives_only,
        only=args.only,
        on_file=report_line,
    )
    _print_verdict(manifest, report, args.archives_only)
    compare = _run_cache_compare(args, manifest, report)
    if compare is not None:
        # Kept out of report["ok"] on purpose: the staged check above is what
        # says the codec survived the move, this says the cache survived too.
        report["cache_compare"] = compare
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, indent=2) + "\n")
        print(f"report  : {args.report_json}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
