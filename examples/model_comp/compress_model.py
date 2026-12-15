# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pack a model directory through DietGPU's byte rANS path and index it.

The packing half of the cross-machine check. Every file is encoded with the
byte rANS codec, the containers land under ``<out>/archives``, and
``<out>/manifest.json`` records what went in (schema in
:mod:`model_contract`). Copy that folder to a second machine, run
``verify_model.py`` there: it decodes with that machine's build and compares
bytes, so a PASS proves the bitstream survived the move.

Four decisions here are measured rather than assumed:

* **Shard by ``--chunk-size``.** Each slice is its own batch member and gets its
  own 256-symbol ANS table. Splitting a mixed file is a free ratio win, and it
  keeps every member under the byte path's per-member cap
  (``dietgpu.max_uncompressed_size()``, ~1.56 GiB at ``block_size=4096``).
* **Checksums on by default.** Without them a damaged archive decodes to
  plausible garbage instead of raising.
* **Small files are copied, not coded.** An archive carries ~544 B of fixed
  header, so a few-hundred-byte JSON config comes out 1.5x-3.5x bigger.
* **The manifest hashes decoded bytes, never archives.** The fused encoder
  appends each block in warp-completion order, so two runs on identical input
  write different archive bytes. ``cmp``-ing ``.dgpc`` files across machines is
  guaranteed to fail for no reason.

Python-only script (no ``test_`` name, so ``pytest examples/`` skips it)::

    .venv/bin/python examples/model_comp/compress_model.py \
        --src MODEL_DIR --out ASSETS_DIR

or, when the model already sits in a platform cache, name it instead of the
directory and let the cache path be resolved (:func:`model_contract.find_model_cache`)::

    .venv/bin/python examples/model_comp/compress_model.py \
        --model Qwen/Qwen3-0.6B --platform modelscope --out ASSETS_DIR

Source precedence is ``--src`` > the cache of ``--model`` > ``DEFAULT_SRC``. The
cache lookup never downloads: it reads ``MODELSCOPE_CACHE`` / ``HF_HUB_CACHE`` /
``HF_HOME`` (then the ``$HOME`` defaults) and refuses a directory that has no
weights, so a half-finished pull is reported rather than packed.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from model_contract import (
    ARCHIVE_SUBDIR,
    BLOCK_SIZES,
    RAW_SUBDIR,
    STORE_RANS,
    STORE_RAW,
    Codec,
    FileEntry,
    Manifest,
    ModelCache,
    Part,
    add_platform_args,
    cache_miss_hint,
    find_model_cache,
    format_bytes,
    local_env,
    parse_size,
    stamp,
    temp_mem_for,
)

import dietgpu

__all__ = [
    "PackOptions",
    "iter_source_files",
    "main",
    "pack_directory",
    "pack_file",
    "resolve_source",
]

# Convenience default for the local snapshot used to build this tool; pass
# --src (or --model) for anything else. Kept relative to $HOME so the checkout
# stays portable.
DEFAULT_SRC = str(
    Path.home() / ".cache/modelscope/models/Qwen--Qwen3-0.6B/snapshots/master"
)
DEFAULT_OUT = "assets/qwen3-0.6b-rans"


# ============================================================================
# Options
# ============================================================================


def resolve_source(args: argparse.Namespace) -> tuple[Path, ModelCache | None]:
    """Pick the directory to pack: ``--src`` > the ``--model`` cache > default.

    An explicit ``--src`` always wins, but ``--model`` is still resolved in that
    case so the manifest can record which platform revision the directory is
    supposed to be -- ``verify_model.py`` uses it for the end-to-end compare.
    """
    cache = None
    if args.model:
        cache = find_model_cache(args.model, args.platform, args.revision)
        if cache is None and not args.src:
            raise SystemExit(cache_miss_hint(args.model, args.platform, args.revision))
    src = args.src or (str(cache.path) if cache else DEFAULT_SRC)
    return Path(src), cache


@dataclass
class PackOptions:
    """Everything the packer needs, validated once by :func:`from_args`."""

    src: Path
    out: Path
    chunk_size: int = 16 << 20
    members_per_archive: int = 32
    block_size: int = 4096
    raw_under: int = 1 << 12
    checksum: bool = True
    temp_mem: int = 0  # 0 -> derived, see scratch()
    device: str = "cuda:0"
    include: tuple[str, ...] = ("*",)
    force: bool = False
    cache: ModelCache | None = None  # set when a platform id resolved

    @staticmethod
    def from_args(args: argparse.Namespace) -> PackOptions:
        """Turn parsed arguments into options, failing early on nonsense."""
        chunk_size = parse_size(args.chunk_size)
        limit = dietgpu.max_uncompressed_size(args.block_size)
        if chunk_size > limit:
            raise SystemExit(
                f"--chunk-size {format_bytes(chunk_size)} exceeds the byte path's "
                f"per-member limit {format_bytes(limit)}"
            )
        if args.members_per_archive < 1:
            raise SystemExit("--members-per-archive must be >= 1")
        src, cache = resolve_source(args)
        return PackOptions(
            src=src.resolve(),
            out=Path(args.out).resolve(),
            chunk_size=chunk_size,
            members_per_archive=args.members_per_archive,
            block_size=args.block_size,
            raw_under=parse_size(args.raw_under),
            checksum=not args.no_checksum,
            temp_mem=parse_size(args.temp_mem) if args.temp_mem else 0,
            device=args.device,
            include=tuple(args.include or ("*",)),
            force=args.force,
            cache=cache,
        )

    def scratch(self) -> int:
        """Encoder scratch for one full batch (see model_contract.temp_mem_for)."""
        return self.temp_mem or temp_mem_for(self.chunk_size, self.members_per_archive)


# ============================================================================
# Packing one file
# ============================================================================


def pack_file(path: Path, opts: PackOptions) -> FileEntry:
    """Store one source file and return its manifest entry.

    Below ``raw_under`` the file is copied verbatim, otherwise it is sliced into
    ``chunk_size`` members and grouped ``members_per_archive`` containers deep.
    Either way the returned ``sha256`` is the hash of the *source* bytes, built
    while streaming, so even a gigabyte file is read exactly once.
    """
    rel = path.relative_to(opts.src).as_posix()
    stat = path.stat()
    started = time.perf_counter()
    if stat.st_size < opts.raw_under:
        store = STORE_RAW
        parts, source_sha = _copy_raw(path, rel, opts)
    else:
        store = STORE_RANS
        parts, source_sha = _compress_chunks(path, rel, opts)
    archive_bytes = sum(p.bytes for p in parts)
    return FileEntry(
        path=rel,
        store=store,
        bytes=stat.st_size,
        sha256=source_sha,
        mode=stat.st_mode & 0o7777,
        mtime_ns=stat.st_mtime_ns,
        archive_bytes=archive_bytes,
        ratio=archive_bytes / stat.st_size if stat.st_size else 1.0,
        seconds=time.perf_counter() - started,
        parts=parts,
    )


def _copy_raw(path: Path, rel: str, opts: PackOptions) -> tuple[list[Part], str]:
    """Copy an undersized file into ``<out>/raw``; return part + source hash."""
    dst = opts.out / RAW_SUBDIR / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dst)
    data = dst.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    part = Part(name=str(dst.relative_to(opts.out)), bytes=len(data), sha256=sha)
    return [part], sha


def _compress_chunks(path: Path, rel: str, opts: PackOptions) -> tuple[list[Part], str]:
    """Stream, hash and entropy-code one file into its container parts."""
    digest = hashlib.sha256()
    parts: list[Part] = []
    batch: list[bytes] = []
    with path.open("rb") as fh:
        while chunk := fh.read(opts.chunk_size):
            digest.update(chunk)
            batch.append(chunk)
            if len(batch) == opts.members_per_archive:
                parts.append(_flush(batch, len(parts) + 1, rel, opts))
                batch = []
    if batch:
        parts.append(_flush(batch, len(parts) + 1, rel, opts))
    return parts, digest.hexdigest()


def _flush(chunks: list[bytes], index: int, rel: str, opts: PackOptions) -> Part:
    """Compress one batch of chunks into ``<out>/archives/<rel>.NNNN.dgpc``.

    ``compress_to_bytes`` has no ``block_size`` argument, so the two calls below
    reproduce it: ``compress_data_simple`` honours the block size and
    ``container.write_v2`` writes the same DGPC v2 framing that
    ``decompress_from_bytes`` reads (verified byte-for-byte at the default).
    """
    tensors = [
        torch.frombuffer(bytearray(c), dtype=torch.uint8).to(opts.device)
        for c in chunks
    ]
    archives = dietgpu.compress_data_simple(
        False,
        tensors,
        checksum=opts.checksum,
        temp_mem=opts.scratch(),
        block_size=opts.block_size,
    )
    blob = dietgpu.container.write_v2(tensors, archives, False, opts.checksum)
    dst = opts.out / ARCHIVE_SUBDIR / f"{rel}.{index:04d}.dgpc"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(blob)
    return Part(
        name=str(dst.relative_to(opts.out)),
        bytes=len(blob),
        sha256=hashlib.sha256(blob).hexdigest(),
    )


# ============================================================================
# Packing a directory
# ============================================================================


def iter_source_files(opts: PackOptions) -> list[Path]:
    """Sorted regular files under ``--src`` matching ``--include``.

    Symlinks are skipped, and so is the output tree in case it lives inside the
    source tree. fnmatch's ``*`` spans ``/`` by design.
    """
    out = opts.out.resolve()
    files = []
    for path in sorted(opts.src.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        if out in path.resolve().parents:
            continue
        rel = path.relative_to(opts.src).as_posix()
        if any(fnmatch.fnmatch(rel, pat) for pat in opts.include):
            files.append(path)
    return files


def pack_directory(opts: PackOptions, on_file=None) -> Manifest:
    """Pack the whole directory into ``opts.out`` and write the manifest.

    ``on_file(entry)`` fires once per file, for progress reporting.
    """
    _require_cuda(opts)
    _prepare_dirs(opts)
    files = iter_source_files(opts)
    if not files:
        raise SystemExit(f"no files under {opts.src} match {list(opts.include)}")

    source = {
        "path": str(opts.src),
        "file_count": len(files),
        "total_bytes": 0,  # filled in below, once every file is packed
    }
    if opts.cache is not None:
        # Provenance, not a requirement: it lets the verifying machine find the
        # same snapshot for its end-to-end compare without being told the id.
        source.update(
            {
                "model": opts.cache.model,
                "platform": opts.cache.platform,
                "revision": opts.cache.revision,
            }
        )
    manifest = Manifest(
        source=source,
        codec=Codec(
            block_size=opts.block_size,
            chunk_bytes=opts.chunk_size,
            members_per_archive=opts.members_per_archive,
            checksum=opts.checksum,
            raw_under_bytes=opts.raw_under,
            temp_mem_bytes=opts.scratch(),
        ),
        environment=local_env(),
        totals={},
        files=[],
        created_utc=stamp(),
    )
    for path in files:
        entry = pack_file(path, opts)
        manifest.files.append(entry)
        if on_file is not None:
            on_file(entry)
    _finish_totals(manifest)
    manifest.write(opts.out)
    return manifest


def _finish_totals(manifest: Manifest) -> None:
    """Fill the aggregate fields that only exist once every file is packed."""
    total_src = sum(e.bytes for e in manifest.files)
    total_arch = sum(e.archive_bytes for e in manifest.files)
    seconds = sum(e.seconds for e in manifest.files)
    manifest.source["total_bytes"] = total_src
    manifest.source["file_count"] = len(manifest.files)
    manifest.totals = {
        "uncompressed_bytes": total_src,
        "archive_bytes": total_arch,
        "ratio": total_arch / total_src if total_src else 1.0,
        "encode_seconds": seconds,
        "encode_gbps": total_src / seconds / 1e9 if seconds else 0.0,
        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def _require_cuda(opts: PackOptions) -> None:
    if not opts.src.is_dir():
        raise SystemExit(f"--src {opts.src} is not a directory")
    if not torch.cuda.is_available():
        raise SystemExit("compressing needs a working CUDA runtime")
    if torch.device(opts.device).type != "cuda":
        raise SystemExit(f"--device must be a CUDA device, got {opts.device}")


def _prepare_dirs(opts: PackOptions) -> None:
    """Refuse to clobber a non-empty target unless ``--force`` was passed."""
    if opts.out.exists() and any(opts.out.iterdir()) and not opts.force:
        raise SystemExit(f"{opts.out} is not empty; pass --force to overwrite it")
    for name in (ARCHIVE_SUBDIR, RAW_SUBDIR):
        target = opts.out / name
        if opts.force:
            shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True, exist_ok=True)


# ============================================================================
# CLI
# ============================================================================


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Compress a model directory with DietGPU's byte rANS path.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--src",
        default=None,
        help=f"model directory to pack (default: the cache of --model, "
        f"else {DEFAULT_SRC})",
    )
    ap.add_argument("--out", default=DEFAULT_OUT, help="asset directory to write")
    add_platform_args(
        ap,
        model_help="model id 'org/name' whose local cache is packed when --src "
        "is absent, and recorded as provenance when it is given",
    )
    ap.add_argument(
        "--chunk-size",
        default="16MiB",
        help="bytes per ANS member; each member gets its own symbol table",
    )
    ap.add_argument(
        "--members-per-archive",
        type=int,
        default=32,
        help="members packed into one DGPC container file",
    )
    ap.add_argument(
        "--block-size",
        type=int,
        default=4096,
        choices=BLOCK_SIZES,
        help="ANS block size; recorded inside the archive, so decoding "
        "needs no matching argument",
    )
    ap.add_argument(
        "--raw-under",
        default="4KiB",
        help="copy files smaller than this verbatim instead of entropy coding",
    )
    ap.add_argument(
        "--no-checksum",
        action="store_true",
        help="skip ANS checksums (saves a little, allows silent corruption)",
    )
    ap.add_argument(
        "--temp-mem",
        default=None,
        help="encoder scratch bytes (default: sized from chunk x members)",
    )
    ap.add_argument("--device", default="cuda:0", help="CUDA device to compress on")
    ap.add_argument(
        "--include",
        action="append",
        default=None,
        help="glob of files to pack, relative to --src (repeatable)",
    )
    ap.add_argument("--force", action="store_true", help="overwrite the out dir")
    ap.add_argument(
        "--no-self-verify",
        action="store_true",
        help="skip the decode-everything check on the packing machine",
    )
    ap.add_argument(
        "--report-json", default=None, help="write the self-verify report here"
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    opts = PackOptions.from_args(args)
    if opts.cache is not None:
        note = f" ({opts.cache.note})" if opts.cache.note else ""
        print(
            f"cache   : {opts.cache.model} @ {opts.cache.revision} "
            f"on {opts.cache.platform} -> {opts.cache.path}{note}"
        )
        if opts.src != opts.cache.path.resolve():
            print(f"          --src overrides it for packing: {opts.src}")
        print()
    print(
        f"packing : {opts.src}\n      -> {opts.out}\n"
        f"codec   : byte rANS block_size={opts.block_size} "
        f"chunk={format_bytes(opts.chunk_size)} members/archive="
        f"{opts.members_per_archive} checksum={opts.checksum} "
        f"temp_mem={format_bytes(opts.scratch())}\n"
    )
    manifest = pack_directory(opts, on_file=_report_file)
    _report_summary(manifest)
    if args.no_self_verify:
        return 0
    return _self_verify(args, manifest, opts)


def _report_file(entry: FileEntry) -> None:
    print(
        f"  {entry.path}: {format_bytes(entry.bytes)} -> "
        f"{format_bytes(entry.archive_bytes)} ({entry.ratio:.4f}) "
        f"[{entry.store}] {entry.seconds * 1e3:.0f} ms, "
        f"{len(entry.parts)} part(s)"
    )


def _report_summary(manifest: Manifest) -> None:
    totals = manifest.totals
    print(
        f"\n{len(manifest.files)} files: "
        f"{format_bytes(totals['uncompressed_bytes'])} -> "
        f"{format_bytes(totals['archive_bytes'])} (ratio {totals['ratio']:.4f}) "
        f"in {totals['encode_seconds']:.1f} s = {totals['encode_gbps']:.2f} GB/s "
        "(including host<->device copies)"
    )
    print(
        f"peak GPU memory reserved: {format_bytes(totals['peak_gpu_reserved_bytes'])}"
    )


def _self_verify(
    args: argparse.Namespace, manifest: Manifest, opts: PackOptions
) -> int:
    """Decode everything back on this machine before it is worth a copy."""
    import verify_model

    print("\nself-verify: decoding every archive back on this machine")
    report = verify_model.verify_manifest(
        manifest,
        opts.out,
        device=opts.device,
        temp_mem=opts.scratch(),
        on_file=verify_model.report_line,
    )
    for line in report["failures"]:
        print(f"  - {line}")
    print(
        f"self-verify {'PASS' if report['ok'] else 'FAIL'}: "
        f"{report['files_ok']}/{report['files_checked']} files, "
        f"{report['decode_seconds']:.1f} s, {report['decode_gbps']:.2f} GB/s"
    )
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, indent=2) + "\n")
        print(f"report  : {args.report_json}")
    if report["ok"]:
        print(
            f"\nnext: copy {opts.out} to the second machine, then there run\n"
            f"  python examples/model_comp/verify_model.py --assets {opts.out}"
        )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
