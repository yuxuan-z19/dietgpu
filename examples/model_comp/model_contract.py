# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The on-disk contract shared by ``compress_model.py`` and ``verify_model.py``.

Both scripts are thin on purpose: this module owns the manifest schema, the
environment probe, the model-platform cache lookup and the small primitives they
both need (size parsing, hashing, scratch sizing). The archive format is what has
to survive a move between two machines, so keeping one typed description of it
here is the whole point -- the packer cannot write a field the verifier would
misread, and neither CLI gets to invent its own idea of where a snapshot lives.

Layout written by :func:`Manifest.write`'s callers::

    <assets>/manifest.json            # Manifest.as_dict(), the index below
    <assets>/archives/<rel>.NNNN.dgpc # DGPC containers, <= members_per_archive each
    <assets>/raw/<rel>                # files copied verbatim (store == "raw")

Not versioned, deliberately: the container files themselves are ``DGPC`` v2
produced by ``dietgpu.compress_to_bytes``, whose own format is the library's
responsibility. Only the index around them is ours.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

__all__ = [
    "ARCHIVE_SUBDIR",
    "BLOCK_SIZES",
    "MANIFEST_NAME",
    "PLATFORMS",
    "PLATFORM_AUTO",
    "PLATFORM_HUGGINGFACE",
    "PLATFORM_MODELSCOPE",
    "RAW_SUBDIR",
    "STORE_RANS",
    "STORE_RAW",
    "Codec",
    "FileEntry",
    "Manifest",
    "ModelCache",
    "Part",
    "add_platform_args",
    "apply_metadata",
    "cache_miss_hint",
    "cache_roots",
    "env_drift",
    "find_model_cache",
    "format_bytes",
    "is_model_snapshot",
    "local_env",
    "parse_model_id",
    "parse_size",
    "read_manifest",
    "sha256_file",
    "stamp",
    "temp_mem_for",
]

MANIFEST_FORMAT = "dietgpu-model-rans/1"
MANIFEST_NAME = "manifest.json"
ARCHIVE_SUBDIR = "archives"
RAW_SUBDIR = "raw"

#: How a source file was stored; ``raw`` files skip the codec entirely.
STORE_RANS = "rans"
STORE_RAW = "raw"

BLOCK_SIZES = (4096, 8192, 32768)

# Environment fields whose difference can invalidate a cross-machine result.
# hostname / device / capability are expected to differ: that is the test.
CRITICAL_KEYS = ("dietgpu", "commit", "torch", "torch_cuda")

# Unit table for size-valued command-line arguments.
_UNITS = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1024,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1024**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1024**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1024**4,
    "tib": 1024**4,
}


# ============================================================================
# Small primitives
# ============================================================================


def parse_size(text: str | int) -> int:
    """Parse ``"16MiB"`` / ``"4096"`` / ``"1g"`` into a positive byte count."""
    s = str(text).strip().lower().replace(" ", "")
    i = 0
    while i < len(s) and (s[i].isdigit() or s[i] == "."):
        i += 1
    unit = s[i:]
    if i == 0 or unit not in _UNITS:
        raise ValueError(f"not a size: {text!r} (use B/K/M/G/T, 'iB' optional)")
    n = int(float(s[:i]) * _UNITS[unit])
    if n <= 0:
        raise ValueError(f"size must be positive, got {text!r}")
    return n


def format_bytes(n: float) -> str:
    """Human-readable byte count in binary units."""
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.0f} B" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    raise AssertionError("unreachable")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Streamed sha256, so a multi-GB file never lands in RAM at once."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def temp_mem_for(chunk_bytes: int, members_per_archive: int) -> int:
    """Scratch that covers one batch, so the allocator never hits cudaMalloc.

    The byte path needs roughly 1.3x the batch's uncompressed bytes; coming up
    short makes ``StackDeviceMemory`` fall back to a cudaMalloc/cudaFree pair
    per call (with a glog warning each time), which dominates small batches.
    """
    return int(chunk_bytes * members_per_archive * 1.6) + (1 << 20)


# ============================================================================
# Environment
# ============================================================================


def git_info(repo_root: Path) -> dict:
    """Short commit + dirty flag of the dietgpu checkout; best effort."""
    info: dict = {"commit": None, "dirty": None}
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if commit.returncode != 0:
            return info
        info["commit"] = commit.stdout.strip()
        # -uno: untracked artifacts (this tool's own output dir) must not make
        # every checkout look dirty.
        status = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain", "-uno"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        info["dirty"] = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def local_env() -> dict:
    """Describe the machine running this code; recorded in manifest + report.

    Lets a cross-machine outcome be attributed to a version drift instead of a
    codec bug, without anyone pasting ``pip freeze`` around.
    """
    import dietgpu  # lazy: --archives-only must work with a broken build

    env = {
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device": None,
        "capability": None,
        "dietgpu": getattr(dietgpu, "__version__", "unknown"),
    }
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(torch.cuda.current_device())
        env["device"] = prop.name
        env["capability"] = f"{prop.major}.{prop.minor}"
    env.update(git_info(Path(__file__).resolve().parents[2]))
    return env


def env_drift(recorded: dict, local: dict) -> list[str]:
    """Lines describing environment fields that changed since packing."""
    lines = [
        f"  {key}: archive={recorded.get(key)!r} local={local.get(key)!r}"
        for key in CRITICAL_KEYS
        if recorded.get(key) != local.get(key)
    ]
    for key in ("hostname", "device", "capability"):
        if recorded.get(key) != local.get(key):
            lines.append(
                f"  {key}: archive={recorded.get(key)!r} local={local.get(key)!r} "
                "(expected: this is the second machine)"
            )
    return lines


# ============================================================================
# Model platform / local cache
# ============================================================================

#: Platforms whose *already downloaded* snapshot this tool can pick up. Nothing
#: here downloads anything; it only maps an ``org/name`` id onto the directory
#: the corresponding client would have written it to.
PLATFORM_MODELSCOPE = "modelscope"
PLATFORM_HUGGINGFACE = "huggingface"
PLATFORM_AUTO = "auto"
PLATFORMS = (PLATFORM_MODELSCOPE, PLATFORM_HUGGINGFACE)

#: A snapshot has to hold ``config.json`` plus at least one weight file. Shards
#: (``model-00007-of-00012.safetensors``) match by suffix, so the check survives
#: the sharded layouts without listing every filename a repo could use.
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")

#: The revision names the clients themselves fall back on, in their order.
_DEFAULT_REVISIONS = ("master", "main")

#: Env vars that relocate a cache, in the precedence the SDKs apply. Checked in
#: this order, so ``HF_HUB_CACHE`` wins over ``HF_HOME`` just as it does for
#: ``huggingface-cli``; empty is treated as unset, like the SDKs do.
_CACHE_ENV = {
    PLATFORM_MODELSCOPE: ("MODELSCOPE_CACHE",),
    PLATFORM_HUGGINGFACE: ("HF_HUB_CACHE", "HF_HOME"),
}


def parse_model_id(model: str) -> tuple[str, str]:
    """Split ``"Qwen/Qwen3-0.6B"`` into ``(org, name)``."""
    parts = [part.strip() for part in model.split("/")]
    if len(parts) != 2 or not all(parts):
        raise SystemExit(f"expected a model id like 'Qwen/Qwen3-0.6B', got {model!r}")
    return parts[0], parts[1]


def _platform_order(platform_id: str) -> tuple[str, ...]:
    """Which caches to probe, in probe order."""
    if platform_id == PLATFORM_AUTO:
        return PLATFORMS
    if platform_id not in PLATFORMS:
        raise SystemExit(
            f"--platform must be one of {' or '.join((PLATFORM_AUTO, *PLATFORMS))}, "
            f"got {platform_id!r}"
        )
    return (platform_id,)


def _expand(value: str) -> Path:
    """Apply ``$VAR`` and ``~`` the way both clients do before trusting a path.

    A shell already expands ``export HF_HOME="$WORK_TOOLS/hf"``, but a value
    coming from an env file, a ``.env`` or a test fixture can still hold a
    literal ``$WORK_TOOLS`` or ``~``; both SDKs run the value through
    ``expandvars``/``expanduser``, so this has to as well or the tool and the
    client end up looking in different places.
    """
    return Path(os.path.expandvars(os.path.expanduser(value)))


def _env_dir(name: str) -> Path | None:
    """A cache env var, expanded -- or ``None`` when it is unset or empty."""
    value = os.environ.get(name)
    return _expand(value) if value else None


def cache_roots(platform_id: str) -> list[Path]:
    """Cache roots for a platform: env vars first, then the client's default.

    Relocating the cache out of ``$HOME`` (``MODELSCOPE_CACHE``, ``HF_HOME``,
    ``XDG_CACHE_HOME`` pointing at a data volume) is the normal setup on shared
    machines, so ignoring those variables would report a model as missing while
    its own client is busy writing it somewhere else.
    """
    xdg = _env_dir("XDG_CACHE_HOME") or Path.home() / ".cache"
    if platform_id == PLATFORM_MODELSCOPE:
        roots = [_env_dir("MODELSCOPE_CACHE") or xdg / "modelscope"]
        # SDK <=1.37 added a ``hub`` level below the root and leaves repos there
        # after an upgrade, so it is probed as a fallback.
        return roots + [roots[0] / "hub"]
    if platform_id == PLATFORM_HUGGINGFACE:
        hub = _env_dir("HF_HUB_CACHE")
        if hub:
            return [hub]
        home = _env_dir("HF_HOME")
        return [home / "hub" if home else xdg / "huggingface" / "hub"]
    raise ValueError(f"unknown platform: {platform_id!r}")


def _model_dirs(platform_id: str, org: str, name: str) -> list[Path]:
    """Candidate directories for one model, most authoritative first.

    ``modelscope`` uses ``<org>--<name>``, ``huggingface`` ``models--<org>--
    <name>``. The extra modelscope entry is the pre-1.38 layout, which nested
    the two segments and escaped dots as ``___``; the current SDK still keeps a
    compatibility link at that path.
    """
    out = []
    for root in cache_roots(platform_id):
        if platform_id == PLATFORM_MODELSCOPE:
            out.append(root / "models" / f"{org}--{name}")
            out.append(root / "models" / org / name.replace(".", "___"))
        else:
            out.append(root / f"models--{org}--{name}")
    return out


def is_model_snapshot(path: Path) -> bool:
    """Is this a downloaded model, rather than a stub left by an aborted pull?

    A cache entry can exist and still be unusable. Packing one that only holds
    JSON produces a fine-looking archive of nothing, so the directory has to
    carry weights before either CLI is willing to treat it as the source.
    """
    if not path.is_dir():
        return False
    # is_file() follows symlinks, which is what the huggingface snapshots are:
    # a dangling link into blobs/ fails here instead of packing a hole.
    files = [p for p in path.iterdir() if p.is_file()]
    has_config = any(p.name == "config.json" for p in files)
    has_weights = any(p.name.endswith(_WEIGHT_SUFFIXES) for p in files)
    return has_config and has_weights


@dataclass
class ModelCache:
    """One snapshot found on this machine, with the provenance to name it."""

    platform: str
    model: str  # normalised "org/name"
    revision: str  # the snapshot directory name as found on disk
    path: Path
    note: str | None = None  # set when the revision had to be guessed


def _pick_snapshot(
    model_dir: Path, revision: str | None
) -> tuple[Path, str, str | None] | None:
    """Resolve ``(snapshot dir, revision label, note)`` under one model dir.

    ``None`` means this candidate has nothing the caller asked for. The clients
    name that directory differently -- modelscope the branch (``master``),
    huggingface the full commit sha -- so an exact match alone would fail for
    ``--revision main`` on a huggingface cache; falling back to a unique prefix
    keeps short shas usable.
    """
    snapshots = model_dir / "snapshots"
    entries = (
        sorted((p for p in snapshots.iterdir() if p.is_dir()), key=lambda p: p.name)
        if snapshots.is_dir()
        else []
    )
    if not entries:
        # No snapshots/ level: the legacy modelscope compatibility link, or a
        # directory someone unpacked out of a cache. The model dir is the
        # snapshot itself, and its revision is only nominal.
        if not model_dir.is_dir():
            return None
        label = revision or _DEFAULT_REVISIONS[0]
        return model_dir, label, "this cache layout has no snapshots/<revision> level"
    if revision:
        exact = snapshots / revision
        if exact.is_dir():
            return exact, revision, None
        matches = [p for p in entries if p.name.startswith(revision)]
        if len(matches) == 1:  # a short sha still names exactly one snapshot
            return (
                matches[0],
                matches[0].name,
                (f"--revision {revision} resolved to {matches[0].name}"),
            )
        return None
    for preferred in _DEFAULT_REVISIONS:
        hit = snapshots / preferred
        if hit.is_dir():  # what the client's own default would have returned
            return hit, preferred, None
    if len(entries) == 1:
        return entries[0], entries[0].name, None
    # Several revisions, no default branch among them and nothing asked for: the
    # most recently written one is what a fresh download just produced. Say so,
    # rather than letting the user believe they packed them all.
    newest = max(entries, key=lambda p: p.stat().st_mtime)
    return (
        newest,
        newest.name,
        (
            f"{len(entries)} snapshots in the cache, used the newest "
            f"({newest.name}); pass --revision to choose"
        ),
    )


def find_model_cache(
    model: str,
    platform: str = PLATFORM_AUTO,
    revision: str | None = None,
) -> ModelCache | None:
    """Locate a complete snapshot of ``org/name`` in the platform cache(s).

    ``auto`` probes modelscope first, then huggingface; the order only decides
    which copy wins when this machine happens to hold both. Within a platform,
    the cache root comes from its env vars (see :func:`cache_roots`).
    """
    org, name = parse_model_id(model)
    if revision and (Path(revision).name != revision or revision.startswith(".")):
        raise SystemExit(f"--revision must be one path component, got {revision!r}")
    for platform_id in _platform_order(platform):
        for model_dir in _model_dirs(platform_id, org, name):
            picked = _pick_snapshot(model_dir, revision)
            if picked is None:
                continue
            path, label, note = picked
            if is_model_snapshot(path):
                return ModelCache(platform_id, f"{org}/{name}", label, path, note)
    return None


def _download_cmds(
    platforms: tuple[str, ...], model: str, revision: str | None
) -> list[str]:
    """The commands that would fill the cache the caller asked about."""
    suffix = f" --revision {revision}" if revision else ""
    cmds = []
    if PLATFORM_MODELSCOPE in platforms:
        cmds.append(f"modelscope download --model {model}{suffix}")
    if PLATFORM_HUGGINGFACE in platforms:
        cmds.append(f"huggingface-cli download {model}{suffix}")
    return cmds


def cache_miss_hint(
    model: str,
    platform: str = PLATFORM_AUTO,
    revision: str | None = None,
) -> str:
    """Explain a failed :func:`find_model_cache` and name what to run next."""
    org, name = parse_model_id(model)
    order = _platform_order(platform)
    checked, partial = [], []
    for platform_id in order:
        dirs = _model_dirs(platform_id, org, name)
        picked = next(
            (p for d in dirs if (p := _pick_snapshot(d, revision)) is not None), None
        )
        if picked is None:
            checked += [str(d / "snapshots") for d in dirs]
        elif not is_model_snapshot(picked[0]):
            partial.append(str(picked[0]))
    lines = [f"no usable snapshot of {model} for platform {'/'.join(order)}"]
    if checked:
        env = "/".join(v for p in order for v in _CACHE_ENV[p])
        lines.append(f"checked these snapshot roots ({env} honoured):")
        lines.append("  " + "\n  ".join(checked))
    if partial:
        lines.append(
            "found without weights, likely a partial download:\n  "
            + "\n  ".join(partial)
        )
    cmds = _download_cmds(order, model, revision)
    if cmds:
        lines.append("fetch it first, e.g.\n  " + "\n  ".join(cmds))
    return "\n".join(lines)


def add_platform_args(ap: argparse.ArgumentParser, *, model_help: str) -> None:
    """The ``--model`` / ``--platform`` / ``--revision`` trio, shared by both CLIs."""
    group = ap.add_argument_group(
        "model platform cache",
        "resolve an 'org/name' id to a snapshot already downloaded locally; "
        "nothing is downloaded here. The cache location comes from the "
        "platform's own env vars (MODELSCOPE_CACHE, HF_HUB_CACHE, HF_HOME) "
        "before any $HOME default",
    )
    group.add_argument("--model", default=None, help=model_help)
    group.add_argument(
        "--platform",
        default=PLATFORM_AUTO,
        choices=(PLATFORM_AUTO, *PLATFORMS),
        help="which client's cache to read; 'auto' tries both, modelscope first",
    )
    group.add_argument(
        "--revision",
        default=None,
        help="snapshot to use (branch name, commit sha or unique prefix); "
        "default: master/main, else the only one, else the newest",
    )


# ============================================================================
# Manifest schema
# ============================================================================


@dataclass
class Part:
    """One DGPC container on disk, as indexed by the manifest."""

    name: str  # path relative to the assets dir
    bytes: int
    sha256: str

    @staticmethod
    def from_dict(data: dict) -> Part:
        return Part(data["name"], int(data["bytes"]), data["sha256"])

    def as_dict(self) -> dict:
        return {"name": self.name, "bytes": self.bytes, "sha256": self.sha256}


@dataclass
class FileEntry:
    """One source file: its identity (hash) plus the parts holding its bytes."""

    path: str  # relative to the packed source directory
    store: str  # STORE_RANS or STORE_RAW
    bytes: int
    sha256: str
    mode: int
    mtime_ns: int
    archive_bytes: int
    ratio: float
    seconds: float
    parts: list[Part] = field(default_factory=list)

    @staticmethod
    def from_dict(data: dict) -> FileEntry:
        return FileEntry(
            path=data["path"],
            store=data["store"],
            bytes=int(data["bytes"]),
            sha256=data["sha256"],
            mode=int(data.get("mode", 0o644)),
            mtime_ns=int(data.get("mtime_ns", 0)),
            archive_bytes=int(data.get("archive_bytes", 0)),
            ratio=float(data.get("ratio", 1.0)),
            seconds=float(data.get("seconds", 0.0)),
            parts=[Part.from_dict(p) for p in data["archives"]],
        )

    def as_dict(self) -> dict:
        # "archives" stays the JSON key: it predates the raw/rans split and old
        # manifests are still readable, so the name is part of the contract.
        return {
            "path": self.path,
            "store": self.store,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "mode": self.mode,
            "mtime_ns": self.mtime_ns,
            "archive_bytes": self.archive_bytes,
            "ratio": self.ratio,
            "seconds": self.seconds,
            "archives": [p.as_dict() for p in self.parts],
        }


@dataclass
class Codec:
    """What the packer used, and therefore what the reader must assume.

    ``block_size`` is the odd one out: it is recorded inside every ANS archive,
    so a decoder does not need it -- it is here for reproducibility only.
    ``checksum`` genuinely must match on both sides.
    """

    api: str = "dietgpu.compress_data_simple + container.write_v2"
    compress_as_float: bool = False
    block_size: int = 4096
    chunk_bytes: int = 16 << 20
    members_per_archive: int = 32
    checksum: bool = True
    raw_under_bytes: int = 1 << 12
    temp_mem_bytes: int = 0

    @staticmethod
    def from_dict(data: dict) -> Codec:
        known = {f for f in Codec.__dataclass_fields__}
        return Codec(**{k: v for k, v in data.items() if k in known})

    def as_dict(self) -> dict:
        return {
            "api": self.api,
            "compress_as_float": self.compress_as_float,
            "block_size": self.block_size,
            "chunk_bytes": self.chunk_bytes,
            "members_per_archive": self.members_per_archive,
            "checksum": self.checksum,
            "raw_under_bytes": self.raw_under_bytes,
            "temp_mem_bytes": self.temp_mem_bytes,
        }

    def temp_mem(self) -> int:
        """Scratch for one batch: what the packer used, or a safe default."""
        if self.temp_mem_bytes > 0:
            return self.temp_mem_bytes
        return temp_mem_for(self.chunk_bytes, self.members_per_archive)


@dataclass
class Manifest:
    """``manifest.json``: the index a second machine needs in order to judge."""

    source: dict  # {"path", "file_count", "total_bytes"}
    codec: Codec
    environment: dict  # local_env() of the packing machine
    totals: dict  # {"uncompressed_bytes", "archive_bytes", "ratio", ...}
    files: list[FileEntry] = field(default_factory=list)
    format: str = MANIFEST_FORMAT
    created_utc: str = ""

    @staticmethod
    def from_dict(data: dict) -> Manifest:
        got = data.get("format")
        if got != MANIFEST_FORMAT:
            raise SystemExit(
                f"unsupported manifest format {got!r}; this build reads "
                f"{MANIFEST_FORMAT!r}"
            )
        return Manifest(
            source=data["source"],
            codec=Codec.from_dict(data["codec"]),
            environment=data.get("environment", {}),
            totals=data["totals"],
            files=[FileEntry.from_dict(f) for f in data["files"]],
            format=got,
            created_utc=data.get("created_utc", ""),
        )

    def as_dict(self) -> dict:
        return {
            "format": self.format,
            "created_utc": self.created_utc,
            "source": self.source,
            "codec": self.codec.as_dict(),
            "environment": self.environment,
            "totals": self.totals,
            "files": [f.as_dict() for f in self.files],
        }

    def write(self, assets: Path) -> Path:
        path = Path(assets) / MANIFEST_NAME
        path.write_text(json.dumps(self.as_dict(), indent=2) + "\n")
        return path

    @property
    def entries(self) -> list[FileEntry]:
        return self.files

    def entry(self, path: str) -> FileEntry:
        for f in self.files:
            if f.path == path:
                return f
        raise KeyError(f"{path!r} is not in this manifest")


def read_manifest(assets: Path) -> Manifest:
    """Load ``manifest.json`` and reject anything this build cannot honour."""
    path = Path(assets) / MANIFEST_NAME
    if not path.is_file():
        raise SystemExit(f"no manifest at {path}; is {assets} a compress_model output?")
    raw = json.loads(path.read_text())
    if not raw.get("files") or not raw.get("codec"):
        raise SystemExit(f"{path}: not a dietgpu model-rans manifest")
    return Manifest.from_dict(raw)


def stamp() -> str:
    """UTC timestamp used in the manifest header."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def apply_metadata(dst: Path, entry: FileEntry) -> None:
    """Reapply permission bits + mtime to a restored file (cosmetic fidelity)."""
    try:
        os.chmod(dst, entry.mode)
        if entry.mtime_ns:
            ns = entry.mtime_ns
            os.utime(dst, ns=(ns, ns))
    except OSError:
        pass  # the hash is what the verdict rests on
