"""Raw ``.git/objects`` Merkle DAG plumbing for GitNecro.

Decodes loose zlib-compressed Git objects directly from disk, enforces SHA-1
digest and header integrity, rejects SHA-256 repositories early, falls back to
``git cat-file`` (``shell=False``) only when objects live in packfiles, and
extracts deterministic first-parent commit spines for binary search.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

_HEX2_RE = re.compile(r"^[0-9a-f]{2}$")
_HEX38_RE = re.compile(r"^[0-9a-f]{38}$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_PERSON_RE = re.compile(r"^(?P<identity>.+?)\s+(?P<ts>-?\d+)\s+(?P<tz>[+-]\d{4})$")
_VALID_OBJECT_TYPES = frozenset({"blob", "tree", "commit", "tag"})
_MAX_SYMLINK_REF_DEPTH = 16
_MAX_GOOD_TRAVERSAL_DEPTH = 10_000


class UnsupportedObjectFormatError(RuntimeError):
    """Raised when a Git repository uses an unsupported object format (e.g. sha256)."""


class ObjectIntegrityError(ValueError):
    """Raised when a Git object fails zlib, header, size, or SHA-1 verification."""


@dataclass(frozen=True)
class RawGitObject:
    """Decoded raw Git object payload with origin metadata."""

    sha: str
    obj_type: str
    size: int
    body: bytes
    source: Literal["loose", "pack"]


@dataclass(frozen=True)
class CommitNode:
    """Parsed Git commit node in the Merkle DAG."""

    sha: str
    tree_sha: str
    parents: tuple[str, ...]
    author: str
    author_timestamp: int
    committer: str
    message: str
    subject: str
    source: Literal["loose", "pack"]


def resolve_git_dir(repo_path: Path) -> Path:
    """Resolve the ``.git`` directory for standard repos, worktrees, or bare repos."""
    repo = Path(repo_path)
    dot_git = repo / ".git"
    if dot_git.is_dir():
        return dot_git

    if dot_git.is_file():
        content = dot_git.read_text(encoding="utf-8", errors="replace")
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("gitdir:"):
                raw_target = stripped[len("gitdir:") :].strip()
                if not raw_target:
                    raise ValueError(f"Empty gitdir pointer in {dot_git}")
                target = Path(raw_target)
                if not target.is_absolute():
                    target = (repo / target).resolve()
                if not target.exists():
                    raise FileNotFoundError(f"gitdir target does not exist: {target}")
                return target
        raise ValueError(f"Invalid .git pointer file without 'gitdir:': {dot_git}")

    if (repo / "objects").is_dir() and (repo / "HEAD").is_file():
        return repo

    raise FileNotFoundError(f"Not a git repository: {repo}")


def _resolve_common_dir(git_dir: Path) -> Path:
    """Resolve shared objects/config/refs directory (supporting linked worktrees)."""
    commondir_file = git_dir / "commondir"
    if commondir_file.is_file():
        rel = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
        if rel:
            common = Path(rel)
            if not common.is_absolute():
                common = (git_dir / common).resolve()
            return common
    return git_dir


def _strip_unquoted_comment(raw_val: str) -> str:
    """Strip inline ``#`` or ``;`` comments outside double quotes."""
    in_quotes = False
    escaped = False
    chars: list[str] = []
    for ch in raw_val:
        if escaped:
            chars.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_quotes:
            chars.append(ch)
            escaped = True
            continue
        if ch == '"':
            in_quotes = not in_quotes
            chars.append(ch)
            continue
        if not in_quotes and ch in ("#", ";"):
            break
        chars.append(ch)
    return "".join(chars).strip().strip('"').strip()


def _read_config_object_format(config_path: Path) -> str | None:
    """Parse ``extensions.objectformat`` from a Git config file (case-insensitive)."""
    if not config_path.is_file():
        return None

    in_extensions = False
    text = config_path.read_text(encoding="utf-8", errors="replace")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue

        if line.startswith("[") and "]" in line:
            header = line[1 : line.index("]")].strip()
            in_extensions = header.lower() == "extensions"
            continue

        if in_extensions and "=" in line:
            key, raw_val = line.split("=", 1)
            if key.strip().lower() == "objectformat":
                fmt = _strip_unquoted_comment(raw_val).lower()
                if fmt:
                    return fmt
    return None


def check_object_format(repo_path: Path) -> str:
    """Verify the repository uses SHA-1 and reject SHA-256 repositories early."""
    git_dir = resolve_git_dir(repo_path)
    common_dir = _resolve_common_dir(git_dir)

    config_candidates = [common_dir / "config"]
    if git_dir != common_dir:
        config_candidates.append(git_dir / "config")

    for config_path in config_candidates:
        fmt = _read_config_object_format(config_path)
        if fmt is not None:
            if fmt == "sha256":
                raise UnsupportedObjectFormatError(
                    "Git repositories configured with extensions.objectformat=sha256 are not supported."
                )
            if fmt != "sha1":
                raise UnsupportedObjectFormatError(
                    f"Unsupported Git object format {fmt!r} in {config_path}"
                )
            return fmt

    return "sha1"


def _validate_sha1_hex(sha: str) -> str:
    """Validate and normalize a 40-hex SHA-1 object ID."""
    norm = sha.strip().lower()
    if _HEX64_RE.fullmatch(norm):
        raise UnsupportedObjectFormatError(
            f"SHA-256 object IDs are not supported: {sha!r}"
        )
    if not _HEX40_RE.fullmatch(norm):
        raise ValueError(f"Expected 40-character hexadecimal SHA-1, got {sha!r}")
    return norm


def count_loose_objects(repo_path: Path) -> int:
    """Count loose ``<2-hex>/<38-hex>`` object files directly in ``.git/objects``."""
    check_object_format(repo_path)
    git_dir = resolve_git_dir(repo_path)
    common_dir = _resolve_common_dir(git_dir)
    objects_dir = common_dir / "objects"
    if not objects_dir.is_dir():
        return 0

    count = 0
    for subdir in objects_dir.iterdir():
        if not subdir.is_dir() or not _HEX2_RE.fullmatch(subdir.name.lower()):
            continue
        for obj_file in subdir.iterdir():
            if obj_file.is_file() and _HEX38_RE.fullmatch(obj_file.name.lower()):
                count += 1
    return count


def _parse_and_verify_raw_bytes(sha_norm: str, raw_bytes: bytes) -> tuple[str, int, bytes]:
    """Verify SHA-1 digest and parse ``<type> <size>\\0<body>`` from raw Git object bytes."""
    actual_sha = hashlib.sha1(raw_bytes).hexdigest()
    if actual_sha != sha_norm:
        raise ObjectIntegrityError(
            f"SHA-1 mismatch for object {sha_norm}: computed {actual_sha}"
        )

    nul_idx = raw_bytes.find(b"\x00")
    if nul_idx == -1:
        raise ObjectIntegrityError(f"Missing NUL header terminator in object {sha_norm}")

    header_bytes = raw_bytes[:nul_idx]
    body = raw_bytes[nul_idx + 1 :]
    try:
        header_text = header_bytes.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ObjectIntegrityError(
            f"Non-ASCII object header in object {sha_norm}"
        ) from exc

    parts = header_text.split(" ")
    if len(parts) != 2:
        raise ObjectIntegrityError(
            f"Malformed object header {header_text!r} in object {sha_norm}"
        )

    obj_type, size_str = parts
    if obj_type not in _VALID_OBJECT_TYPES:
        raise ObjectIntegrityError(
            f"Unknown Git object type {obj_type!r} in object {sha_norm}"
        )

    try:
        declared_size = int(size_str)
    except ValueError as exc:
        raise ObjectIntegrityError(
            f"Invalid object size {size_str!r} in object {sha_norm}"
        ) from exc

    if declared_size < 0 or len(body) != declared_size:
        raise ObjectIntegrityError(
            f"Object size mismatch for {sha_norm}: header declares {declared_size} bytes, got {len(body)}"
        )

    return obj_type, declared_size, body


def _read_packed_object_fallback(repo_path: Path, sha_norm: str) -> RawGitObject:
    """Fall back to ``git cat-file`` (``shell=False``) when a loose object is missing."""
    type_proc = subprocess.run(
        ["git", "-C", str(repo_path), "cat-file", "-t", sha_norm],
        shell=False,
        capture_output=True,
        text=True,
        check=False,
    )
    if type_proc.returncode != 0:
        err = type_proc.stderr.strip() or f"exit code {type_proc.returncode}"
        raise ObjectIntegrityError(
            f"Unable to inspect Git object {sha_norm} via git cat-file: {err}"
        )

    obj_type = type_proc.stdout.strip()
    if obj_type not in _VALID_OBJECT_TYPES:
        raise ObjectIntegrityError(
            f"Unexpected Git object type {obj_type!r} returned for {sha_norm}"
        )

    body_proc = subprocess.run(
        ["git", "-C", str(repo_path), "cat-file", obj_type, sha_norm],
        shell=False,
        capture_output=True,
        check=False,
    )
    if body_proc.returncode != 0:
        err = body_proc.stderr.decode("utf-8", errors="replace").strip()
        raise ObjectIntegrityError(
            f"Unable to read Git object {sha_norm} via git cat-file: {err}"
        )

    body = body_proc.stdout
    reconstructed = f"{obj_type} {len(body)}\x00".encode("ascii") + body
    actual_sha = hashlib.sha1(reconstructed).hexdigest()
    if actual_sha != sha_norm:
        raise ObjectIntegrityError(
            f"SHA-1 mismatch for packed object {sha_norm}: computed {actual_sha}"
        )

    return RawGitObject(
        sha=sha_norm,
        obj_type=obj_type,
        size=len(body),
        body=body,
        source="pack",
    )


def read_raw_object(repo_path: Path, sha: str) -> RawGitObject:
    """Read and verify a raw Git object from ``.git/objects`` or packfile fallback."""
    check_object_format(repo_path)
    sha_norm = _validate_sha1_hex(sha)

    git_dir = resolve_git_dir(repo_path)
    common_dir = _resolve_common_dir(git_dir)
    loose_path = common_dir / "objects" / sha_norm[:2] / sha_norm[2:]

    if loose_path.is_file():
        compressed = loose_path.read_bytes()
        try:
            raw_bytes = zlib.decompress(compressed)
        except zlib.error as exc:
            raise ObjectIntegrityError(
                f"Failed to zlib-decompress loose object {sha_norm}: {exc}"
            ) from exc

        obj_type, size, body = _parse_and_verify_raw_bytes(sha_norm, raw_bytes)
        return RawGitObject(
            sha=sha_norm,
            obj_type=obj_type,
            size=size,
            body=body,
            source="loose",
        )

    return _read_packed_object_fallback(repo_path, sha_norm)


def _parse_person_field(raw_value: str) -> tuple[str, int]:
    """Parse ``Name <email> <unix_ts> <tz>`` into ``(identity, timestamp)``."""
    match = _PERSON_RE.match(raw_value.strip())
    if not match:
        return raw_value.strip(), 0
    return match.group("identity").strip(), int(match.group("ts"))


def parse_commit(repo_path: Path, sha: str) -> CommitNode:
    """Parse a raw commit object into a structured :class:`CommitNode`."""
    raw = read_raw_object(repo_path, sha)
    if raw.obj_type != "commit":
        raise ObjectIntegrityError(
            f"Expected 'commit' object for {raw.sha}, got {raw.obj_type!r}"
        )

    header_bytes, _, msg_bytes = raw.body.partition(b"\n\n")
    header_text = header_bytes.decode("utf-8", errors="replace")

    tree_sha = ""
    parents: list[str] = []
    author = ""
    author_timestamp = 0
    committer = ""
    encoding = "utf-8"

    for line in header_text.splitlines():
        if line.startswith(" "):
            # Multi-line signature/header continuation (e.g., gpgsig, mergetag).
            continue
        if line.startswith("tree "):
            tree_sha = line[5:].strip().lower()
        elif line.startswith("parent "):
            parents.append(line[7:].strip().lower())
        elif line.startswith("author "):
            author, author_timestamp = _parse_person_field(line[7:])
        elif line.startswith("committer "):
            committer, _ = _parse_person_field(line[10:])
        elif line.startswith("encoding "):
            candidate_enc = line[9:].strip()
            if candidate_enc:
                encoding = candidate_enc

    if not _HEX40_RE.fullmatch(tree_sha):
        raise ObjectIntegrityError(
            f"Commit {raw.sha} is missing a valid 40-hex tree SHA: {tree_sha!r}"
        )

    try:
        message = msg_bytes.decode(encoding, errors="replace").rstrip("\n")
    except LookupError:
        message = msg_bytes.decode("utf-8", errors="replace").rstrip("\n")

    subject = message.splitlines()[0].strip() if message.strip() else ""

    return CommitNode(
        sha=raw.sha,
        tree_sha=tree_sha,
        parents=tuple(parents),
        author=author,
        author_timestamp=author_timestamp,
        committer=committer,
        message=message,
        subject=subject,
        source=raw.source,
    )


def _read_packed_refs(common_dir: Path) -> dict[str, str]:
    """Parse ``.git/packed-refs`` into a mapping of ref name to peeled/target SHA."""
    packed_path = common_dir / "packed-refs"
    if not packed_path.is_file():
        return {}

    refs: dict[str, str] = {}
    last_ref: str | None = None
    for raw_line in packed_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("^"):
            peeled = line[1:].strip().lower()
            if last_ref is not None and (
                _HEX40_RE.fullmatch(peeled) or _HEX64_RE.fullmatch(peeled)
            ):
                refs[last_ref] = peeled
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            sha_hex, ref_name = parts[0].strip().lower(), parts[1].strip()
            refs[ref_name] = sha_hex
            last_ref = ref_name
        else:
            last_ref = None
    return refs


def _peel_to_commit_sha(repo_path: Path, sha: str) -> str:
    """Peel annotated tag objects down to the underlying commit SHA."""
    current = _validate_sha1_hex(sha)
    for _ in range(_MAX_SYMLINK_REF_DEPTH):
        raw = read_raw_object(repo_path, current)
        if raw.obj_type == "commit":
            return raw.sha
        if raw.obj_type != "tag":
            raise ValueError(
                f"Object {raw.sha} has type {raw.obj_type!r}, expected 'commit'"
            )
        target_sha: str | None = None
        for line in raw.body.decode("utf-8", errors="replace").splitlines():
            if line.startswith("object "):
                target_sha = line[7:].strip().lower()
                break
            if not line:
                break
        if target_sha is None:
            raise ObjectIntegrityError(f"Malformed tag object {raw.sha}: missing object line")
        current = _validate_sha1_hex(target_sha)
    raise ValueError(f"Exceeded tag peeling depth starting from {sha}")


def _resolve_direct_ref(
    repo_path: Path,
    git_dir: Path,
    common_dir: Path,
    packed_refs: dict[str, str],
    ref: str,
    depth: int = 0,
) -> str | None:
    """Resolve ``HEAD``, symbolic refs, loose ref files, and ``packed-refs`` directly."""
    if depth > _MAX_SYMLINK_REF_DEPTH:
        raise ValueError(f"Symbolic ref loop detected while resolving {ref!r}")

    file_candidates: list[Path] = []
    packed_candidates: list[str] = []

    if ref == "HEAD" or ref.endswith("_HEAD"):
        file_candidates.append(git_dir / ref)
    elif ref.startswith("refs/"):
        file_candidates.extend([git_dir / ref, common_dir / ref])
        packed_candidates.append(ref)
    else:
        if "/" not in ref:
            file_candidates.append(git_dir / ref)
        for sub_ref in (
            f"refs/{ref}",
            f"refs/tags/{ref}",
            f"refs/heads/{ref}",
            f"refs/remotes/{ref}",
            f"refs/remotes/{ref}/HEAD",
        ):
            file_candidates.append(common_dir / sub_ref)
            packed_candidates.append(sub_ref)

    for candidate in file_candidates:
        if candidate.is_file():
            content = candidate.read_text(encoding="utf-8", errors="replace").strip()
            if content.startswith("ref:"):
                next_ref = content[4:].strip()
                return _resolve_direct_ref(
                    repo_path, git_dir, common_dir, packed_refs, next_ref, depth + 1
                )
            sha_norm = _validate_sha1_hex(content)
            return _peel_to_commit_sha(repo_path, sha_norm)

    for ref_name in packed_candidates:
        if ref_name in packed_refs:
            sha_norm = _validate_sha1_hex(packed_refs[ref_name])
            return _peel_to_commit_sha(repo_path, sha_norm)

    return None


def resolve_ref(repo_path: Path, ref: str = "HEAD") -> str:
    """Resolve a Git ref to a 40-hex commit SHA using direct files then ``rev-parse``."""
    check_object_format(repo_path)
    ref_clean = ref.strip()
    if not ref_clean:
        raise ValueError("Git ref must not be empty")

    if _HEX64_RE.fullmatch(ref_clean.lower()):
        raise UnsupportedObjectFormatError(
            f"SHA-256 object IDs are not supported: {ref!r}"
        )

    if _HEX40_RE.fullmatch(ref_clean.lower()):
        return _peel_to_commit_sha(repo_path, ref_clean.lower())

    git_dir = resolve_git_dir(repo_path)
    common_dir = _resolve_common_dir(git_dir)
    packed_refs = _read_packed_refs(common_dir)

    direct = _resolve_direct_ref(repo_path, git_dir, common_dir, packed_refs, ref_clean)
    if direct is not None:
        return direct

    proc = subprocess.run(
        ["git", "-C", str(repo_path), "rev-parse", "--verify", f"{ref_clean}^{{commit}}"],
        shell=False,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise ValueError(f"Cannot resolve Git ref {ref!r} in {repo_path}: {err}")

    return _validate_sha1_hex(proc.stdout.strip())


def extract_first_parent_spine(
    repo_path: Path,
    head_ref: str = "HEAD",
    good_sha: str | None = None,
    max_commits: int = 100,
) -> list[CommitNode]:
    """Build an oldest-to-newest first-parent commit spine for deterministic bisection."""
    if max_commits < 1:
        raise ValueError(f"max_commits must be >= 1, got {max_commits}")

    check_object_format(repo_path)
    head_sha = resolve_ref(repo_path, head_ref)
    good_resolved = resolve_ref(repo_path, good_sha) if good_sha is not None else None

    limit = max(_MAX_GOOD_TRAVERSAL_DEPTH, max_commits) if good_resolved is not None else max_commits

    spine_reversed: list[CommitNode] = []
    visited: set[str] = set()
    current_sha: str | None = head_sha
    found_good = False

    while current_sha is not None and len(spine_reversed) < limit:
        if current_sha in visited:
            raise ObjectIntegrityError(
                f"Cycle detected in first-parent commit graph at {current_sha}"
            )
        visited.add(current_sha)

        node = parse_commit(repo_path, current_sha)
        spine_reversed.append(node)

        if good_resolved is not None and node.sha == good_resolved:
            found_good = True
            break

        current_sha = node.parents[0] if node.parents else None

    if good_resolved is not None and not found_good:
        raise ValueError(
            f"Baseline commit {good_sha!r} ({good_resolved}) is not reachable along "
            f"first-parent history from {head_ref!r} ({head_sha})."
        )

    spine_reversed.reverse()
    return spine_reversed
