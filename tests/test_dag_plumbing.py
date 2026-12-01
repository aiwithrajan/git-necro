"""Unit tests for raw ``.git/objects`` Merkle DAG plumbing and haunted repo fixture."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from git_necro.dag_plumbing import (
    CommitNode,
    ObjectIntegrityError,
    RawGitObject,
    UnsupportedObjectFormatError,
    check_object_format,
    count_loose_objects,
    extract_first_parent_spine,
    parse_commit,
    read_raw_object,
    resolve_git_dir,
    resolve_ref,
)
try:
    from tests.make_haunted_repo import HauntedRepoInfo, create_haunted_repo
except ModuleNotFoundError:
    from make_haunted_repo import HauntedRepoInfo, create_haunted_repo


def _git(repo: Path, args: list[str], env: dict[str, str] | None = None) -> str:
    """Run a Git command in ``repo`` with ``shell=False``."""
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        shell=False,
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.stdout.strip()


def _init_basic_repo(repo_path: Path) -> None:
    """Initialize a SHA-1 repo with deterministic local git user and gc.auto=0."""
    subprocess.run(
        ["git", "init", "-b", "main", str(repo_path)],
        shell=False,
        check=True,
        capture_output=True,
        text=True,
    )
    _git(repo_path, ["config", "gc.auto", "0"])
    _git(repo_path, ["config", "user.name", "Test Engineer"])
    _git(repo_path, ["config", "user.email", "test@gitnecro.dev"])


def _commit_file(
    repo_path: Path,
    filename: str,
    content: str,
    message: str,
    ts: int = 1760000000,
) -> str:
    """Write, stage, and commit a single file, returning the resulting SHA."""
    (repo_path / filename).write_text(content, encoding="utf-8")
    _git(repo_path, ["add", "--", filename])
    env = dict(os.environ)
    env.update(
        {
            "GIT_AUTHOR_DATE": f"{ts} +0000",
            "GIT_COMMITTER_DATE": f"{ts} +0000",
        }
    )
    _git(repo_path, ["commit", "-m", message], env=env)
    return _git(repo_path, ["rev-parse", "HEAD"])


def _eval_checkout_at_commit(clone_path: Path, sha: str, discount_pct: int) -> int:
    """Check out ``sha`` in an isolated clone and run ``calculate_order_total``."""
    _git(clone_path, ["checkout", "--detach", sha])
    env = dict(os.environ)
    env["PYTHONPATH"] = str(clone_path / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from shop_checkout.pricing import calculate_order_total; "
                f"print(calculate_order_total(10000, {discount_pct}))"
            ),
        ],
        shell=False,
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return int(proc.stdout.strip())


@pytest.fixture(scope="module")
def haunted_info(tmp_path_factory: pytest.TempPathFactory) -> HauntedRepoInfo:
    """Generate a single 40-commit haunted repo shared across read-only module tests."""
    target = tmp_path_factory.mktemp("haunted-repo") / "shop_repo"
    return create_haunted_repo(target)


def test_make_haunted_repo_structure_and_loose_objects(haunted_info: HauntedRepoInfo) -> None:
    assert len(haunted_info.commit_shas) == 40
    assert haunted_info.good_sha == haunted_info.commit_shas[0]
    assert haunted_info.culprit_sha == haunted_info.commit_shas[16]
    assert haunted_info.head_sha == haunted_info.commit_shas[39]

    loose = count_loose_objects(haunted_info.repo_path)
    assert loose >= 120
    assert haunted_info.loose_object_count == loose

    pack_dir = haunted_info.repo_path / ".git" / "objects" / "pack"
    assert not list(pack_dir.glob("*.pack"))

    config_text = (haunted_info.repo_path / ".git" / "config").read_text(encoding="utf-8")
    assert "auto = 0" in config_text


def test_haunted_repo_commit_16_passes_17_and_head_fail_and_revert_clean(
    haunted_info: HauntedRepoInfo,
    tmp_path: Path,
) -> None:
    clone_path = tmp_path / "checkout_eval_clone"
    subprocess.run(
        ["git", "clone", str(haunted_info.repo_path), str(clone_path)],
        shell=False,
        check=True,
        capture_output=True,
        text=True,
    )

    # Commit #1 (good baseline) and commit #16 pass for both <=50 and >50 discounts.
    for good_candidate in (haunted_info.good_sha, haunted_info.commit_shas[15]):
        assert _eval_checkout_at_commit(clone_path, good_candidate, 50) == 5000
        assert _eval_checkout_at_commit(clone_path, good_candidate, 60) == 4000
        assert _eval_checkout_at_commit(clone_path, good_candidate, 75) == 2500

    # Commit #17 (culprit) and HEAD pass for <=50, but fail (negative total) for >50.
    for bad_candidate in (haunted_info.culprit_sha, haunted_info.head_sha):
        assert _eval_checkout_at_commit(clone_path, bad_candidate, 25) == 7500
        assert _eval_checkout_at_commit(clone_path, bad_candidate, 50) == 5000
        assert _eval_checkout_at_commit(clone_path, bad_candidate, 51) < 0
        assert _eval_checkout_at_commit(clone_path, bad_candidate, 75) < 0
        assert _eval_checkout_at_commit(clone_path, bad_candidate, 100) < 0

    # Reverting commit #17 on HEAD applies cleanly without conflicts and fixes the bug.
    _git(clone_path, ["checkout", "main"])
    _git(clone_path, ["revert", "--no-commit", haunted_info.culprit_sha])
    env = dict(os.environ)
    env["PYTHONPATH"] = str(clone_path / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from shop_checkout.pricing import calculate_order_total; print(calculate_order_total(10000, 75))",
        ],
        shell=False,
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert int(proc.stdout.strip()) == 2500


def test_make_haunted_repo_cli_outputs_json(tmp_path: Path) -> None:
    cli_target = tmp_path / "cli_haunted"
    script_path = Path(__file__).resolve().parent / "make_haunted_repo.py"
    proc = subprocess.run(
        [sys.executable, str(script_path), str(cli_target)],
        shell=False,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert Path(payload["repo_path"]) == cli_target
    assert len(payload["commit_shas"]) == 40
    assert payload["good_sha"] == payload["commit_shas"][0]
    assert payload["culprit_sha"] == payload["commit_shas"][16]
    assert payload["head_sha"] == payload["commit_shas"][39]
    assert payload["loose_object_count"] >= 120


def test_loose_object_decoding_never_invokes_subprocess(
    haunted_info: HauntedRepoInfo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_subprocess(*args: object, **kwargs: object) -> object:
        raise AssertionError(f"subprocess.run must not be called for loose objects: {args!r}")

    monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

    repo = haunted_info.repo_path
    assert check_object_format(repo) == "sha1"
    assert resolve_ref(repo, "HEAD") == haunted_info.head_sha
    assert resolve_ref(repo, "main") == haunted_info.head_sha

    head_commit: CommitNode = parse_commit(repo, haunted_info.head_sha)
    assert head_commit.source == "loose"
    assert head_commit.sha == haunted_info.head_sha
    assert head_commit.author_timestamp > 0
    assert "@" in head_commit.author
    assert head_commit.subject == "chore(release): finalize v0.2.0 changelog notes in README"
    assert head_commit.parents == (haunted_info.commit_shas[38],)

    # Read raw tree object and verify header/body integrity without subprocess.
    raw_tree: RawGitObject = read_raw_object(repo, head_commit.tree_sha)
    assert raw_tree.source == "loose"
    assert raw_tree.obj_type == "tree"
    assert raw_tree.size == len(raw_tree.body)

    # Extract a blob SHA from the raw tree entry and read it via zlib too.
    nul_pos = raw_tree.body.find(b"\x00")
    assert nul_pos != -1
    first_blob_sha = raw_tree.body[nul_pos + 1 : nul_pos + 21].hex()
    raw_entry = read_raw_object(repo, first_blob_sha)
    assert raw_entry.source == "loose"
    assert raw_entry.size == len(raw_entry.body)

    # Traverse full 40-commit spine purely via zlib.
    spine = extract_first_parent_spine(repo, "HEAD", good_sha=haunted_info.good_sha)
    assert len(spine) == 40
    assert [node.sha for node in spine] == list(haunted_info.commit_shas)
    assert all(node.source == "loose" for node in spine)


def test_sha1_corruption_triggers_object_integrity_error(tmp_path: Path) -> None:
    repo = tmp_path / "corrupt_repo"
    _init_basic_repo(repo)
    sha = _commit_file(repo, "app.py", "x = 1\n", "initial commit")

    obj_path = repo / ".git" / "objects" / sha[:2] / sha[2:]
    assert obj_path.is_file()

    # Valid zlib stream, mismatched SHA-1 digest.
    obj_path.chmod(0o644)
    obj_path.write_bytes(zlib.compress(b"commit 5\x00hello"))
    with pytest.raises(ObjectIntegrityError, match="SHA-1 mismatch"):
        read_raw_object(repo, sha)

    # Corrupt zlib bytes.
    obj_path.write_bytes(b"not-a-valid-zlib-stream")
    with pytest.raises(ObjectIntegrityError, match="zlib-decompress"):
        read_raw_object(repo, sha)


def test_sha256_object_format_raises_unsupported_error(tmp_path: Path) -> None:
    # 1. Real git --object-format=sha256 repository
    sha256_repo = tmp_path / "sha256_real"
    subprocess.run(
        ["git", "init", "--object-format=sha256", "-b", "main", str(sha256_repo)],
        shell=False,
        check=True,
        capture_output=True,
        text=True,
    )
    _git(sha256_repo, ["config", "user.name", "Test"])
    _git(sha256_repo, ["config", "user.email", "test@gitnecro.dev"])
    head_64 = _commit_file(sha256_repo, "README.md", "sha256 test\n", "init sha256")
    assert len(head_64) == 64

    with pytest.raises(UnsupportedObjectFormatError):
        check_object_format(sha256_repo)
    with pytest.raises(UnsupportedObjectFormatError):
        count_loose_objects(sha256_repo)
    with pytest.raises(UnsupportedObjectFormatError):
        resolve_ref(sha256_repo, "HEAD")
    with pytest.raises(UnsupportedObjectFormatError):
        read_raw_object(sha256_repo, head_64)
    with pytest.raises(UnsupportedObjectFormatError):
        extract_first_parent_spine(sha256_repo)

    # 2. Case-insensitive config check with non-40-hex SHA rejection
    cfg_repo = tmp_path / "sha256_cfg"
    _init_basic_repo(cfg_repo)
    sha = _commit_file(cfg_repo, "file.txt", "abc\n", "init")
    config_file = cfg_repo / ".git" / "config"
    config_file.write_text(
        config_file.read_text(encoding="utf-8") + "\n[Extensions]\n\tobjectFormat = SHA256\n",
        encoding="utf-8",
    )
    with pytest.raises(UnsupportedObjectFormatError):
        check_object_format(cfg_repo)
    with pytest.raises(UnsupportedObjectFormatError):
        read_raw_object(cfg_repo, sha)


def test_packfile_fallback_after_git_gc(haunted_info: HauntedRepoInfo, tmp_path: Path) -> None:
    packed_repo = tmp_path / "packed_haunted"
    shutil.copytree(haunted_info.repo_path, packed_repo)

    # Override gc settings and run aggressive gc to pack all objects and refs.
    _git(packed_repo, ["config", "--unset-all", "gc.auto"])
    _git(packed_repo, ["config", "--unset-all", "gc.autopacklimit"])
    _git(packed_repo, ["gc", "--aggressive", "--prune=now"])

    assert count_loose_objects(packed_repo) == 0
    assert list((packed_repo / ".git" / "objects" / "pack").glob("*.pack"))

    assert resolve_ref(packed_repo, "HEAD") == haunted_info.head_sha
    culprit = parse_commit(packed_repo, haunted_info.culprit_sha)
    assert culprit.source == "pack"
    assert culprit.sha == haunted_info.culprit_sha

    spine = extract_first_parent_spine(
        packed_repo, "HEAD", good_sha=haunted_info.good_sha
    )
    assert len(spine) == 40
    assert [c.sha for c in spine] == list(haunted_info.commit_shas)
    assert all(c.source == "pack" for c in spine)


def test_merge_commit_first_parent_spine_and_reachability(tmp_path: Path) -> None:
    repo = tmp_path / "merge_repo"
    _init_basic_repo(repo)

    c0 = _commit_file(repo, "base.txt", "v0\n", "c0 root", ts=1760000100)
    c1 = _commit_file(repo, "base.txt", "v1\n", "c1 main", ts=1760000200)

    # Create side branch at c1
    _git(repo, ["checkout", "-b", "feature"])
    b1 = _commit_file(repo, "feat.txt", "f1\n", "b1 feature", ts=1760000300)
    b2 = _commit_file(repo, "feat.txt", "f2\n", "b2 feature", ts=1760000400)

    # Advance main and merge feature with --no-ff
    _git(repo, ["checkout", "main"])
    c2 = _commit_file(repo, "main.txt", "m2\n", "c2 main", ts=1760000500)
    env = dict(os.environ)
    env.update(
        {
            "GIT_AUTHOR_DATE": "1760000600 +0000",
            "GIT_COMMITTER_DATE": "1760000600 +0000",
        }
    )
    _git(repo, ["merge", "--no-ff", "feature", "-m", "m1 merge feature"], env=env)
    m1 = _git(repo, ["rev-parse", "HEAD"])
    c3 = _commit_file(repo, "main.txt", "m3\n", "c3 post-merge", ts=1760000700)

    merge_node = parse_commit(repo, m1)
    assert merge_node.parents == (c2, b2)

    full_spine = extract_first_parent_spine(repo, "HEAD")
    assert [n.sha for n in full_spine] == [c0, c1, c2, m1, c3]
    assert b1 not in {n.sha for n in full_spine}
    assert b2 not in {n.sha for n in full_spine}

    bounded = extract_first_parent_spine(repo, "HEAD", good_sha=c1)
    assert [n.sha for n in bounded] == [c1, c2, m1, c3]

    capped = extract_first_parent_spine(repo, "HEAD", max_commits=2)
    assert [n.sha for n in capped] == [m1, c3]

    # Side-branch commit not on first-parent spine must raise ValueError.
    with pytest.raises(ValueError, match="not reachable along first-parent history"):
        extract_first_parent_spine(repo, "HEAD", good_sha=b1)


def test_gitdir_worktree_pointer_and_annotated_tag_peeling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "wt_origin"
    _init_basic_repo(repo)
    c0 = _commit_file(repo, "app.py", "a = 1\n", "c0", ts=1760001000)
    c1 = _commit_file(repo, "app.py", "a = 2\n", "c1", ts=1760001100)

    env = dict(os.environ)
    env.update(
        {
            "GIT_AUTHOR_DATE": "1760001200 +0000",
            "GIT_COMMITTER_DATE": "1760001200 +0000",
        }
    )
    _git(repo, ["tag", "-a", "v1.0", "-m", "release v1.0", c0], env=env)

    wt_dir = tmp_path / "linked_wt"
    _git(repo, ["worktree", "add", "--detach", str(wt_dir), c1])
    try:
        # Resolve .git file gitdir pointer and annotated tag directly without subprocess.
        def _forbid_subprocess(*args: object, **kwargs: object) -> object:
            raise AssertionError("subprocess.run should not be called for direct loose refs")

        monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

        resolved_git_dir = resolve_git_dir(wt_dir)
        assert resolved_git_dir.is_dir()
        assert check_object_format(wt_dir) == "sha1"
        assert resolve_ref(wt_dir, "HEAD") == c1
        assert resolve_ref(wt_dir, "v1.0") == c0

        spine = extract_first_parent_spine(wt_dir, "HEAD", good_sha="v1.0")
        assert [node.sha for node in spine] == [c0, c1]
    finally:
        monkeypatch.undo()
        _git(repo, ["worktree", "remove", "--force", str(wt_dir)])


def test_raw_sha_regex_sanity_on_error_paths(tmp_path: Path) -> None:
    repo = tmp_path / "err_repo"
    _init_basic_repo(repo)
    _commit_file(repo, "a.txt", "1\n", "init")

    with pytest.raises(ValueError, match="40-character"):
        read_raw_object(repo, "not-a-sha")

    with pytest.raises(ObjectIntegrityError):
        read_raw_object(repo, "0" * 40)

    with pytest.raises(ValueError, match="max_commits"):
        extract_first_parent_spine(repo, max_commits=0)

    assert re.fullmatch(r"[0-9a-f]{40}", resolve_ref(repo, "HEAD"))


def test_resolve_ref_packed_refs_and_rev_parse_fallback(
    haunted_info: HauntedRepoInfo,
    tmp_path: Path,
) -> None:
    repo_copy = tmp_path / "packed_refs_copy"
    shutil.copytree(haunted_info.repo_path, repo_copy)

    # Pack refs while keeping objects loose so packed-refs direct lookup can be exercised.
    _git(repo_copy, ["pack-refs", "--all"])
    assert not (repo_copy / ".git" / "refs" / "heads" / "main").exists()
    assert (repo_copy / ".git" / "packed-refs").is_file()

    assert resolve_ref(repo_copy, "main") == haunted_info.head_sha
    assert resolve_ref(repo_copy, "HEAD~5") == haunted_info.commit_shas[34]
    assert resolve_ref(repo_copy, haunted_info.culprit_sha[:10]) == haunted_info.culprit_sha
