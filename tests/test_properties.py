"""Hypothesis property-based tests enforcing GitNecro zero-mutation invariants.

Verifies that across arbitrary commit sequences, culprit positions, and dirty
primary working-tree states, running raw DAG traversal, isolated worktree
bisection, and deterministic revert diff generation leaves the primary repo's
``HEAD`` ref, ``HEAD^{tree}`` hash, and full working-tree contents bit-for-bit
identical.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from hypothesis import HealthCheck, given, settings, strategies as st

from git_necro.bisect_sandbox import WorktreeSandbox, stage_repro_file
from git_necro.dag_plumbing import (
    ObjectIntegrityError,
    extract_first_parent_spine,
    parse_commit,
    read_raw_object,
)
from tests.make_haunted_repo import create_haunted_repo


def _git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        shell=False,
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.stdout.strip()


def _snapshot_working_tree(repo: Path) -> dict[str, str]:
    """Hash every file in the working tree (excluding ``.git``) for bit-for-bit comparison."""
    snapshot: dict[str, str] = {}
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d != ".git")
        for filename in sorted(files):
            full = Path(root) / filename
            rel = full.relative_to(repo).as_posix()
            snapshot[rel] = hashlib.sha256(full.read_bytes()).hexdigest()
    return snapshot


def _make_arbitrary_repo(
    base_dir: Path,
    num_commits: int,
    culprit_index: int,
    has_dirty_edit: bool,
    has_untracked_file: bool,
) -> tuple[Path, list[str]]:
    repo = base_dir / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Prop Test")
    _git(repo, "config", "user.email", "prop@gitnecro.local")
    _git(repo, "config", "gc.auto", "0")

    pkg_dir = repo / "src" / "demo_mod"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text("from .core import compute\n", encoding="utf-8")

    shas: list[str] = []
    for idx in range(num_commits):
        broken = idx >= culprit_index
        threshold_line = "    if value > 50:\n        return -value\n" if broken else ""
        if idx == culprit_index:
            (pkg_dir / "core.py").write_text(
                "def compute(value: int) -> int:\n"
                f"{threshold_line}"
                "    return value * 2\n",
                encoding="utf-8",
            )
        else:
            if idx == 0:
                (pkg_dir / "core.py").write_text(
                    "def compute(value: int) -> int:\n"
                    "    return value * 2\n",
                    encoding="utf-8",
                )
            (repo / "notes.txt").write_text(f"step={idx}\n", encoding="utf-8")
        _git(repo, "add", ".")
        env = dict(os.environ)
        env.update(
            {
                "GIT_AUTHOR_DATE": f"2026-11-01T00:{idx:02d}:00Z",
                "GIT_COMMITTER_DATE": f"2026-11-01T00:{idx:02d}:00Z",
            }
        )
        _git(repo, "commit", "-m", f"commit #{idx}", env=env)
        shas.append(_git(repo, "rev-parse", "HEAD"))

    if has_dirty_edit:
        (repo / "notes.txt").write_text("UNCOMMITTED_LOCAL_EDIT\n", encoding="utf-8")
    if has_untracked_file:
        (repo / "local_scratch.tmp").write_text("do not delete me\n", encoding="utf-8")

    return repo, shas


@settings(
    max_examples=5,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    data=st.integers(min_value=4, max_value=12).flatmap(
        lambda n: st.tuples(
            st.just(n),
            st.integers(min_value=1, max_value=n - 1),
            st.booleans(),
            st.booleans(),
        )
    )
)
def test_property_primary_repo_zero_mutation_across_arbitrary_histories(
    data: tuple[int, int, bool, bool],
) -> None:
    """Primary HEAD ref, HEAD^{tree} hash, and working tree must never change during a hunt."""
    num_commits, culprit_index, has_dirty_edit, has_untracked_file = data

    tmp_root = Path(tempfile.mkdtemp(prefix="gitnecro-prop-"))
    repro_file: Path | None = None
    try:
        repo, shas = _make_arbitrary_repo(
            tmp_root, num_commits, culprit_index, has_dirty_edit, has_untracked_file
        )
        expected_culprit = shas[culprit_index]

        # Capture exact primary repo state BEFORE hunt
        head_file_bytes_before = (repo / ".git" / "HEAD").read_bytes()
        head_sha_before = _git(repo, "rev-parse", "HEAD")
        head_tree_before = _git(repo, "rev-parse", "HEAD^{tree}")
        status_before = _git(repo, "status", "--porcelain=v1")
        wt_snapshot_before = _snapshot_working_tree(repo)

        repro_code = (
            "from demo_mod.core import compute\n\n"
            "def test_no_negative_compute():\n"
            "    assert compute(60) == 120\n"
        )
        repro_file = stage_repro_file(repro_code)

        async def _run_hunt() -> tuple[str | None, str]:
            spine = extract_first_parent_spine(repo, "HEAD", good_sha=shas[0])
            async with WorktreeSandbox(repo) as sandbox:
                bisect_res = await sandbox.run_bisect(
                    spine, repro_file, module_name="demo_mod.core"
                )
                revert_res = await sandbox.generate_revert_patch(expected_culprit)
                return (
                    bisect_res.culprit.sha if bisect_res.culprit else None,
                    revert_res.status,
                )

        found_culprit, revert_status = asyncio.run(_run_hunt())
        assert found_culprit == expected_culprit
        assert revert_status == "clean"

        # Verify primary repo state AFTER hunt is bit-for-bit identical
        assert (repo / ".git" / "HEAD").read_bytes() == head_file_bytes_before
        assert _git(repo, "rev-parse", "HEAD") == head_sha_before
        assert _git(repo, "rev-parse", "HEAD^{tree}") == head_tree_before
        assert _git(repo, "status", "--porcelain=v1") == status_before
        assert _snapshot_working_tree(repo) == wt_snapshot_before
    finally:
        if repro_file is not None and repro_file.parent.exists():
            shutil.rmtree(repro_file.parent, ignore_errors=True)
        shutil.rmtree(tmp_root, ignore_errors=True)


@settings(max_examples=10, deadline=None)
@given(
    message=st.text(
        alphabet=st.characters(whitelist_categories=("L", "N", "P", "Zs")),
        min_size=1,
        max_size=60,
    ).filter(lambda s: s.strip() != "")
)
def test_property_loose_zlib_commit_roundtrip_and_tamper_detection(message: str) -> None:
    """Any valid commit message decodes identically from raw zlib and rejects bit flips."""
    tmp_root = Path(tempfile.mkdtemp(prefix="gitnecro-zlib-prop-"))
    try:
        repo = tmp_root / "repo"
        repo.mkdir()
        _git(repo, "init", "-b", "main")
        _git(repo, "config", "user.name", "Zlib Prop")
        _git(repo, "config", "user.email", "zlib@gitnecro.local")
        (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
        _git(repo, "add", "app.py")
        _git(repo, "commit", "-m", message)
        head_sha = _git(repo, "rev-parse", "HEAD")

        raw = read_raw_object(repo, head_sha)
        assert raw.source == "loose"
        assert raw.obj_type == "commit"
        node = parse_commit(repo, head_sha)
        assert node.sha == head_sha
        assert node.subject == message.strip().splitlines()[0].strip()

        # Corrupt one byte in the loose zlib file and verify ObjectIntegrityError
        loose_path = repo / ".git" / "objects" / head_sha[:2] / head_sha[2:]
        os.chmod(loose_path, 0o644)
        data = bytearray(loose_path.read_bytes())
        data[-1] ^= 0xFF
        loose_path.write_bytes(bytes(data))

        try:
            read_raw_object(repo, head_sha)
            raise AssertionError("Expected ObjectIntegrityError on corrupted loose object")
        except ObjectIntegrityError:
            pass
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def test_haunted_40_commit_repo_zero_mutation_end_to_end() -> None:
    """Full 40-commit haunted repo hunt leaves HEAD^{tree}, HEAD ref, and tree untouched."""
    tmp_root = Path(tempfile.mkdtemp(prefix="gitnecro-haunted-prop-"))
    repro_file: Path | None = None
    try:
        info = create_haunted_repo(tmp_root / "haunted")
        head_sha_before = _git(info.repo_path, "rev-parse", "HEAD")
        head_tree_before = _git(info.repo_path, "rev-parse", "HEAD^{tree}")
        snapshot_before = _snapshot_working_tree(info.repo_path)

        repro_code = (
            "from shop_checkout.pricing import calculate_order_total\n\n"
            "def test_high_discount_not_negative():\n"
            "    total = calculate_order_total(10_000, discount_pct=60)\n"
            "    assert total == 4_000\n"
        )
        repro_file = stage_repro_file(repro_code)

        async def _run() -> tuple[str | None, int, str, bool]:
            spine = extract_first_parent_spine(info.repo_path, "HEAD", good_sha=info.good_sha)
            async with WorktreeSandbox(info.repo_path) as sandbox:
                bisect_res = await sandbox.run_bisect(
                    spine, repro_file, module_name="shop_checkout.pricing"
                )
                revert_res = await sandbox.generate_revert_patch(info.culprit_sha)
                return (
                    bisect_res.culprit.sha if bisect_res.culprit else None,
                    len(bisect_res.steps),
                    revert_res.status,
                    revert_res.applies_cleanly_to_primary,
                )

        culprit, num_steps, revert_status, clean_apply = asyncio.run(_run())
        assert culprit == info.culprit_sha
        assert num_steps <= 8  # O(log2 40) ~ 6 steps
        assert revert_status == "clean"
        assert clean_apply is True

        assert _git(info.repo_path, "rev-parse", "HEAD") == head_sha_before
        assert _git(info.repo_path, "rev-parse", "HEAD^{tree}") == head_tree_before
        assert _snapshot_working_tree(info.repo_path) == snapshot_before
    finally:
        if repro_file is not None and repro_file.parent.exists():
            shutil.rmtree(repro_file.parent, ignore_errors=True)
        shutil.rmtree(tmp_root, ignore_errors=True)
