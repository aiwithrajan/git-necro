"""Tests for src/git_necro/bisect_sandbox.py."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import venv

import pytest

from git_necro.bisect_sandbox import (
    BisectResult,
    BisectStep,
    EnvironmentResolutionError,
    EnvironmentSpec,
    RevertPatchResult,
    SandboxError,
    WorktreeSandbox,
    _assert_confined_worktree_path,
    apply_patch_to_workspace,
    map_pytest_exit_code,
    resolve_parent_environment,
    stage_repro_file,
    undo_patch_in_workspace,
)


@dataclass(frozen=True)
class FakeCommit:
    """Standalone CommitLike test double independent of dag_plumbing.CommitNode."""

    sha: str
    subject: str


def _git(repo: Path, *args: str) -> str:
    """Run git in test setup (shell=False) and return stripped stdout."""
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        shell=False,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.name", "GitNecro Test")
    _git(repo, "config", "user.email", "test@gitnecro.local")


def _commit_files(repo: Path, files: dict[str, str], message: str) -> FakeCommit:
    for rel_path, content in files.items():
        target = repo / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", message)
    sha = _git(repo, "rev-parse", "HEAD")
    return FakeCommit(sha=sha, subject=message)


def _cleanup_repro(repro_file: Path) -> None:
    shutil.rmtree(repro_file.parent, ignore_errors=True)


def test_confined_worktree_path_guard(tmp_path: Path) -> None:
    """Worktree path guard confines paths strictly under /tmp/gitnecro-wt-*."""
    valid = Path("/tmp/gitnecro-wt-test123")
    resolved = _assert_confined_worktree_path(valid)
    assert resolved.name == "gitnecro-wt-test123"
    assert resolved.parent == Path(os.path.realpath("/tmp"))

    repo = tmp_path / "primary_repo"
    repo.mkdir()

    invalid_candidates = [
        Path(""),
        Path("/tmp"),
        Path("/private/tmp"),
        Path("/"),
        Path("/tmp/not-gitnecro-123"),
        Path("/tmp/nested/gitnecro-wt-123"),
        Path("/tmp/gitnecro-wt-123/../../etc/passwd"),
        repo / "gitnecro-wt-123",
        tmp_path / "gitnecro-wt-123",
    ]
    for bad in invalid_candidates:
        with pytest.raises(SandboxError):
            _assert_confined_worktree_path(bad, primary_repo=repo)

    # Symlink worktree entry pointing into primary repo or /tmp must be rejected.
    symlink_wt = Path(tempfile.mkdtemp(prefix="gitnecro-test-sym-", dir="/tmp"))
    try:
        link_path = Path("/tmp/gitnecro-wt-symlink-guard-test")
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        link_path.symlink_to(repo)
        try:
            with pytest.raises(SandboxError):
                _assert_confined_worktree_path(link_path, primary_repo=repo)
        finally:
            link_path.unlink(missing_ok=True)
    finally:
        shutil.rmtree(symlink_wt, ignore_errors=True)

    # Overlapping primary_repo directly inside /tmp must also be rejected.
    with pytest.raises(SandboxError):
        _assert_confined_worktree_path(Path("/tmp/gitnecro-wt-same"), primary_repo=Path("/tmp/gitnecro-wt-same"))


def test_resolve_parent_environment_and_errors(tmp_path: Path) -> None:
    """Resolve sys.executable or repo .venv and raise actionable errors on failure."""
    repo_no_venv = tmp_path / "repo_no_venv"
    repo_no_venv.mkdir()

    spec = resolve_parent_environment(repo_no_venv)
    assert spec.python_executable == Path(sys.executable)
    assert len(spec.site_packages) >= 1

    # Repo with usable .venv/bin/python should prefer .venv/bin/python.
    repo_with_venv = tmp_path / "repo_with_venv"
    venv_bin = repo_with_venv / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").symlink_to(Path(sys.executable))
    venv_spec = resolve_parent_environment(repo_with_venv)
    assert venv_spec.python_executable == venv_bin / "python"

    # Unusable .venv/bin/python falls back cleanly to sys.executable.
    repo_broken_venv = tmp_path / "repo_broken_venv"
    broken_bin = repo_broken_venv / ".venv" / "bin"
    broken_bin.mkdir(parents=True)
    broken_py = broken_bin / "python"
    broken_py.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    broken_py.chmod(0o755)
    fallback_spec = resolve_parent_environment(repo_broken_venv)
    assert fallback_spec.python_executable == Path(sys.executable)

    # Explicit invalid interpreter raises EnvironmentResolutionError.
    with pytest.raises(EnvironmentResolutionError, match="does not exist"):
        resolve_parent_environment(repo_no_venv, python_executable=tmp_path / "missing_python")

    non_exec = tmp_path / "not_executable"
    non_exec.write_text("echo hi", encoding="utf-8")
    non_exec.chmod(0o644)
    with pytest.raises(EnvironmentResolutionError, match="execute permission"):
        resolve_parent_environment(repo_no_venv, python_executable=non_exec)

    with pytest.raises(EnvironmentResolutionError, match="exited with code"):
        resolve_parent_environment(repo_no_venv, python_executable=broken_py)


def test_map_pytest_exit_code() -> None:
    """Exit code mapping matches FR-4.4: 0->GOOD, 1->BAD, 2|5->SKIP."""
    assert map_pytest_exit_code(0) == "GOOD"
    assert map_pytest_exit_code(1) == "BAD"
    assert map_pytest_exit_code(2) == "SKIP"
    assert map_pytest_exit_code(5) == "SKIP"


@pytest.mark.asyncio
async def test_pythonpath_precedence_over_editable_install(tmp_path: Path) -> None:
    """Worktree <wt> and <wt>/src precede editable installs in parent site-packages."""
    repo = tmp_path / "editable_repo"
    _init_repo(repo)
    good_commit = _commit_files(
        repo,
        {
            "pyproject.toml": '[project]\nname = "demo_pkg"\nversion = "0.1.0"\n',
            "src/demo_pkg/__init__.py": "",
            "src/demo_pkg/pricing.py": (
                "def compute_total(price: int, discount_pct: int) -> int:\n"
                "    return max(0, price - (price * discount_pct // 100))\n"
            ),
        },
        "good baseline",
    )
    bad_commit = _commit_files(
        repo,
        {
            "src/demo_pkg/pricing.py": (
                "def compute_total(price: int, discount_pct: int) -> int:\n"
                "    return price - (price * discount_pct)\n"
            ),
        },
        "introduce discount bug at HEAD",
    )

    # Simulate an editable install .pth pointing to primary_repo/src AND a direct package copy
    # in parent site-packages that would return BAD if PYTHONPATH precedence failed.
    fake_site = tmp_path / "fake_site_packages"
    fake_site.mkdir()
    (fake_site / "_editable_demo_pkg.pth").write_text(str(repo / "src") + "\n", encoding="utf-8")
    (fake_site / "demo_pkg").mkdir()
    (fake_site / "demo_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (fake_site / "demo_pkg" / "pricing.py").write_text(
        "def compute_total(price: int, discount_pct: int) -> int:\n"
        "    return -9999\n",
        encoding="utf-8",
    )
    (fake_site / "site_only_pkg.py").write_text("VALUE = 42\n", encoding="utf-8")

    base_env = resolve_parent_environment(repo)
    env_spec = EnvironmentSpec(
        python_executable=base_env.python_executable,
        site_packages=(fake_site, *base_env.site_packages),
    )

    repro_file = stage_repro_file(
        "import os\n"
        "import pathlib\n"
        "import demo_pkg.pricing as pricing\n\n"
        "def test_pricing_non_negative():\n"
        "    wt_cwd = pathlib.Path(os.path.realpath(os.getcwd()))\n"
        "    mod_file = pathlib.Path(os.path.realpath(pricing.__file__))\n"
        "    assert mod_file.is_relative_to(wt_cwd)\n"
        "    assert pricing.compute_total(100, 60) == 40\n"
    )
    try:
        async with WorktreeSandbox(repo, env_spec=env_spec) as sandbox:
            assert sandbox.worktree_path is not None
            pp_parts = sandbox.build_subprocess_env({"PYTHONPATH": "/should/be/last"})["PYTHONPATH"].split(
                os.pathsep
            )
            wt_real = str(Path(os.path.realpath(sandbox.worktree_path)))
            assert pp_parts[0] == wt_real
            assert pp_parts[1] == str(Path(wt_real) / "src")
            assert pp_parts.index(str(fake_site)) > 1
            assert pp_parts[-1] == "/should/be/last"

            good_res = await sandbox.evaluate_commit(
                good_commit.sha, repro_file, module_name="demo_pkg.pricing"
            )
            assert good_res.verdict == "GOOD"
            assert good_res.exit_code == 0

            bad_res = await sandbox.evaluate_commit(
                bad_commit.sha, repro_file, module_name="demo_pkg.pricing"
            )
            assert bad_res.verdict == "BAD"
            assert bad_res.exit_code == 1

            # Isolation violation: module resolves outside <wt> (into fake_site) -> SandboxError.
            with pytest.raises(SandboxError, match="isolation violated"):
                await sandbox.evaluate_commit(
                    good_commit.sha, repro_file, module_name="site_only_pkg"
                )
    finally:
        _cleanup_repro(repro_file)

    # Real venv .pth editable install leak check even when module_name=None:
    # if HEAD adds a top-level module in primary_repo/src missing at good_commit,
    # Python falling back to .pth -> primary_repo/src triggers SandboxError.
    head_only_commit = _commit_files(
        repo,
        {"src/head_only_mod.py": "FLAG = True\n"},
        "add head_only_mod",
    )
    parent_venv = tmp_path / "parent_venv"
    venv.create(parent_venv, symlinks=True, with_pip=False)
    venv_site = (
        parent_venv
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    (venv_site / "_editable_demo.pth").write_text(str(repo / "src") + "\n", encoding="utf-8")
    venv_env = EnvironmentSpec(
        python_executable=parent_venv / "bin" / "python",
        site_packages=(venv_site, *base_env.site_packages),
    )
    leak_repro = stage_repro_file(
        "import head_only_mod\n"
        "def test_leak():\n"
        "    assert head_only_mod.FLAG\n",
        "test_leak.py",
    )
    try:
        async with WorktreeSandbox(repo, env_spec=venv_env) as venv_sandbox:
            assert (
                await venv_sandbox.evaluate_commit(head_only_commit.sha, leak_repro, module_name=None)
            ).verdict == "GOOD"
            with pytest.raises(SandboxError, match="isolation violated"):
                await venv_sandbox.evaluate_commit(good_commit.sha, leak_repro, module_name=None)
    finally:
        _cleanup_repro(leak_repro)


@pytest.mark.asyncio
async def test_evaluate_commit_exit_codes_and_repro_safety(tmp_path: Path) -> None:
    """Verify 2/5/timeout map to SKIP and repro inside <wt> is rejected."""
    repo = tmp_path / "exit_code_repo"
    _init_repo(repo)
    head = _commit_files(repo, {"app.py": "VAL = 1\n"}, "initial")

    empty_repro = stage_repro_file("# no tests collected\n", "test_empty.py")
    syntax_repro = stage_repro_file("def broken(:\n", "test_syntax.py")
    slow_repro = stage_repro_file(
        "import time\ndef test_slow():\n    time.sleep(5.0)\n",
        "test_slow.py",
    )
    ok_repro = stage_repro_file(
        "import app\ndef test_ok():\n    assert app.VAL == 1\n",
        "test_ok.py",
    )
    try:
        async with WorktreeSandbox(repo) as sandbox:
            assert sandbox.worktree_path is not None

            res_no_tests = await sandbox.evaluate_commit(head.sha, empty_repro)
            assert res_no_tests.verdict == "SKIP"
            assert res_no_tests.exit_code == 5

            res_syntax = await sandbox.evaluate_commit(head.sha, syntax_repro)
            assert res_syntax.verdict == "SKIP"
            assert res_syntax.exit_code == 2

            res_timeout = await sandbox.evaluate_commit(head.sha, slow_repro, timeout=0.25)
            assert res_timeout.verdict == "SKIP"
            assert res_timeout.exit_code == -1
            assert "timed out" in res_timeout.stderr.lower()

            # Repro staged externally survives `git clean -fdx` across multiple evals.
            res_ok = await sandbox.evaluate_commit(head.sha, ok_repro)
            assert res_ok.verdict == "GOOD"
            assert ok_repro.exists()

            # Repro staged inside <wt> must be rejected before `git clean -fdx` deletes it.
            inside_wt = sandbox.worktree_path / "test_inside.py"
            inside_wt.write_text("def test_x(): assert True\n", encoding="utf-8")
            with pytest.raises(SandboxError, match="must live outside worktree"):
                await sandbox.evaluate_commit(head.sha, inside_wt)
    finally:
        for f in (empty_repro, syntax_repro, slow_repro, ok_repro):
            _cleanup_repro(f)


@pytest.mark.asyncio
async def test_run_bisect_convergence_and_skip_probing(tmp_path: Path) -> None:
    """Binary search converges in O(log N) and handles SKIP commits by probing."""
    # Case 1: 15-commit repo where commit #6 (index 6) introduces regression.
    repo = tmp_path / "bisect_repo"
    _init_repo(repo)
    spine: list[FakeCommit] = []
    for i in range(15):
        val = -1 if i >= 6 else 10
        spine.append(
            _commit_files(
                repo,
                {
                    "src/pkg/__init__.py": "",
                    "src/pkg/mod.py": f"RESULT = {val}\n",
                    "CHANGELOG.txt": f"step {i}\n",
                },
                f"commit #{i}",
            )
        )

    repro = stage_repro_file(
        "import pkg.mod\ndef test_ok():\n    assert pkg.mod.RESULT > 0\n"
    )
    try:
        streamed_sync: list[BisectStep] = []
        streamed_async: list[BisectStep] = []

        async def _async_cb(step: BisectStep) -> None:
            streamed_async.append(step)

        async with WorktreeSandbox(repo) as sandbox:
            res = await sandbox.run_bisect(
                spine,
                repro,
                module_name="pkg.mod",
                on_step=lambda s: streamed_sync.append(s),
            )
            assert res.culprit == spine[6]
            assert res.inconclusive_reason is None
            assert len(res.steps) <= math.ceil(math.log2(len(spine))) + 2
            assert streamed_sync == list(res.steps)
            assert [s.step_index for s in res.steps] == list(range(1, len(res.steps) + 1))
            assert res.steps[-1].remaining_count == 1

            # Verify async callback + empty spine + all-GOOD spine
            empty_res = await sandbox.run_bisect([], repro)
            assert empty_res.culprit is None
            assert empty_res.inconclusive_reason is not None

            good_only = spine[:5]
            good_res = await sandbox.run_bisect(
                good_only, repro, module_name="pkg.mod", on_step=_async_cb
            )
            assert good_res.culprit is None
            assert good_res.inconclusive_reason is not None
            assert streamed_async == list(good_res.steps)
    finally:
        _cleanup_repro(repro)

    # Case 2: SKIP handling — commit #4 (initial mid=(0+9)//2=4) has a syntax error (SKIP),
    # commits 0..3 and 5 are GOOD, commits 6..9 are BAD -> must probe around SKIP and find #6.
    skip_repo = tmp_path / "skip_repo"
    _init_repo(skip_repo)
    skip_spine: list[FakeCommit] = []
    for i in range(10):
        if i == 4:
            code = "def broken_syntax(:\n"
        elif i >= 6:
            code = "VALUE = -5\n"
        else:
            code = "VALUE = 5\n"
        skip_spine.append(
            _commit_files(skip_repo, {"mod.py": code, "CHANGELOG.txt": f"step {i}\n"}, f"step {i}")
        )

    skip_repro = stage_repro_file(
        "import mod\ndef test_val():\n    assert mod.VALUE > 0\n"
    )
    try:
        async with WorktreeSandbox(skip_repo) as sandbox:
            skip_res: BisectResult = await sandbox.run_bisect(
                skip_spine, skip_repro, module_name="mod"
            )
            assert skip_res.culprit == skip_spine[6]
            assert skip_res.inconclusive_reason is None
            assert any(step.verdict == "SKIP" and step.sha == skip_spine[4].sha for step in skip_res.steps)

            # All-SKIP spine yields inconclusive BisectResult.
            all_skip_res = await sandbox.run_bisect(
                [skip_spine[4]], skip_repro, module_name="mod"
            )
            assert all_skip_res.culprit is None
            assert all_skip_res.inconclusive_reason is not None
    finally:
        _cleanup_repro(skip_repro)

    # Case 3: Ambiguous boundary where SKIP sits right before first BAD commit.
    ambig_repo = tmp_path / "ambig_repo"
    _init_repo(ambig_repo)
    ambig_spine = [
        _commit_files(ambig_repo, {"mod.py": "VALUE = 1\n"}, "good 0"),
        _commit_files(ambig_repo, {"mod.py": "def broken(:\n"}, "skip 1"),
        _commit_files(ambig_repo, {"mod.py": "VALUE = -1\n"}, "bad 2"),
    ]
    ambig_repro = stage_repro_file("import mod\ndef test_val():\n    assert mod.VALUE > 0\n")
    try:
        async with WorktreeSandbox(ambig_repo) as sandbox:
            ambig_res = await sandbox.run_bisect(ambig_spine, ambig_repro, module_name="mod")
            assert ambig_res.culprit is None
            assert ambig_res.inconclusive_reason is not None
            assert "skipped" in ambig_res.inconclusive_reason.lower()
    finally:
        _cleanup_repro(ambig_repro)


@pytest.mark.asyncio
async def test_revert_patch_clean_conflict_apply_and_undo(tmp_path: Path) -> None:
    """Verify clean revert diff, [P] Apply / [U] Undo, and conflict handling."""
    # Clean revert + [P] Apply / [U] Undo
    repo = tmp_path / "revert_clean_repo"
    _init_repo(repo)
    _commit_files(
        repo,
        {
            "pricing.py": "def total(price: int) -> int:\n    return price\n",
            "notes.txt": "initial\n",
        },
        "good baseline",
    )
    culprit = _commit_files(
        repo,
        {"pricing.py": "def total(price: int) -> int:\n    return -price\n"},
        "culprit breaks pricing",
    )
    _commit_files(repo, {"notes.txt": "cosmetic update\n"}, "unrelated commit")

    original_head = _git(repo, "rev-parse", "HEAD")
    original_tree = _git(repo, "rev-parse", "HEAD^{tree}")

    async with WorktreeSandbox(repo) as sandbox:
        patch: RevertPatchResult = await sandbox.generate_revert_patch(culprit.sha)
        assert patch.status == "clean"
        assert patch.message == "clean revert patch generated"
        assert patch.applies_cleanly_to_primary is True
        assert "-    return -price" in patch.diff
        assert "+    return price" in patch.diff

        # Primary repo must remain untouched by generate_revert_patch.
        assert _git(repo, "status", "--porcelain") == ""
        assert _git(repo, "rev-parse", "HEAD") == original_head
        assert _git(repo, "rev-parse", "HEAD^{tree}") == original_tree

        # [P] Apply patch to workspace
        applied, apply_msg = await apply_patch_to_workspace(repo, patch.diff)
        assert applied is True, apply_msg
        assert "return price" in (repo / "pricing.py").read_text(encoding="utf-8")

        # [U] Undo patch in workspace
        undone, undo_msg = await undo_patch_in_workspace(repo, patch.diff)
        assert undone is True, undo_msg
        assert "return -price" in (repo / "pricing.py").read_text(encoding="utf-8")
        assert _git(repo, "status", "--porcelain") == ""

        # Dirty uncommitted edit on primary workspace detects non-clean primary application.
        (repo / "pricing.py").write_text("def total(price: int) -> int:\n    return 0\n", encoding="utf-8")
        dirty_patch = await sandbox.generate_revert_patch(culprit.sha)
        assert dirty_patch.status == "clean"
        assert dirty_patch.applies_cleanly_to_primary is False
        _git(repo, "checkout", "--", "pricing.py")

    # Conflict revert case: later commit edits the exact same line as culprit.
    conflict_repo = tmp_path / "revert_conflict_repo"
    _init_repo(conflict_repo)
    _commit_files(conflict_repo, {"app.py": "x = 1\n"}, "init")
    conflict_culprit = _commit_files(conflict_repo, {"app.py": "x = 2\n"}, "culprit edit")
    _commit_files(conflict_repo, {"app.py": "x = 3\n"}, "overlapping edit on same line")

    async with WorktreeSandbox(conflict_repo) as sandbox:
        conflict_res = await sandbox.generate_revert_patch(conflict_culprit.sha)
        assert conflict_res.status == "conflict"
        assert conflict_res.diff == ""
        assert conflict_res.message == "manual revert needed"
        assert conflict_res.applies_cleanly_to_primary is False
        assert _git(conflict_repo, "status", "--porcelain") == ""


@pytest.mark.asyncio
async def test_cleanup_removes_worktree_preserves_primary_and_restores_sigint(tmp_path: Path) -> None:
    """Cleanup removes /tmp/gitnecro-wt-* even on error, preserves primary repo, restores SIGINT."""
    repo = tmp_path / "cleanup_repo"
    _init_repo(repo)
    c0 = _commit_files(repo, {"mod.py": "OK = True\n"}, "c0")
    c1 = _commit_files(repo, {"mod.py": "OK = False\n"}, "c1")

    head_before = _git(repo, "rev-parse", "HEAD")
    tree_before = _git(repo, "rev-parse", "HEAD^{tree}")
    prior_handler = signal.getsignal(signal.SIGINT)
    sentinel_handler = lambda s, f: None  # noqa: E731
    signal.signal(signal.SIGINT, sentinel_handler)

    observed_wt: Path | None = None
    try:
        with pytest.raises(RuntimeError, match="boom"):
            async with WorktreeSandbox(repo) as sandbox:
                observed_wt = sandbox.worktree_path
                assert observed_wt is not None
                assert observed_wt.exists()
                assert Path(os.path.realpath(observed_wt)).name.startswith("gitnecro-wt-")
                assert Path(os.path.realpath(observed_wt)).parent == Path(os.path.realpath("/tmp"))
                # Signal handler is wrapped while active, then restored on cleanup.
                assert signal.getsignal(signal.SIGINT) is not sentinel_handler
                raise RuntimeError("boom")

        assert observed_wt is not None
        assert not observed_wt.exists()
        assert not Path(os.path.realpath(observed_wt)).exists()
        assert signal.getsignal(signal.SIGINT) is sentinel_handler

        # Only the primary worktree should remain listed.
        wt_list = _git(repo, "worktree", "list")
        assert "gitnecro-wt-" not in wt_list
        assert _git(repo, "rev-parse", "HEAD") == head_before
        assert _git(repo, "rev-parse", "HEAD^{tree}") == tree_before
        assert _git(repo, "status", "--porcelain") == ""

        # Synchronous atexit/SIGINT cleanup path removes worktree cleanly too.
        sb2 = WorktreeSandbox(repo)
        wt2 = await sb2.setup()
        assert wt2.exists()
        sb2._cleanup_sync()
        sb2._restore_sigint_handler()
        sb2._unregister_atexit()
        assert not wt2.exists()
        assert not Path(os.path.realpath(wt2)).exists()
        assert signal.getsignal(signal.SIGINT) is sentinel_handler
        assert c0.sha != c1.sha
    finally:
        signal.signal(signal.SIGINT, prior_handler)
