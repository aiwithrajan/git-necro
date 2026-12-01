"""5-screen Textual TUI and CLI entrypoint for GitNecro.

Screens:
1. IntakeScreen: repo metadata, raw zlib loose object count, SHA-1 badge, symptom prompt
2. SanityGateScreen: syntax-highlighted pytest code, Two-Point & 3x HEAD determinism checks, budget meter
3. LiveBisectScreen: live-streaming DataTable of bisection steps & shrinking candidate range
4. VerdictScreen: culprit SHA, author/timestamp, highlighted diff hunk, Archaeologist summary
5. PatchModalScreen: deterministic revert patch preview with [P] Apply and [U] Undo
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Any, Protocol
import uuid

# Must be set before importing pydantic_ai / agents so no stdout banner corrupts Textual TUI.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from rich.console import Console, Group
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen, Screen
from textual.widgets import Button, DataTable, Footer, Header, Input, Label, Static

from git_necro import dag_plumbing
from git_necro.agents import (
    CulpritVerdict,
    ForensicAgents,
    GateCheckResult,
    LLMBudgetTracker,
    ReproducerSynthesis,
    run_validated_repro_synthesis,
)

DEFAULT_DEMO_SYMPTOM = "Order total turns negative when discount_pct > 50 during checkout"


@dataclass
class RepoIntakeSnapshot:
    """Initial deterministic metadata extracted from raw .git/objects."""

    repo_path: Path
    head_sha: str
    good_sha: str
    loose_object_count: int
    spine_commits: list[Any]
    integrity_verified: bool = True
    object_format: str = "sha1"


@dataclass
class PatchResultInfo:
    """Normalized revert patch status and unified diff."""

    patch_diff: str
    is_clean: bool
    applies_cleanly: bool
    status_note: str


@dataclass
class BisectStepView:
    """Normalized view of a single bisection step for TUI and CLI rendering."""

    step_index: int
    sha: str
    subject: str
    status: str
    elapsed_seconds: float
    low: int
    high: int
    remaining: int


@dataclass
class ForensicSessionState:
    """Shared mutable state across all 5 Textual screens and headless CLI."""

    repo_path: Path
    offline: bool = False
    model_name: str | None = None
    bug_symptom: str = ""
    requested_good_sha: str | None = None
    good_sha: str = ""
    head_sha: str = ""
    loose_object_count: int = 0
    integrity_verified: bool = False
    spine_commits: list[Any] = field(default_factory=list)
    budget: LLMBudgetTracker = field(default_factory=LLMBudgetTracker)
    agents: ForensicAgents | None = None
    repro_dir: Path | None = None
    repro_file: Path | None = None
    synthesis: ReproducerSynthesis | None = None
    gate_result: GateCheckResult | None = None
    gate_live_events: list[str] = field(default_factory=list)
    retry_used: bool = False
    bisect_steps: list[BisectStepView] = field(default_factory=list)
    culprit_sha: str = ""
    culprit_commit: Any | None = None
    culprit_diff: str = ""
    culprit_verdict: CulpritVerdict | None = None
    revert_patch: PatchResultInfo | None = None
    patch_applied: bool = False
    patch_status_message: str = ""
    error_message: str | None = None


class ForensicBackend(Protocol):
    """Backend protocol decoupling TUI screens from git/worktree execution for testing."""

    async def inspect_repo(self, repo_path: Path, good_sha: str | None = None) -> RepoIntakeSnapshot: ...

    async def open_session(self, session: ForensicSessionState) -> None: ...

    async def close_session(self, session: ForensicSessionState) -> None: ...

    async def run_sanity_gate(
        self,
        session: ForensicSessionState,
        on_gate_event: Callable[[str, dict[str, Any]], Awaitable[None] | None] | None = None,
    ) -> tuple[ReproducerSynthesis, Path, GateCheckResult]: ...

    async def run_bisect(
        self,
        session: ForensicSessionState,
        on_step: Callable[[BisectStepView], Awaitable[None] | None] | None = None,
    ) -> str: ...

    async def explain_and_prepare_patch(
        self,
        session: ForensicSessionState,
    ) -> tuple[Any, str, CulpritVerdict, PatchResultInfo]: ...

    async def apply_patch(self, repo_path: Path, patch_diff: str) -> str: ...

    async def undo_patch(self, repo_path: Path, patch_diff: str) -> str: ...


async def _run_git_readonly(repo_path: Path, *args: str) -> str:
    """Execute a read-only git command with shell=False and return stdout."""
    proc = await asyncio.create_subprocess_exec(
        "git",
        "-C",
        str(repo_path),
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_bytes, stderr_bytes = await proc.communicate()
    if proc.returncode != 0:
        err = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed ({proc.returncode}): {err}")
    return stdout_bytes.decode("utf-8", errors="replace")


def _normalize_bisect_step(raw: Any, default_idx: int, total_commits: int) -> BisectStepView:
    """Normalize a BisectStep dataclass/dict into BisectStepView."""
    if isinstance(raw, BisectStepView):
        return raw
    if isinstance(raw, dict):
        sha = str(raw.get("sha") or "")
        low = int(raw.get("remaining_low", raw.get("low", 0)))
        high = int(raw.get("remaining_high", raw.get("high", max(0, total_commits - 1))))
        remaining = int(raw.get("remaining_count", raw.get("remaining", max(0, high - low + 1))))
        return BisectStepView(
            step_index=int(raw.get("step_index") or raw.get("step") or default_idx),
            sha=sha,
            subject=str(raw.get("subject") or ""),
            status=str(raw.get("verdict") or raw.get("status") or "SKIP").upper(),
            elapsed_seconds=float(raw.get("elapsed_seconds") or raw.get("elapsed") or 0.0),
            low=low,
            high=high,
            remaining=remaining,
        )
    commit_obj = getattr(raw, "commit", None)
    sha = str(getattr(raw, "sha", None) or getattr(commit_obj, "sha", "") or "")
    subject = str(getattr(raw, "subject", None) or getattr(commit_obj, "subject", "") or "")
    status = str(getattr(raw, "verdict", None) or getattr(raw, "status", "SKIP")).upper()
    elapsed = getattr(raw, "elapsed_seconds", None)
    if elapsed is None:
        elapsed = getattr(raw, "elapsed", 0.0)
    low = int(
        getattr(raw, "remaining_low", getattr(raw, "low", getattr(raw, "low_idx", 0)))
    )
    high = int(
        getattr(
            raw,
            "remaining_high",
            getattr(raw, "high", getattr(raw, "high_idx", max(0, total_commits - 1))),
        )
    )
    remaining = getattr(raw, "remaining_count", None)
    if remaining is None:
        remaining = getattr(raw, "remaining", max(0, high - low + 1))
    step_num = int(getattr(raw, "step_index", None) or getattr(raw, "step", None) or default_idx)
    return BisectStepView(
        step_index=step_num,
        sha=sha,
        subject=subject,
        status=status,
        elapsed_seconds=float(elapsed or 0.0),
        low=low,
        high=high,
        remaining=int(remaining),
    )


def _normalize_patch_result(raw: Any) -> PatchResultInfo:
    """Normalize RevertPatchResult/dict/str returned by bisect_sandbox.generate_revert_patch."""
    if isinstance(raw, PatchResultInfo):
        return raw
    if isinstance(raw, str):
        is_conflict = "manual revert needed" in raw.lower() or not raw.strip()
        return PatchResultInfo(
            patch_diff=raw,
            is_clean=not is_conflict,
            applies_cleanly=not is_conflict,
            status_note="manual revert needed" if is_conflict else "Clean revert patch generated",
        )
    if isinstance(raw, dict):
        diff = str(raw.get("patch_diff") or raw.get("diff") or raw.get("patch") or "")
        status_str = str(raw.get("status") or "").lower()
        is_clean = bool(
            raw.get(
                "is_clean",
                status_str != "conflict" and "manual revert needed" not in diff.lower() and bool(diff.strip()),
            )
        )
        applies_cleanly = bool(raw.get("applies_cleanly_to_primary", raw.get("applies_cleanly", is_clean)))
        note = str(raw.get("status_note") or raw.get("message") or raw.get("conflict_reason") or "")
        return PatchResultInfo(
            patch_diff=diff,
            is_clean=is_clean,
            applies_cleanly=applies_cleanly,
            status_note=note or ("Clean revert patch" if is_clean else "manual revert needed"),
        )
    diff = str(
        getattr(raw, "patch_diff", None)
        or getattr(raw, "diff", None)
        or getattr(raw, "patch", "")
    )
    status_val = str(getattr(raw, "status", "")).lower()
    has_conflict = (
        status_val == "conflict"
        or bool(getattr(raw, "conflict", False))
        or "manual revert needed" in diff.lower()
        or not diff.strip()
    )
    is_clean = bool(getattr(raw, "is_clean", not has_conflict))
    applies_cleanly = bool(
        getattr(raw, "applies_cleanly_to_primary", getattr(raw, "applies_cleanly", is_clean))
    )
    note = str(
        getattr(raw, "message", None)
        or getattr(raw, "conflict_reason", None)
        or getattr(raw, "status_note", "")
        or ("Clean revert patch" if is_clean else "manual revert needed")
    )
    return PatchResultInfo(
        patch_diff=diff,
        is_clean=is_clean,
        applies_cleanly=applies_cleanly,
        status_note=note,
    )


class RealForensicBackend:
    """Production backend wired to dag_plumbing, bisect_sandbox, and ForensicAgents."""

    def __init__(self) -> None:
        self._sandbox: Any | None = None
        self._sandbox_cm: Any | None = None
        self._repro_dir: Path | None = None

    async def inspect_repo(self, repo_path: Path, good_sha: str | None = None) -> RepoIntakeSnapshot:
        """Read raw .git/objects metadata via dag_plumbing without mutating the repo."""
        repo_path = Path(repo_path).resolve()
        obj_format = dag_plumbing.check_object_format(repo_path)
        loose_count = dag_plumbing.count_loose_objects(repo_path)
        head_sha = dag_plumbing.resolve_ref(repo_path, "HEAD")
        resolved_good = (
            dag_plumbing.resolve_ref(repo_path, good_sha) if good_sha else None
        )
        spine = dag_plumbing.extract_first_parent_spine(
            repo_path,
            head_ref="HEAD",
            good_sha=resolved_good,
        )
        if not spine:
            raise ValueError(f"No commits found along first-parent spine for {repo_path}")

        # Verify SHA-1 raw object decoding on HEAD and baseline good commit.
        dag_plumbing.parse_commit(repo_path, head_sha)
        dag_plumbing.parse_commit(repo_path, spine[0].sha)

        return RepoIntakeSnapshot(
            repo_path=repo_path,
            head_sha=head_sha,
            good_sha=spine[0].sha,
            loose_object_count=loose_count,
            spine_commits=spine,
            integrity_verified=True,
            object_format=obj_format,
        )

    async def open_session(self, session: ForensicSessionState) -> None:
        """Create the single ephemeral worktree sandbox and external repro directory."""
        from git_necro import bisect_sandbox

        if self._repro_dir is None:
            self._repro_dir = Path(tempfile.mkdtemp(prefix="gitnecro-repro-"))
            session.repro_dir = self._repro_dir

        if self._sandbox is None:
            sandbox_cls = bisect_sandbox.WorktreeSandbox
            sig = inspect.signature(sandbox_cls)
            kwargs: dict[str, Any] = {}
            if "repo_path" in sig.parameters:
                sandbox = sandbox_cls(repo_path=session.repo_path, **kwargs)
            else:
                sandbox = sandbox_cls(session.repo_path)

            if hasattr(sandbox, "__aenter__"):
                self._sandbox_cm = sandbox
                self._sandbox = await sandbox.__aenter__()
            elif hasattr(sandbox, "__enter__"):
                self._sandbox_cm = sandbox
                self._sandbox = sandbox.__enter__()
            else:
                if hasattr(sandbox, "setup") and callable(sandbox.setup):
                    res = sandbox.setup()
                    if inspect.isawaitable(res):
                        await res
                self._sandbox = sandbox

        if session.agents is None:
            session.agents = ForensicAgents(
                offline=session.offline,
                model_name=session.model_name,
                budget=session.budget,
            )
            session.offline = session.agents.offline

    async def close_session(self, session: ForensicSessionState) -> None:
        """Clean up ephemeral /tmp/gitnecro-wt-* worktree and external repro directory."""
        try:
            if self._sandbox_cm is not None:
                if hasattr(self._sandbox_cm, "__aexit__"):
                    await self._sandbox_cm.__aexit__(None, None, None)
                elif hasattr(self._sandbox_cm, "__exit__"):
                    self._sandbox_cm.__exit__(None, None, None)
            elif self._sandbox is not None:
                cleanup_fn = getattr(self._sandbox, "cleanup", None) or getattr(self._sandbox, "close", None)
                if callable(cleanup_fn):
                    res = cleanup_fn()
                    if inspect.isawaitable(res):
                        await res
        finally:
            self._sandbox = None
            self._sandbox_cm = None
            if self._repro_dir is not None and self._repro_dir.exists():
                shutil.rmtree(self._repro_dir, ignore_errors=True)
            self._repro_dir = None

    async def _collect_head_context(self, repo_path: Path, max_chars: int = 24000) -> str:
        """Read Python source snippets at HEAD via read-only git show (never mutating workspace)."""
        try:
            tree_list = await _run_git_readonly(repo_path, "ls-tree", "-r", "--name-only", "HEAD")
        except Exception:
            return ""

        files = [
            line.strip()
            for line in tree_list.splitlines()
            if line.strip().endswith(".py") or line.strip() == "pyproject.toml"
        ]
        snippets: list[str] = []
        total_len = 0
        for rel_path in files:
            if rel_path.startswith("tests/"):
                continue
            try:
                content = await _run_git_readonly(repo_path, "show", f"HEAD:{rel_path}")
            except Exception:
                continue
            chunk = f"--- {rel_path} ---\n{content[:6000]}\n"
            if total_len + len(chunk) > max_chars:
                break
            snippets.append(chunk)
            total_len += len(chunk)
        return "\n".join(snippets)

    async def run_sanity_gate(
        self,
        session: ForensicSessionState,
        on_gate_event: Callable[[str, dict[str, Any]], Awaitable[None] | None] | None = None,
    ) -> tuple[ReproducerSynthesis, Path, GateCheckResult]:
        """Synthesize test_repro_necro.py externally and run Two-Point + 3x Determinism Gate."""
        await self.open_session(session)
        assert self._sandbox is not None
        assert session.agents is not None
        assert session.repro_dir is not None

        repo_context = await self._collect_head_context(session.repo_path)
        synthesis, repro_file, gate_result = await run_validated_repro_synthesis(
            self._sandbox,
            head_sha=session.head_sha,
            good_sha=session.good_sha,
            bug_symptom=session.bug_symptom,
            repo_context=repo_context,
            agents=session.agents,
            repro_dir=session.repro_dir,
            on_gate_event=on_gate_event,
        )
        session.synthesis = synthesis
        session.repro_file = repro_file
        session.gate_result = gate_result
        session.retry_used = gate_result.retry_used
        return synthesis, repro_file, gate_result

    async def run_bisect(
        self,
        session: ForensicSessionState,
        on_step: Callable[[BisectStepView], Awaitable[None] | None] | None = None,
    ) -> str:
        """Run O(log N) binary search in the worktree sandbox with ZERO LLM calls."""
        assert self._sandbox is not None
        assert session.repro_file is not None
        sandbox = self._sandbox
        repro_file = session.repro_file
        spine = session.spine_commits
        target_module = session.synthesis.target_module if session.synthesis else None

        run_bisect_fn = getattr(sandbox, "run_bisect")
        sig = inspect.signature(run_bisect_fn)
        kwargs: dict[str, Any] = {}
        if target_module is not None and target_module != "repro_target":
            if "module_name" in sig.parameters:
                kwargs["module_name"] = target_module
            elif "target_module" in sig.parameters:
                kwargs["target_module"] = target_module

        async def _dispatch_step(step_view: BisectStepView) -> None:
            session.bisect_steps.append(step_view)
            if on_step is not None:
                res = on_step(step_view)
                if inspect.isawaitable(res):
                    await res

        if "on_step" in sig.parameters:
            async def _step_cb(raw_step: Any) -> None:
                step_view = _normalize_bisect_step(raw_step, len(session.bisect_steps) + 1, len(spine))
                await _dispatch_step(step_view)

            kwargs["on_step"] = _step_cb

        raw_result = run_bisect_fn(spine, repro_file, **kwargs)
        if inspect.isasyncgen(raw_result):
            step_idx = 0
            async for raw_step in raw_result:
                step_idx += 1
                step_view = _normalize_bisect_step(raw_step, step_idx, len(spine))
                await _dispatch_step(step_view)
            bad_steps = [s for s in session.bisect_steps if s.status == "BAD"]
            if bad_steps:
                culprit_sha = bad_steps[-1].sha
            else:
                culprit_sha = session.head_sha
        else:
            if inspect.isawaitable(raw_result):
                raw_result = await raw_result
            if isinstance(raw_result, str):
                culprit_sha = raw_result
            else:
                steps_attr = getattr(raw_result, "steps", None)
                if steps_attr and not session.bisect_steps:
                    for idx, raw_step in enumerate(steps_attr, start=1):
                        step_view = _normalize_bisect_step(raw_step, idx, len(spine))
                        await _dispatch_step(step_view)
                inconclusive = getattr(raw_result, "inconclusive_reason", None)
                culprit_commit = getattr(raw_result, "culprit_commit", None) or getattr(raw_result, "culprit", None)
                culprit_sha = str(
                    getattr(raw_result, "culprit_sha", None)
                    or getattr(culprit_commit, "sha", None)
                    or ""
                )
                if not culprit_sha:
                    if inconclusive:
                        raise RuntimeError(str(inconclusive))
                    bad_steps = [s for s in session.bisect_steps if s.status == "BAD"]
                    culprit_sha = bad_steps[-1].sha if bad_steps else session.head_sha

        session.culprit_sha = culprit_sha
        return culprit_sha

    async def explain_and_prepare_patch(
        self,
        session: ForensicSessionState,
    ) -> tuple[Any, str, CulpritVerdict, PatchResultInfo]:
        """Parse culprit commit, invoke Archaeologist Agent (call <= 3), and compute revert diff."""
        from git_necro import bisect_sandbox

        assert session.agents is not None
        assert session.culprit_sha
        culprit_commit = dag_plumbing.parse_commit(session.repo_path, session.culprit_sha)
        session.culprit_commit = culprit_commit

        try:
            diff_text = await _run_git_readonly(
                session.repo_path,
                "show",
                "--format=",
                "--patch",
                session.culprit_sha,
            )
        except Exception:
            diff_text = "(diff unavailable)"
        session.culprit_diff = diff_text

        verdict = await session.agents.explain_culprit(
            culprit_sha=session.culprit_sha,
            commit_subject=culprit_commit.subject,
            diff_text=diff_text,
            bug_symptom=session.bug_symptom,
        )
        session.culprit_verdict = verdict

        target_ref = session.head_sha or "HEAD"
        gen_fn = getattr(self._sandbox, "generate_revert_patch", None) if self._sandbox is not None else None
        if callable(gen_fn):
            raw_patch = gen_fn(session.culprit_sha, target_ref=target_ref)
        else:
            mod_gen = getattr(bisect_sandbox, "generate_revert_patch")
            sig = inspect.signature(mod_gen)
            if "repo_path" in sig.parameters:
                raw_patch = mod_gen(session.repo_path, session.culprit_sha, target_ref=target_ref)
            else:
                raw_patch = mod_gen(session.culprit_sha, target_ref=target_ref)
        if inspect.isawaitable(raw_patch):
            raw_patch = await raw_patch

        patch_info = _normalize_patch_result(raw_patch)
        session.revert_patch = patch_info
        return culprit_commit, diff_text, verdict, patch_info

    async def apply_patch(self, repo_path: Path, patch_diff: str) -> str:
        """Apply revert patch to primary workspace via bisect_sandbox.apply_patch_to_workspace."""
        from git_necro import bisect_sandbox

        res = bisect_sandbox.apply_patch_to_workspace(repo_path, patch_diff)
        if inspect.isawaitable(res):
            res = await res
        if isinstance(res, tuple) and len(res) >= 2:
            ok, msg = bool(res[0]), str(res[1])
            if not ok:
                raise RuntimeError(msg or "git apply failed")
            return msg or "Revert patch cleanly applied to primary workspace."
        return str(res) if res else "Revert patch cleanly applied to primary workspace."

    async def undo_patch(self, repo_path: Path, patch_diff: str) -> str:
        """Undo revert patch in primary workspace via bisect_sandbox.undo_patch_in_workspace."""
        from git_necro import bisect_sandbox

        res = bisect_sandbox.undo_patch_in_workspace(repo_path, patch_diff)
        if inspect.isawaitable(res):
            res = await res
        if isinstance(res, tuple) and len(res) >= 2:
            ok, msg = bool(res[0]), str(res[1])
            if not ok:
                raise RuntimeError(msg or "git apply -R failed")
            return msg or "Applied revert patch cleanly undone via git apply -R."
        return str(res) if res else "Applied revert patch cleanly undone via git apply -R."


def _fallback_build_haunted_repo(target_dir: Path) -> Path:
    """Self-contained fallback creating a 40-commit loose-object haunted repo if tests/ is absent."""
    repo_dir = Path(target_dir)
    repo_dir.mkdir(parents=True, exist_ok=True)
    pkg_dir = repo_dir / "src" / "shop_checkout"
    pkg_dir.mkdir(parents=True, exist_ok=True)

    def _git(*args: str, env_extra: dict[str, str] | None = None) -> str:
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        return proc.stdout.strip()

    subprocess.run(["git", "init", str(repo_dir)], check=True, capture_output=True, text=True)
    _git("config", "user.name", "Haunted Author")
    _git("config", "user.email", "haunted@gitnecro.dev")
    _git("config", "gc.auto", "0")

    (repo_dir / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n\n'
        '[project]\nname = "shop-checkout"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n',
        encoding="utf-8",
    )
    (pkg_dir / "__init__.py").write_text('"""Sample shop checkout package."""\n', encoding="utf-8")

    for idx in range(1, 41):
        ts = f"2026-01-{idx:02d}T12:00:00Z" if idx <= 28 else f"2026-02-{idx - 28:02d}T12:00:00Z"
        if idx < 17:
            pricing_src = (
                f'"""Checkout pricing module (rev {idx})."""\n\n\n'
                "def calculate_order_total(subtotal_cents: int, discount_pct: int) -> int:\n"
                f"    \"\"\"Calculate total in cents (iteration {idx}).\"\"\"\n"
                "    if discount_pct < 0 or discount_pct > 100:\n"
                '        raise ValueError("discount_pct must be between 0 and 100")\n'
                "    return subtotal_cents * (100 - discount_pct) // 100\n"
            )
            msg = f"chore(pricing): refine checkout docs step {idx}"
        elif idx == 17:
            pricing_src = (
                '"""Checkout pricing module (rev 17)."""\n\n\n'
                "def calculate_order_total(subtotal_cents: int, discount_pct: int) -> int:\n"
                '    """Calculate total in cents with fast-path tier rebate."""\n'
                "    if discount_pct < 0 or discount_pct > 100:\n"
                '        raise ValueError("discount_pct must be between 0 and 100")\n'
                "    if discount_pct > 50:\n"
                "        # Bug: sign inversion causes negative total when discount_pct > 50\n"
                "        return subtotal_cents * (50 - discount_pct) // 100\n"
                "    return subtotal_cents * (100 - discount_pct) // 100\n"
            )
            msg = "feat(pricing): add bulk tier discount fast-path"
        else:
            pricing_src = (
                f'"""Checkout pricing module (rev {idx})."""\n\n'
                f'CURRENCY = "USD"\n\n\n'
                "def calculate_order_total(subtotal_cents: int, discount_pct: int) -> int:\n"
                f"    \"\"\"Calculate total in cents (rev {idx}).\"\"\"\n"
                "    if discount_pct < 0 or discount_pct > 100:\n"
                '        raise ValueError("discount_pct must be between 0 and 100")\n'
                "    if discount_pct > 50:\n"
                "        return subtotal_cents * (50 - discount_pct) // 100\n"
                "    return subtotal_cents * (100 - discount_pct) // 100\n"
            )
            msg = f"refactor(checkout): cosmetic cleanup & currency metadata #{idx}"

        (pkg_dir / "pricing.py").write_text(pricing_src, encoding="utf-8")
        _git("add", "-A")
        _git(
            "commit",
            "-m",
            msg,
            env_extra={"GIT_AUTHOR_DATE": ts, "GIT_COMMITTER_DATE": ts},
        )
    return repo_dir


def prepare_demo_haunted_repo() -> tuple[Path, Path]:
    """Locate or build a 40-commit haunted repo inside /tmp/gitnecro-haunted-*."""
    demo_root = Path(tempfile.mkdtemp(prefix="gitnecro-haunted-", dir="/tmp"))
    repo_target = demo_root / "haunted-shop"

    create_fn = None
    try:
        from tests.make_haunted_repo import create_haunted_repo as imported_create

        create_fn = imported_create
    except ImportError:
        candidates = [
            Path(__file__).resolve().parents[2] / "tests" / "make_haunted_repo.py",
            Path.cwd() / "tests" / "make_haunted_repo.py",
        ]
        for candidate in candidates:
            if candidate.is_file():
                spec = importlib.util.spec_from_file_location("git_necro_haunted_loader", candidate)
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    sys.modules[spec.name] = module
                    spec.loader.exec_module(module)
                    create_fn = getattr(module, "create_haunted_repo", None)
                    if callable(create_fn):
                        break

    if callable(create_fn):
        info = create_fn(repo_target)
        repo_path = Path(getattr(info, "repo_path", repo_target))
        return repo_path, demo_root

    return _fallback_build_haunted_repo(repo_target), demo_root


def _format_commit_timestamp(ts: int) -> str:
    """Format a Unix epoch timestamp into UTC ISO-8601."""
    try:
        dt = datetime.fromtimestamp(int(ts), tz=timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except Exception:
        return str(ts)


@dataclass(frozen=True)
class KiroGovernanceSummary:
    """Dynamic governance telemetry loaded from ``.kiro/`` specs, steering, and hooks."""

    kiro_dir: Path | None
    spec_label: str
    steering_rules: tuple[str, ...]
    armed_hooks: tuple[str, ...]


def _resolve_kiro_dir(repo_path: Path | None = None, explicit_kiro: Path | None = None) -> Path | None:
    """Locate the ``.kiro`` governance directory from explicit path, CWD, package root, or target repo."""
    candidates: list[Path] = []
    if explicit_kiro is not None:
        candidates.append(explicit_kiro)
    candidates.extend(
        [
            Path.cwd() / ".kiro",
            Path(__file__).resolve().parents[2] / ".kiro",
        ]
    )
    if repo_path is not None:
        candidates.append(Path(repo_path) / ".kiro")
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def load_kiro_governance_summary(
    repo_path: Path | None = None,
    kiro_dir: Path | None = None,
) -> KiroGovernanceSummary:
    """Read ``.kiro/specs/*/tasks.md``, ``.kiro/steering/``, and ``.kiro/hooks/`` dynamically."""
    resolved = _resolve_kiro_dir(repo_path=repo_path, explicit_kiro=kiro_dir)
    if resolved is None:
        return KiroGovernanceSummary(
            kiro_dir=None,
            spec_label="Spec: none detected (.kiro/ absent)",
            steering_rules=(),
            armed_hooks=(),
        )

    # 1. Active spec progress from .kiro/specs/<name>/tasks.md
    spec_label = "Spec: none detected"
    specs_dir = resolved / "specs"
    if specs_dir.is_dir():
        preferred = specs_dir / "forensic-debugger" / "tasks.md"
        task_files = [preferred] if preferred.is_file() else sorted(specs_dir.glob("*/tasks.md"))
        for tasks_md in task_files:
            if not tasks_md.is_file():
                continue
            spec_name = tasks_md.parent.name
            text = tasks_md.read_text(encoding="utf-8", errors="replace")
            done_count = len(re.findall(r"^\s*[-*]\s+\[[xX]\]", text, flags=re.MULTILINE))
            open_count = len(re.findall(r"^\s*[-*]\s+\[ \]", text, flags=re.MULTILINE))
            total = done_count + open_count
            if total > 0 and open_count == 0:
                spec_label = f"Spec: {spec_name} [All Milestones Verified ({done_count}/{total})]"
            elif total > 0:
                spec_label = f"Spec: {spec_name} [{done_count}/{total} Tasks Complete]"
            else:
                spec_label = f"Spec: {spec_name} [Active]"
            break

    # 2. Active steering rules from .kiro/steering/*.md
    steering_dir = resolved / "steering"
    steering_rules: list[str] = []
    if steering_dir.is_dir():
        steering_rules = sorted(p.name for p in steering_dir.glob("*.md") if p.is_file())

    # 3. Armed hooks from .kiro/hooks/*.kiro.hook (or *.json)
    hooks_dir = resolved / "hooks"
    armed_hooks: list[str] = []
    if hooks_dir.is_dir():
        hook_files = sorted(
            [p for p in hooks_dir.iterdir() if p.is_file() and (p.name.endswith(".kiro.hook") or p.suffix == ".json")],
            key=lambda p: p.name,
        )
        for hook_path in hook_files:
            hook_id = hook_path.name.removesuffix(".kiro.hook").removesuffix(".json")
            try:
                payload = json.loads(hook_path.read_text(encoding="utf-8"))
                enabled = bool(payload.get("enabled", True))
            except Exception:
                enabled = True
            if enabled:
                armed_hooks.append(hook_id)

    return KiroGovernanceSummary(
        kiro_dir=resolved,
        spec_label=spec_label,
        steering_rules=tuple(steering_rules),
        armed_hooks=tuple(armed_hooks),
    )


# ---------------------------------------------------------------------------
# 5-Screen Textual Application
# ---------------------------------------------------------------------------


class IntakeScreen(Screen[None]):
    """Screen 1: Repository intake, raw zlib loose object telemetry, and bug prompt."""

    BINDINGS = [
        Binding("ctrl+s", "start_hunt", "Start Hunt"),
        Binding("q", "quit_app", "Quit"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with VerticalScroll(id="intake-scroll"):
            yield Static("", id="intake-banner")
            yield Static("", id="intake-metadata")
            yield Static("", id="intake-kiro")
            yield Label("Bug Symptom / Failing Assertion:", id="symptom-label")
            yield Input(
                value="",
                placeholder="Describe the failing behavior or assertion...",
                id="symptom-input",
            )
        with Horizontal(classes="action-bar"):
            yield Button("Start Forensic Hunt [Enter]", id="start-hunt-btn", variant="success")
        yield Footer()

    def on_mount(self) -> None:
        self.refresh_intake()
        symptom_input = self.query_one("#symptom-input", Input)
        if self.app.session.bug_symptom and not symptom_input.value:
            symptom_input.value = self.app.session.bug_symptom
        symptom_input.focus()

    def refresh_intake(self) -> None:
        """Render raw .git/objects telemetry, Kiro governance contracts, and offline banner."""
        if not self.is_attached:
            return
        try:
            banner_widget = self.query_one("#intake-banner", Static)
        except NoMatches:
            return
        session = self.app.session
        mode_badge = "[OFFLINE REPLAY MODE]" if session.offline else "[ONLINE LLM MODE]"
        mode_style = "bold yellow on dark_blue" if session.offline else "bold green"
        banner_text = Text()
        banner_text.append("GitNecro — Forensic Time-Travel Debugger  ", style="bold magenta")
        banner_text.append(mode_badge, style=mode_style)
        banner_widget.update(
            Panel(banner_text, title="Screen 1/5 — Forensic Intake", border_style="magenta")
        )

        kiro_gov = load_kiro_governance_summary(repo_path=session.repo_path)
        kiro_table = Table(show_header=False, box=None, expand=True)
        kiro_table.add_column("Contract", style="bold green", width=22)
        kiro_table.add_column("Status", style="white")
        kiro_table.add_row("Active Spec", f"[bold green]{kiro_gov.spec_label}[/]")
        kiro_table.add_row(
            "Steering Rules",
            ", ".join(kiro_gov.steering_rules) if kiro_gov.steering_rules else "none",
        )
        kiro_table.add_row(
            "Armed Hooks",
            ", ".join(kiro_gov.armed_hooks) if kiro_gov.armed_hooks else "none",
        )
        self.query_one("#intake-kiro", Static).update(
            Panel(kiro_table, title="Kiro Governance & Contracts", border_style="green")
        )

        if session.error_message:
            self.query_one("#intake-metadata", Static).update(
                Panel(Text(session.error_message, style="bold red"), title="Intake Error", border_style="red")
            )
            return

        table = Table(show_header=False, box=None, expand=True)
        table.add_column("Metric", style="bold cyan", width=28)
        table.add_column("Value", style="white")
        table.add_row("Repository Path", str(session.repo_path))
        table.add_row(
            "Raw zlib Loose Objects",
            f"{session.loose_object_count} loose objects (.git/objects/<2>/<38>)",
        )
        integrity_label = (
            "[bold green]VERIFIED (SHA-1 digest & header check)[/]"
            if session.integrity_verified
            else "[bold red]UNVERIFIED[/]"
        )
        table.add_row("SHA-1 Integrity Badge", integrity_label)
        good_display = f"{session.good_sha[:8]} ({session.good_sha})" if session.good_sha else "N/A"
        head_display = f"{session.head_sha[:8]} ({session.head_sha})" if session.head_sha else "N/A"
        table.add_row("Baseline Good SHA", good_display)
        table.add_row("HEAD SHA", head_display)
        table.add_row("First-Parent Commits", f"{len(session.spine_commits)} commits in spine")

        self.query_one("#intake-metadata", Static).update(
            Panel(table, title="Merkle DAG Telemetry (Raw zlib)", border_style="cyan")
        )

    def _trigger_hunt(self) -> None:
        symptom = self.query_one("#symptom-input", Input).value.strip()
        if not symptom:
            symptom = DEFAULT_DEMO_SYMPTOM if self.app.session.offline else "Unexpected test failure at HEAD"
        self.app.start_forensic_hunt(symptom)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "symptom-input":
            self._trigger_hunt()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "start-hunt-btn":
            self._trigger_hunt()

    def action_start_hunt(self) -> None:
        self._trigger_hunt()

    def action_quit_app(self) -> None:
        self.app.exit()


class SanityGateScreen(Screen[None]):
    """Screen 2: Synthesized pytest reproducer, Two-Point & 3x HEAD Determinism Sanity Gate."""

    BINDINGS = [
        Binding("enter", "continue_bisect", "Proceed to Bisect"),
        Binding("q", "quit_app", "Quit"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with VerticalScroll(id="gate-scroll"):
            yield Static("", id="gate-header")
            with Horizontal(classes="metrics-row"):
                yield Static("", id="budget-meter", classes="metric-box")
                yield Static("", id="retry-indicator", classes="metric-box")
            yield Static("", id="repro-rationale")
            yield Static("", id="repro-code")
            yield Static("", id="gate-results")
            yield Static("", id="gate-status")
        with Horizontal(classes="action-bar"):
            yield Button(
                "Proceed to Live Bisect → [Enter]",
                id="to-bisect-btn",
                variant="primary",
                disabled=True,
            )
        yield Footer()

    def on_mount(self) -> None:
        self.refresh_from_session()

    def refresh_from_session(self) -> None:
        """Render current synthesis code, budget meter, retry counter, and gate timings."""
        if not self.is_attached:
            return
        try:
            gate_header = self.query_one("#gate-header", Static)
        except NoMatches:
            return
        session = self.app.session
        mode_tag = " [OFFLINE REPLAY MODE]" if session.offline else ""
        gate_header.update(
            Panel(
                Text(
                    f"Synthesizing & Validating Reproducer (Two-Point + 3x HEAD Determinism Gate){mode_tag}",
                    style="bold cyan",
                ),
                title="Screen 2/5 — Sanity Gate",
                border_style="cyan",
            )
        )

        budget_text = f"LLM Calls: {session.budget.calls_used}/{session.budget.max_calls}"
        self.query_one("#budget-meter", Static).update(
            Panel(Text(budget_text, style="bold green"), title="LLM Budget", border_style="green")
        )
        retry_val = "1/1" if session.retry_used else "0/1"
        self.query_one("#retry-indicator", Static).update(
            Panel(Text(f"Self-Correction Retry: {retry_val}", style="bold yellow"), title="Retry Gate", border_style="yellow")
        )

        if session.synthesis:
            rationale_str = session.synthesis.rationale
            if session.synthesis.replayed and "[REPLAYED]" not in rationale_str:
                rationale_str = f"[REPLAYED] {rationale_str}"
            self.query_one("#repro-rationale", Static).update(
                Panel(
                    Text(f"Target Module: {session.synthesis.target_module}\n{rationale_str}"),
                    title="Reproducer Rationale",
                    border_style="magenta",
                )
            )
            self.query_one("#repro-code", Static).update(
                Panel(
                    Syntax(session.synthesis.test_code, "python", theme="monokai", line_numbers=True),
                    title="test_repro_necro.py (staged outside worktree)",
                    border_style="blue",
                )
            )
        else:
            self.query_one("#repro-rationale", Static).update(
                Panel(Text("Awaiting reproducer synthesis..."), title="Reproducer Rationale")
            )
            self.query_one("#repro-code", Static).update(
                Panel(Text("Generating standalone pytest reproducer..."), title="test_repro_necro.py")
            )

        gate_table = Table(title="Two-Point & 3x HEAD Determinism Checks", expand=True)
        gate_table.add_column("Check", style="bold")
        gate_table.add_column("Verdict")
        gate_table.add_column("Details / Timing")

        gate = session.gate_result
        if gate is not None:
            good_style = "bold green" if gate.good_verdict == "GOOD" else "bold red"
            gate_table.add_row(
                f"Baseline Good ({session.good_sha[:8]})",
                f"[{good_style}]{gate.good_verdict}[/]",
                "Expected GOOD (exit 0)",
            )
            for idx, (verdict, elapsed) in enumerate(
                zip(gate.head_verdicts, gate.head_elapsed_seconds, strict=False),
                start=1,
            ):
                v_style = "bold green" if verdict == "BAD" else "bold red"
                gate_table.add_row(
                    f"HEAD Run #{idx} ({session.head_sha[:8]})",
                    f"[{v_style}]{verdict}[/]",
                    f"{elapsed:.3f}s (<= 30.0s limit)",
                )
            status_msg = (
                "[bold green]GATE PASSED — Determinism verified, ready to bisect![/]"
                if gate.passed
                else f"[bold red]GATE FAILED — {gate.failure_reason}[/]"
            )
            self.query_one("#to-bisect-btn", Button).disabled = not gate.passed
        else:
            if session.gate_live_events:
                for idx, ev in enumerate(session.gate_live_events, start=1):
                    gate_table.add_row(f"Progress #{idx}", "[yellow]RUNNING[/]", ev)
            else:
                gate_table.add_row("Sanity Gate", "[yellow]PENDING[/]", "Executing baseline & 3x HEAD runs...")
            status_msg = "[yellow]Running Two-Point + 3x HEAD Determinism Gate...[/]"
            self.query_one("#to-bisect-btn", Button).disabled = True

        self.query_one("#gate-results", Static).update(Panel(gate_table, border_style="green" if (gate and gate.passed) else "yellow"))
        self.query_one("#gate-status", Static).update(status_msg)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "to-bisect-btn":
            self.app.confirm_advance_to_bisect()

    def action_continue_bisect(self) -> None:
        btn = self.query_one("#to-bisect-btn", Button)
        if not btn.disabled:
            self.app.confirm_advance_to_bisect()

    def action_quit_app(self) -> None:
        self.app.exit()


class LiveBisectScreen(Screen[None]):
    """Screen 3: Live-streaming binary search convergence across first-parent spine."""

    BINDINGS = [
        Binding("enter", "continue_verdict", "View Verdict"),
        Binding("q", "quit_app", "Quit"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical(id="bisect-container"):
            yield Static("", id="bisect-range")
            yield DataTable(id="bisect-table", zebra_stripes=True)
            yield Static("", id="bisect-status")
            with Horizontal(classes="action-row"):
                yield Button(
                    "View Forensic Verdict → [Enter]",
                    id="to-verdict-btn",
                    variant="success",
                    disabled=True,
                )
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#bisect-table", DataTable)
        table.add_columns(
            "Step",
            "SHA (short / full)",
            "Commit Subject",
            "Status",
            "Elapsed",
            "Candidate Range",
        )
        self.refresh_from_session()

    def refresh_from_session(self) -> None:
        """Populate any existing steps and update candidate range banner."""
        if not self.is_attached:
            return
        try:
            bisect_range = self.query_one("#bisect-range", Static)
        except NoMatches:
            return
        session = self.app.session
        total = len(session.spine_commits)
        if session.bisect_steps:
            last = session.bisect_steps[-1]
            range_str = f"[{last.low}..{last.high}] ({last.remaining} remaining)"
        else:
            range_str = f"[0..{max(0, total - 1)}] ({total} remaining)"

        bisect_range.update(
            Panel(
                Text(
                    f"Binary Search Range: {range_str}  |  ZERO LLM calls inside bisection loop",
                    style="bold cyan",
                ),
                title="Screen 3/5 — Live Worktree Bisection",
                border_style="cyan",
            )
        )

        table = self.query_one("#bisect-table", DataTable)
        if table.row_count < len(session.bisect_steps):
            for step in session.bisect_steps[table.row_count :]:
                self._add_step_row(table, step)

        if session.culprit_verdict is not None:
            self.query_one("#bisect-status", Static).update(
                f"[bold green]Culprit exhumed: {session.culprit_sha[:8]} ({session.culprit_sha})[/]"
            )
            self.query_one("#to-verdict-btn", Button).disabled = False
        else:
            self.query_one("#bisect-status", Static).update(
                "[yellow]Evaluating commits in isolated /tmp/gitnecro-wt-* worktree...[/]"
            )

    def _add_step_row(self, table: DataTable, step: BisectStepView) -> None:
        sha_display = f"{step.sha[:8]} ({step.sha})"
        status_styled = {
            "GOOD": "[bold green]GOOD[/]",
            "BAD": "[bold red]BAD[/]",
            "SKIP": "[bold yellow]SKIP[/]",
        }.get(step.status, step.status)
        range_display = f"[{step.low}..{step.high}] ({step.remaining} left)"
        table.add_row(
            str(step.step_index),
            sha_display,
            step.subject[:48],
            status_styled,
            f"{step.elapsed_seconds:.3f}s",
            range_display,
        )

    def append_bisect_step(self, step: BisectStepView) -> None:
        """Append a live-streamed BisectStep row to the DataTable."""
        if not self.is_attached:
            return
        try:
            table = self.query_one("#bisect-table", DataTable)
        except NoMatches:
            return
        self._add_step_row(table, step)
        range_str = f"[{step.low}..{step.high}] ({step.remaining} remaining)"
        self.query_one("#bisect-range", Static).update(
            Panel(
                Text(
                    f"Binary Search Range: {range_str}  |  ZERO LLM calls inside bisection loop",
                    style="bold cyan",
                ),
                title="Screen 3/5 — Live Worktree Bisection",
                border_style="cyan",
            )
        )

    def mark_verdict_ready(self) -> None:
        if not self.is_attached:
            return
        try:
            status_widget = self.query_one("#bisect-status", Static)
        except NoMatches:
            return
        session = self.app.session
        status_widget.update(
            f"[bold green]Culprit exhumed: {session.culprit_sha[:8]} ({session.culprit_sha}) — Archaeologist verdict ready![/]"
        )
        self.query_one("#to-verdict-btn", Button).disabled = False

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "to-verdict-btn":
            self.app.confirm_advance_to_verdict()

    def action_continue_verdict(self) -> None:
        btn = self.query_one("#to-verdict-btn", Button)
        if not btn.disabled:
            self.app.confirm_advance_to_verdict()

    def action_quit_app(self) -> None:
        self.app.exit()


class VerdictScreen(Screen[None]):
    """Screen 4: Exhumed culprit commit, diff hunk, and Archaeologist root-cause verdict."""

    BINDINGS = [
        Binding("p", "open_patch", "Revert Patch [P]"),
        Binding("v", "open_patch", "View Patch [V]"),
        Binding("q", "quit_app", "Quit"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with VerticalScroll(id="verdict-scroll"):
            yield Static("", id="verdict-banner")
            yield Static("", id="culprit-metadata")
            yield Static("", id="verdict-summary")
            yield Static("", id="culprit-diff")
        with Horizontal(classes="action-bar"):
            yield Button("Inspect Revert Patch [P / V]", id="open-patch-btn", variant="primary")
        yield Footer()

    def on_mount(self) -> None:
        self.refresh_from_session()

    def refresh_from_session(self) -> None:
        if not self.is_attached:
            return
        try:
            verdict_banner = self.query_one("#verdict-banner", Static)
        except NoMatches:
            return
        session = self.app.session
        verdict = session.culprit_verdict
        commit = session.culprit_commit
        replayed = bool(verdict and verdict.replayed) or session.offline

        banner_text = Text()
        banner_text.append("Culprit Commit Exhumed  ", style="bold red")
        if replayed:
            banner_text.append("[REPLAYED]", style="bold yellow on dark_blue")
        banner_text.append(
            f"  |  LLM Calls Used: {session.budget.calls_used}/{session.budget.max_calls}",
            style="bold green",
        )
        verdict_banner.update(
            Panel(banner_text, title="Screen 4/5 — Forensic Verdict", border_style="red")
        )

        meta_table = Table(show_header=False, box=None, expand=True)
        meta_table.add_column("Field", style="bold cyan", width=22)
        meta_table.add_column("Value")
        meta_table.add_row("Culprit SHA", session.culprit_sha or "N/A")
        if commit is not None:
            meta_table.add_row("Subject", str(getattr(commit, "subject", "")))
            meta_table.add_row("Author", str(getattr(commit, "author", "")))
            ts = getattr(commit, "author_timestamp", 0)
            meta_table.add_row("Author Timestamp", f"{_format_commit_timestamp(ts)} ({ts})")
        self.query_one("#culprit-metadata", Static).update(
            Panel(meta_table, title="Exhumed Commit Metadata", border_style="cyan")
        )

        if verdict is not None:
            replayed_badge = "[REPLAYED] " if verdict.replayed else ""
            summary_table = Table(show_header=False, box=None, expand=True)
            summary_table.add_column("Field", style="bold magenta", width=22)
            summary_table.add_column("Detail")
            summary_table.add_row("Mode", "[bold yellow][REPLAYED][/]" if verdict.replayed else "[bold green]LIVE LLM[/]")
            summary_table.add_row("Affected Symbol", verdict.affected_symbol)
            summary_table.add_row("Broken Invariant", f"{replayed_badge}{verdict.broken_invariant}" if "[REPLAYED]" not in verdict.broken_invariant else verdict.broken_invariant)
            summary_table.add_row("Root Cause Summary", verdict.root_cause_summary)
            summary_table.add_row("Confidence", verdict.confidence)
            self.query_one("#verdict-summary", Static).update(
                Panel(summary_table, title="Archaeologist Root-Cause Analysis", border_style="magenta")
            )
        else:
            self.query_one("#verdict-summary", Static).update(
                Panel(Text("Verdict pending..."), title="Archaeologist Root-Cause Analysis")
            )

        diff_text = session.culprit_diff or "(no diff available)"
        self.query_one("#culprit-diff", Static).update(
            Panel(
                Syntax(diff_text, "diff", theme="monokai", line_numbers=True),
                title="Culprit Breaking Diff Hunk",
                border_style="yellow",
            )
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "open-patch-btn":
            self.action_open_patch()

    def action_open_patch(self) -> None:
        self.app.push_screen(PatchModalScreen())

    def action_quit_app(self) -> None:
        self.app.exit()


class PatchModalScreen(ModalScreen[None]):
    """Screen 5: Deterministic revert patch modal with [P] Apply and [U] Undo."""

    BINDINGS = [
        Binding("p", "apply_patch", "[P] Apply"),
        Binding("u", "undo_patch", "[U] Undo"),
        Binding("escape", "dismiss_modal", "Close"),
        Binding("q", "dismiss_modal", "Close"),
    ]

    def compose(self) -> ComposeResult:
        with Container(id="patch-modal-dialog"):
            yield Static("", id="patch-modal-header")
            yield Static("", id="patch-warning")
            with VerticalScroll(id="patch-diff-scroll"):
                yield Static("", id="patch-diff-preview")
            yield Static("", id="patch-banner")
            with Horizontal(classes="action-row"):
                yield Button("[P] Apply", id="apply-patch-btn", variant="success")
                yield Button("[U] Undo", id="undo-patch-btn", variant="warning")
                yield Button("[Esc] Close", id="close-patch-btn", variant="default")

    def on_mount(self) -> None:
        self.refresh_modal()

    def refresh_modal(self) -> None:
        if not self.is_attached:
            return
        try:
            modal_header = self.query_one("#patch-modal-header", Static)
        except NoMatches:
            return
        session = self.app.session
        patch = session.revert_patch
        modal_header.update(
            Text("Screen 5/5 — Deterministic Revert Patch Preview", style="bold cyan")
        )

        if patch is None:
            self.query_one("#patch-warning", Static).update(
                Panel(Text("manual revert needed (no revert patch generated)", style="bold yellow"))
            )
            self.query_one("#patch-diff-preview", Static).update("")
        elif not patch.is_clean or "manual revert needed" in patch.patch_diff.lower():
            self.query_one("#patch-warning", Static).update(
                Panel(
                    Text(f"WARNING: manual revert needed — {patch.status_note}", style="bold red"),
                    border_style="red",
                )
            )
            self.query_one("#patch-diff-preview", Static).update(
                Syntax(patch.patch_diff or "# manual revert needed", "diff", theme="monokai", line_numbers=True)
            )
        else:
            check_note = (
                "git apply --check PASSED cleanly against primary workspace."
                if patch.applies_cleanly
                else f"Check note: {patch.status_note}"
            )
            self.query_one("#patch-warning", Static).update(
                Panel(Text(check_note, style="bold green"), border_style="green")
            )
            self.query_one("#patch-diff-preview", Static).update(
                Syntax(patch.patch_diff, "diff", theme="monokai", line_numbers=True)
            )

        if session.patch_status_message:
            banner_style = "bold green" if session.patch_applied or "UNDONE" in session.patch_status_message else "bold yellow"
            self.query_one("#patch-banner", Static).update(
                Panel(Text(session.patch_status_message, style=banner_style), border_style="green")
            )
        else:
            self.query_one("#patch-banner", Static).update(
                Panel(Text("Press [P] Apply to patch workspace or [U] Undo to revert.", style="dim"))
            )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "apply-patch-btn":
            self.action_apply_patch()
        elif event.button.id == "undo-patch-btn":
            self.action_undo_patch()
        elif event.button.id == "close-patch-btn":
            self.action_dismiss_modal()

    def action_apply_patch(self) -> None:
        self.run_worker(self._do_apply_patch(), exclusive=True)

    async def _do_apply_patch(self) -> None:
        session = self.app.session
        patch = session.revert_patch
        if patch is None or not patch.is_clean or "manual revert needed" in patch.patch_diff.lower():
            session.patch_status_message = "Cannot auto-apply: manual revert needed."
            self.refresh_modal()
            return
        if session.patch_applied:
            session.patch_status_message = "[APPLIED] Revert patch is already applied to primary workspace."
            self.refresh_modal()
            return
        try:
            msg = await self.app.backend.apply_patch(session.repo_path, patch.patch_diff)
            session.patch_applied = True
            session.patch_status_message = f"[APPLIED] {msg}"
        except Exception as exc:
            session.patch_status_message = f"[ERROR] Apply failed: {exc}"
        self.refresh_modal()

    def action_undo_patch(self) -> None:
        self.run_worker(self._do_undo_patch(), exclusive=True)

    async def _do_undo_patch(self) -> None:
        session = self.app.session
        patch = session.revert_patch
        if patch is None or not patch.patch_diff or "manual revert needed" in patch.patch_diff.lower():
            session.patch_status_message = "No revert patch available to undo."
            self.refresh_modal()
            return
        if not session.patch_applied:
            session.patch_status_message = "Nothing to undo: patch has not been applied yet."
            self.refresh_modal()
            return
        try:
            msg = await self.app.backend.undo_patch(session.repo_path, patch.patch_diff)
            session.patch_applied = False
            session.patch_status_message = f"[UNDONE] {msg}"
        except Exception as exc:
            session.patch_status_message = f"[ERROR] Undo failed: {exc}"
        self.refresh_modal()

    def action_dismiss_modal(self) -> None:
        self.dismiss(None)


class GitNecroApp(App[None]):
    """5-Screen Textual Forensic Time-Travel Debugger."""

    TITLE = "GitNecro — Forensic Time-Travel Debugger"
    CSS = """
    Screen {
        background: #0d1117;
        color: #e6edf3;
    }
    #intake-scroll, #gate-scroll, #verdict-scroll {
        padding: 1 2;
        height: 1fr;
    }
    #bisect-container {
        padding: 1 2;
        height: 1fr;
    }
    #bisect-table {
        height: 1fr;
        margin: 1 0;
        border: solid #30363d;
    }
    .metrics-row {
        height: auto;
        margin: 0 0 1 0;
    }
    .metric-box {
        width: 1fr;
        margin-right: 1;
    }
    .action-row {
        height: auto;
        margin-top: 1;
        align: left middle;
    }
    .action-bar {
        height: auto;
        padding: 0 2 1 2;
        align: left middle;
    }
    Button {
        margin-right: 2;
    }
    #symptom-label {
        margin-top: 1;
        margin-bottom: 1;
        text-style: bold;
        color: #79c0ff;
    }
    #symptom-input {
        margin-bottom: 1;
    }
    PatchModalScreen {
        align: center middle;
    }
    #patch-modal-dialog {
        width: 90%;
        height: 85%;
        background: #161b22;
        border: heavy #58a6ff;
        padding: 1 2;
    }
    #patch-diff-scroll {
        height: 1fr;
        border: solid #30363d;
        margin: 1 0;
    }
    """

    def __init__(
        self,
        repo_path: Path | None = None,
        *,
        offline: bool = False,
        bug_symptom: str = "",
        good_sha: str | None = None,
        model_name: str | None = None,
        auto_start: bool = False,
        auto_advance: bool = True,
        stage_delay: float = 0.5,
        backend: ForensicBackend | None = None,
        cleanup_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.backend: ForensicBackend = backend if backend is not None else RealForensicBackend()
        resolved_repo = Path(repo_path) if repo_path is not None else Path.cwd()
        initial_symptom = bug_symptom or (DEFAULT_DEMO_SYMPTOM if offline else "")
        self.session = ForensicSessionState(
            repo_path=resolved_repo,
            offline=offline,
            model_name=model_name,
            bug_symptom=initial_symptom,
            requested_good_sha=good_sha,
        )
        self.auto_start = auto_start
        self.auto_advance = auto_advance
        self.stage_delay = stage_delay
        self._cleanup_dir = cleanup_dir
        self._advance_to_bisect_event = asyncio.Event()
        self._advance_to_verdict_event = asyncio.Event()
        self._pipeline_started = False

    async def on_mount(self) -> None:
        try:
            snap = await self.backend.inspect_repo(
                self.session.repo_path,
                good_sha=self.session.requested_good_sha,
            )
            self.session.repo_path = snap.repo_path
            self.session.head_sha = snap.head_sha
            self.session.good_sha = snap.good_sha
            self.session.loose_object_count = snap.loose_object_count
            self.session.spine_commits = snap.spine_commits
            self.session.integrity_verified = snap.integrity_verified
        except Exception as exc:
            self.session.error_message = f"Failed to inspect repository {self.session.repo_path}: {exc}"

        intake = IntakeScreen()
        await self.push_screen(intake)
        if self.auto_start and not self.session.error_message:
            self.start_forensic_hunt(self.session.bug_symptom or DEFAULT_DEMO_SYMPTOM)

    async def on_unmount(self) -> None:
        await self.backend.close_session(self.session)
        if self._cleanup_dir is not None and self._cleanup_dir.exists():
            shutil.rmtree(self._cleanup_dir, ignore_errors=True)

    def start_forensic_hunt(self, symptom: str) -> None:
        """Transition to SanityGateScreen and launch the asynchronous forensic pipeline."""
        if self._pipeline_started:
            return
        self._pipeline_started = True
        self.session.bug_symptom = symptom
        self._advance_to_bisect_event.clear()
        self._advance_to_verdict_event.clear()
        self.run_worker(self._run_forensic_pipeline(), exclusive=True)

    def confirm_advance_to_bisect(self) -> None:
        self._advance_to_bisect_event.set()

    def confirm_advance_to_verdict(self) -> None:
        self._advance_to_verdict_event.set()

    async def _wait_for_stage_advance(self, event: asyncio.Event) -> None:
        if self.auto_advance:
            if self.stage_delay <= 0:
                return
            try:
                await asyncio.wait_for(event.wait(), timeout=self.stage_delay)
            except asyncio.TimeoutError:
                pass
        else:
            await event.wait()

    async def _run_forensic_pipeline(self) -> None:
        gate_screen = SanityGateScreen()
        await self.push_screen(gate_screen)

        try:
            async def _on_gate_event(event_type: str, payload: dict[str, Any]) -> None:
                if event_type == "synthesized":
                    self.session.synthesis = payload.get("synthesis")
                    self.session.retry_used = bool(payload.get("retry_used", False))
                elif event_type == "good_checked":
                    self.session.gate_live_events.append(
                        f"Baseline {str(payload.get('sha', ''))[:8]} -> {payload.get('verdict')} ({payload.get('elapsed', 0.0):.2f}s)"
                    )
                elif event_type == "head_checked":
                    self.session.gate_live_events.append(
                        f"HEAD run #{payload.get('run')} -> {payload.get('verdict')} ({payload.get('elapsed', 0.0):.2f}s)"
                    )
                gate_screen.refresh_from_session()

            _, _, gate_result = await self.backend.run_sanity_gate(
                self.session,
                on_gate_event=_on_gate_event,
            )
            gate_screen.refresh_from_session()
            if not gate_result.passed:
                return

            await self._wait_for_stage_advance(self._advance_to_bisect_event)

            bisect_screen = LiveBisectScreen()
            await self.push_screen(bisect_screen)

            async def _on_bisect_step(step: BisectStepView) -> None:
                bisect_screen.append_bisect_step(step)

            await self.backend.run_bisect(self.session, on_step=_on_bisect_step)
            await self.backend.explain_and_prepare_patch(self.session)
            bisect_screen.mark_verdict_ready()

            await self._wait_for_stage_advance(self._advance_to_verdict_event)

            verdict_screen = VerdictScreen()
            await self.push_screen(verdict_screen)
        except Exception as exc:
            self.session.error_message = str(exc)
            if isinstance(self.screen, SanityGateScreen):
                self.screen.query_one("#gate-status", Static).update(
                    f"[bold red]Pipeline error: {exc}[/]"
                )
        finally:
            # Keep session open until Verdict/PatchModal finish or app exits, then close worktree on unmount.
            pass


# ---------------------------------------------------------------------------
# Headless Rich CLI Execution & Entrypoint
# ---------------------------------------------------------------------------


async def _run_headless_hunt(
    repo_path: Path,
    bug_symptom: str,
    good_sha: str | None,
    offline: bool,
    model_name: str | None,
    backend: ForensicBackend | None = None,
) -> int:
    """Execute the full forensic pipeline headlessly and render structured Rich output."""
    console = Console()
    active_backend = backend if backend is not None else RealForensicBackend()

    try:
        snap = await active_backend.inspect_repo(repo_path, good_sha=good_sha)
    except Exception as exc:
        console.print(Panel(f"[bold red]{exc}[/]", title="GitNecro Intake Error", border_style="red"))
        return 2

    session = ForensicSessionState(
        repo_path=snap.repo_path,
        offline=offline,
        model_name=model_name,
        bug_symptom=bug_symptom,
        requested_good_sha=good_sha,
        good_sha=snap.good_sha,
        head_sha=snap.head_sha,
        loose_object_count=snap.loose_object_count,
        spine_commits=snap.spine_commits,
        integrity_verified=snap.integrity_verified,
    )

    effective_agents = ForensicAgents(offline=offline, model_name=model_name, budget=session.budget)
    session.agents = effective_agents
    session.offline = effective_agents.offline
    mode_badge = (
        "[bold yellow][OFFLINE REPLAY MODE][/]"
        if session.offline
        else f"[bold green][ONLINE MODE: {effective_agents.model_name}][/]"
    )
    console.print(
        Panel(
            f"Repo: {session.repo_path}\n"
            f"Raw zlib loose objects: {session.loose_object_count}\n"
            f"SHA-1 Integrity: VERIFIED\n"
            f"Baseline Good: {session.good_sha}\n"
            f"HEAD: {session.head_sha}\n"
            f"Spine Commits: {len(session.spine_commits)}\n"
            f"Mode: {mode_badge}",
            title="1. Forensic Intake",
            border_style="cyan",
        )
    )

    try:
        synthesis, _, gate = await active_backend.run_sanity_gate(session)
        replayed_label = "[REPLAYED] " if (synthesis.replayed and "[REPLAYED]" not in synthesis.rationale) else ""
        console.print(
            Panel(
                Group(
                    Text(f"{replayed_label}{synthesis.rationale}"),
                    Syntax(synthesis.test_code, "python", theme="monokai", line_numbers=True),
                    Text(
                        f"Good={gate.good_verdict} | HEAD={gate.head_verdicts} | Retry={gate.retry_used} | "
                        f"Budget={session.budget.calls_used}/{session.budget.max_calls}",
                        style="bold green" if gate.passed else "bold red",
                    ),
                ),
                title="2. Sanity Gate",
                border_style="green" if gate.passed else "red",
            )
        )
        if not gate.passed:
            console.print(f"[bold red]Sanity gate failed: {gate.failure_reason}[/]")
            return 1

        bisect_table = Table(title="3. Live Bisect Convergence (0 LLM calls)")
        bisect_table.add_column("Step")
        bisect_table.add_column("SHA")
        bisect_table.add_column("Subject")
        bisect_table.add_column("Status")
        bisect_table.add_column("Elapsed")
        bisect_table.add_column("Range")

        async def _on_step(step: BisectStepView) -> None:
            bisect_table.add_row(
                str(step.step_index),
                step.sha[:8],
                step.subject[:48],
                step.status,
                f"{step.elapsed_seconds:.3f}s",
                f"[{step.low}..{step.high}] ({step.remaining})",
            )

        await active_backend.run_bisect(session, on_step=_on_step)
        console.print(bisect_table)

        commit, diff_text, verdict, patch_info = await active_backend.explain_and_prepare_patch(session)
        verdict_badge = "[REPLAYED] " if (verdict.replayed and "[REPLAYED]" not in verdict.broken_invariant) else ""
        console.print(
            Panel(
                Group(
                    Text(
                        f"Culprit SHA: {session.culprit_sha}\n"
                        f"Subject: {getattr(commit, 'subject', '')}\n"
                        f"Affected Symbol: {verdict.affected_symbol}\n"
                        f"Broken Invariant: {verdict_badge}{verdict.broken_invariant}\n"
                        f"Summary: {verdict.root_cause_summary}\n"
                        f"LLM Budget Used: {session.budget.calls_used}/{session.budget.max_calls}"
                    ),
                    Syntax(diff_text, "diff", theme="monokai", line_numbers=True),
                ),
                title="4. Forensic Verdict",
                border_style="red",
            )
        )
        console.print(
            Panel(
                Group(
                    Text(patch_info.status_note, style="bold green" if patch_info.is_clean else "bold yellow"),
                    Syntax(patch_info.patch_diff or "# manual revert needed", "diff", theme="monokai", line_numbers=True),
                ),
                title="5. Deterministic Revert Patch",
                border_style="blue",
            )
        )
        return 0
    finally:
        await active_backend.close_session(session)


def _register_signal_cleanup(cleanup_dirs: list[Path]) -> None:
    """Register atexit and SIGINT cleanup for ephemeral demo directories."""

    def _cleanup() -> None:
        for path in list(cleanup_dirs):
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)

    atexit.register(_cleanup)
    prev_handler = signal.getsignal(signal.SIGINT)

    def _sigint_handler(signum: int, frame: Any) -> None:
        _cleanup()
        if callable(prev_handler):
            prev_handler(signum, frame)
        else:
            raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGINT, _sigint_handler)
    except ValueError:
        # Ignore when invoked outside the main thread (e.g. test runners).
        pass


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gitnecro",
        description="GitNecro: Forensic Time-Travel Debugger",
    )
    parser.add_argument("--demo-offline", action="store_true", help="Launch offline 40-commit haunted repo demo")
    parser.add_argument("--repo", type=Path, default=None, help="Target git repository path")
    parser.add_argument("--good", dest="good_sha", default=None, help="Baseline good commit SHA or ref")
    parser.add_argument("--error", dest="error_symptom", default="", help="Bug symptom or failing assertion")
    parser.add_argument("--model", dest="model_name", default=None, help="Override pydantic-ai model identifier")
    parser.add_argument("--auto-start", action="store_true", help="Start forensic hunt immediately in TUI")

    subparsers = parser.add_subparsers(dest="command")
    hunt_parser = subparsers.add_parser("hunt", help="Run forensic hunt against a repository")
    hunt_parser.add_argument("--error", dest="hunt_error", required=True, help="Bug symptom or failing assertion")
    hunt_parser.add_argument("--repo", dest="hunt_repo", type=Path, default=None, help="Target git repository path")
    hunt_parser.add_argument("--good", dest="hunt_good", default=None, help="Baseline good commit SHA or ref")
    hunt_parser.add_argument("--demo-offline", dest="hunt_demo_offline", action="store_true", help="Run with cached [REPLAYED] agents")
    hunt_parser.add_argument("--model", dest="hunt_model", default=None, help="Override pydantic-ai model identifier")
    hunt_parser.add_argument("--tui", action="store_true", help="Launch interactive 5-screen Textual TUI instead of headless CLI")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `gitnecro` and `python -m git_necro.tui`."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    cleanup_dirs: list[Path] = []
    _register_signal_cleanup(cleanup_dirs)

    if args.command == "hunt":
        offline = bool(args.hunt_demo_offline or args.demo_offline)
        repo_path = args.hunt_repo or args.repo
        good_sha = args.hunt_good or args.good_sha
        model_name = args.hunt_model or args.model_name
        symptom = args.hunt_error
        cleanup_dir: Path | None = None

        if repo_path is None:
            if offline:
                repo_path, cleanup_dir = prepare_demo_haunted_repo()
                cleanup_dirs.append(cleanup_dir)
            else:
                repo_path = Path.cwd()

        if args.tui:
            app = GitNecroApp(
                repo_path=repo_path,
                offline=offline,
                bug_symptom=symptom,
                good_sha=good_sha,
                model_name=model_name,
                auto_start=True,
                cleanup_dir=cleanup_dir,
            )
            app.run()
            return 0

        return asyncio.run(
            _run_headless_hunt(
                repo_path=repo_path,
                bug_symptom=symptom,
                good_sha=good_sha,
                offline=offline,
                model_name=model_name,
            )
        )

    offline = bool(args.demo_offline)
    repo_path = args.repo
    cleanup_dir = None
    if offline and repo_path is None:
        repo_path, cleanup_dir = prepare_demo_haunted_repo()
        cleanup_dirs.append(cleanup_dir)
    elif repo_path is None:
        repo_path = Path.cwd()

    symptom = args.error_symptom or (DEFAULT_DEMO_SYMPTOM if offline else "")
    app = GitNecroApp(
        repo_path=repo_path,
        offline=offline,
        bug_symptom=symptom,
        good_sha=args.good_sha,
        model_name=args.model_name,
        auto_start=bool(args.auto_start),
        cleanup_dir=cleanup_dir,
    )
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
