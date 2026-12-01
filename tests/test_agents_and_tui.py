"""Unit, async Textual TUI, and end-to-end tests for agents.py and tui.py."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

try:
    from tests.make_haunted_repo import create_haunted_repo
except ImportError:
    _TESTS_DIR = str(Path(__file__).resolve().parent)
    if _TESTS_DIR not in sys.path:
        sys.path.insert(0, _TESTS_DIR)
    from make_haunted_repo import create_haunted_repo

import pytest

from git_necro import agents, dag_plumbing, tui
from git_necro.agents import (
    CulpritVerdict,
    ForensicAgents,
    GateCheckResult,
    LLMBudgetExceededError,
    LLMBudgetTracker,
    ReproducerSynthesis,
    run_validated_repro_synthesis,
)
from git_necro.tui import (
    DEFAULT_DEMO_SYMPTOM,
    BisectStepView,
    ForensicSessionState,
    GitNecroApp,
    IntakeScreen,
    LiveBisectScreen,
    PatchModalScreen,
    PatchResultInfo,
    RepoIntakeSnapshot,
    SanityGateScreen,
    VerdictScreen,
    _run_headless_hunt,
)


def test_pydantic_ai_banner_suppressed() -> None:
    """PYDANTIC_AI_NO_BANNER must be set to '1' so Textual TUI stdout is never polluted."""
    assert os.environ.get("PYDANTIC_AI_NO_BANNER") == "1"


def test_llm_budget_tracker_hard_cap() -> None:
    """LLMBudgetTracker enforces <= 3 calls and raises LLMBudgetExceededError on the 4th."""
    tracker = LLMBudgetTracker()
    assert tracker.max_calls == 3
    assert tracker.calls_used == 0
    assert tracker.remaining == 3

    assert tracker.record_call("repro_initial") == 1
    assert tracker.record_call("repro_retry") == 2
    assert tracker.record_call("culprit_verdict") == 3
    assert tracker.calls_used == 3
    assert tracker.remaining == 0
    assert tracker.call_log == ["repro_initial", "repro_retry", "culprit_verdict"]

    with pytest.raises(LLMBudgetExceededError):
        tracker.record_call("illegal_fourth_call")

    assert tracker.calls_used == 3
    assert len(tracker.call_log) == 3


@pytest.mark.asyncio
async def test_offline_mode_replayed_tags_and_budget() -> None:
    """Offline mode returns deterministic [REPLAYED] outputs and still honors <= 3 call cap."""
    budget = LLMBudgetTracker()
    fa = ForensicAgents(offline=True, budget=budget)

    repro = await fa.synthesize_reproducer(
        bug_symptom=DEFAULT_DEMO_SYMPTOM,
        repo_context="src/shop_checkout/pricing.py: def calculate_order_total(subtotal_cents, discount_pct):",
    )
    assert repro.replayed is True
    assert "[REPLAYED]" in repro.rationale
    assert repro.target_module == "shop_checkout.pricing"
    assert "calculate_order_total(10000, 60)" in repro.test_code
    assert "4000" in repro.test_code
    ast.parse(repro.test_code)

    custom_repro = await fa.synthesize_reproducer(
        bug_symptom="Unexpected None in custom formatter",
        repo_context="src/my_custom/formatter.py: def fmt(x): return str(x)",
    )
    assert custom_repro.replayed is True
    assert "[REPLAYED]" in custom_repro.rationale
    ast.parse(custom_repro.test_code)

    verdict = await fa.explain_culprit(
        culprit_sha="1ded2f94170b93e331208184f6cb45b565d6448d",
        commit_subject="feat(pricing): fast-path discount",
        diff_text="- return subtotal * (100 - discount_pct) // 100\n+ return subtotal * (50 - discount_pct) // 100",
        bug_symptom=DEFAULT_DEMO_SYMPTOM,
    )
    assert verdict.replayed is True
    assert "[REPLAYED]" in verdict.broken_invariant
    assert "[REPLAYED]" in verdict.root_cause_summary
    assert budget.calls_used == 3

    with pytest.raises(LLMBudgetExceededError):
        await fa.explain_culprit("abc", "subj", "diff", "err")


@pytest.mark.asyncio
async def test_auto_offline_fallback_without_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """ForensicAgents(offline=False) auto-falls back to offline=True when no API key is configured."""
    monkeypatch.setattr(agents, "load_dotenv_if_present", lambda *a, **kw: [])
    for env_var in (
        "GITNECRO_MODEL",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GROQ_API_KEY",
        "MISTRAL_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(env_var, raising=False)

    fa = ForensicAgents(offline=False)
    assert fa.offline is True
    repro = await fa.synthesize_reproducer(DEFAULT_DEMO_SYMPTOM, "shop_checkout.pricing")
    assert repro.replayed is True
    assert "[REPLAYED]" in repro.rationale


def test_dotenv_loader_and_gemini_model_string(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """load_dotenv_if_present parses .env files and GEMINI_API_KEY resolves to google:gemini-2.5-flash."""
    from pydantic_ai.models import infer_model

    for env_var in (
        "GITNECRO_MODEL",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    ):
        monkeypatch.delenv(env_var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nexport GEMINI_API_KEY="fake-test-key"\n', encoding="utf-8")

    loaded = agents.load_dotenv_if_present([tmp_path])
    assert env_file.resolve() in loaded
    assert os.environ.get("GEMINI_API_KEY") == "fake-test-key"

    detected = agents._detect_configured_model()
    assert detected == "google:gemini-2.5-flash"
    model = infer_model(detected)
    assert model is not None


@pytest.mark.asyncio
async def test_online_pydantic_ai_test_model_path() -> None:
    """Online path uses pydantic_ai.Agent(..., output_type=..., defer_model_check=True) cleanly."""
    fa = ForensicAgents(offline=False, model_name="test")
    assert fa.offline is False

    repro = await fa.synthesize_reproducer("bug", "context")
    assert isinstance(repro, ReproducerSynthesis)
    assert repro.replayed is False

    verdict = await fa.explain_culprit("1234abcd" * 5, "subj", "diff", "bug")
    assert isinstance(verdict, CulpritVerdict)
    assert verdict.replayed is False
    assert fa.budget.calls_used == 2


class _FakeGateSandbox:
    """Deterministic fake sandbox for testing Two-Point + 3x Determinism Gate and retry logic."""

    def __init__(self, responses_by_sha: dict[str, list[str]], worktree_path: Path) -> None:
        self.responses_by_sha = {k: list(v) for k, v in responses_by_sha.items()}
        self.worktree_path = worktree_path
        self.calls: list[tuple[str, Path]] = []

    async def evaluate_commit(
        self,
        sha: str,
        repro_file: Path,
        module_name: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        assert repro_file.is_file()
        self.calls.append((sha, repro_file))
        queue = self.responses_by_sha[sha]
        verdict = queue.pop(0) if len(queue) > 1 else queue[0]
        return {"verdict": verdict, "elapsed_seconds": 0.05}


@pytest.mark.asyncio
async def test_validated_repro_synthesis_gate_and_single_retry(tmp_path: Path) -> None:
    """Sanity gate retries at most once on flaky HEAD runs and rejects repro_dir inside worktree."""
    wt_dir = tmp_path / "wt"
    wt_dir.mkdir()
    repro_dir = tmp_path / "repro_external"

    # Attempt 1: good=GOOD, HEAD=[BAD, GOOD, BAD] (flaky!) -> triggers 1 retry
    # Attempt 2: good=GOOD, HEAD=[BAD, BAD, BAD] -> passes!
    sandbox = _FakeGateSandbox(
        responses_by_sha={
            "good1111": ["GOOD", "GOOD"],
            "head2222": ["BAD", "GOOD", "BAD", "BAD", "BAD", "BAD"],
        },
        worktree_path=wt_dir,
    )
    fa = ForensicAgents(offline=True)
    synthesis, repro_file, gate = await run_validated_repro_synthesis(
        sandbox,
        head_sha="head2222",
        good_sha="good1111",
        bug_symptom=DEFAULT_DEMO_SYMPTOM,
        repo_context="shop_checkout.pricing",
        agents=fa,
        repro_dir=repro_dir,
    )
    assert gate.passed is True
    assert gate.retry_used is True
    assert gate.good_verdict == "GOOD"
    assert gate.head_verdicts == ["BAD", "BAD", "BAD"]
    assert fa.budget.calls_used == 2
    assert repro_file == repro_dir / "test_repro_necro.py"
    assert repro_file.is_file()
    assert synthesis.replayed is True

    # Ensure repro_dir inside worktree is blocked
    with pytest.raises(ValueError, match="OUTSIDE worktree"):
        await run_validated_repro_synthesis(
            sandbox,
            head_sha="head2222",
            good_sha="good1111",
            bug_symptom=DEFAULT_DEMO_SYMPTOM,
            repo_context="shop_checkout.pricing",
            agents=ForensicAgents(offline=True),
            repro_dir=wt_dir / "nested",
        )


@pytest.mark.asyncio
async def test_validated_repro_synthesis_stops_after_one_retry(tmp_path: Path) -> None:
    """When both attempts fail sanity gate, stops after 1 retry (<= 2 calls) and returns passed=False."""
    wt_dir = tmp_path / "wt"
    wt_dir.mkdir()
    repro_dir = tmp_path / "repro_external"
    sandbox = _FakeGateSandbox(
        responses_by_sha={
            "good1111": ["BAD", "BAD"],
            "head2222": ["BAD", "BAD", "BAD", "BAD", "BAD", "BAD"],
        },
        worktree_path=wt_dir,
    )
    fa = ForensicAgents(offline=True)
    _, _, gate = await run_validated_repro_synthesis(
        sandbox,
        head_sha="head2222",
        good_sha="good1111",
        bug_symptom=DEFAULT_DEMO_SYMPTOM,
        repo_context="shop_checkout.pricing",
        agents=fa,
        repro_dir=repro_dir,
    )
    assert gate.passed is False
    assert gate.retry_used is True
    assert fa.budget.calls_used == 2
    assert gate.failure_reason is not None


@dataclass
class _FakeCommit:
    sha: str
    subject: str
    author: str = "Haunted Author <haunted@gitnecro.dev>"
    author_timestamp: int = 1768651200


class _FakeTUIBackend:
    """In-memory backend driving all 5 Textual screens deterministically in run_test()."""

    def __init__(self, repo_path: Path, clean_patch: bool = True) -> None:
        self.repo_path = repo_path
        self.clean_patch = clean_patch
        self.applied_calls: list[str] = []
        self.undone_calls: list[str] = []
        self.closed = False
        self.commits = [
            _FakeCommit(sha=f"{idx:040x}", subject=f"commit #{idx}")
            for idx in range(1, 41)
        ]

    async def inspect_repo(self, repo_path: Path, good_sha: str | None = None) -> RepoIntakeSnapshot:
        return RepoIntakeSnapshot(
            repo_path=repo_path,
            head_sha=self.commits[-1].sha,
            good_sha=good_sha or self.commits[0].sha,
            loose_object_count=194,
            spine_commits=self.commits,
            integrity_verified=True,
        )

    async def open_session(self, session: ForensicSessionState) -> None:
        if session.agents is None:
            session.agents = ForensicAgents(offline=session.offline, budget=session.budget)

    async def close_session(self, session: ForensicSessionState) -> None:
        self.closed = True

    async def run_sanity_gate(
        self,
        session: ForensicSessionState,
        on_gate_event: Any = None,
    ) -> tuple[ReproducerSynthesis, Path, GateCheckResult]:
        await self.open_session(session)
        assert session.agents is not None
        syn = await session.agents.synthesize_reproducer(
            bug_symptom=session.bug_symptom,
            repo_context="shop_checkout.pricing.calculate_order_total",
        )
        session.synthesis = syn
        if on_gate_event:
            await on_gate_event("synthesized", {"synthesis": syn, "retry_used": False})
            await on_gate_event("good_checked", {"sha": session.good_sha, "verdict": "GOOD", "elapsed": 0.04})
            for run in (1, 2, 3):
                await on_gate_event("head_checked", {"run": run, "verdict": "BAD", "elapsed": 0.05})
        gate = GateCheckResult(
            passed=True,
            head_verdicts=["BAD", "BAD", "BAD"],
            head_elapsed_seconds=[0.05, 0.05, 0.05],
            good_verdict="GOOD",
            retry_used=False,
        )
        session.gate_result = gate
        repro_path = Path("/tmp/gitnecro-fake-repro/test_repro_necro.py")
        session.repro_file = repro_path
        return syn, repro_path, gate

    async def run_bisect(
        self,
        session: ForensicSessionState,
        on_step: Any = None,
    ) -> str:
        steps = [
            BisectStepView(1, self.commits[19].sha, "refactor(checkout): cosmetic #20", "BAD", 0.03, 0, 19, 20),
            BisectStepView(2, self.commits[9].sha, "chore(pricing): step 10", "GOOD", 0.03, 10, 19, 10),
            BisectStepView(3, self.commits[14].sha, "chore(pricing): step 15", "GOOD", 0.03, 15, 19, 5),
            BisectStepView(4, self.commits[16].sha, "feat(pricing): bulk discount fast-path", "BAD", 0.03, 15, 16, 2),
            BisectStepView(5, self.commits[15].sha, "chore(pricing): step 16", "GOOD", 0.03, 16, 16, 1),
        ]
        for step in steps:
            session.bisect_steps.append(step)
            if on_step:
                await on_step(step)
        culprit = self.commits[16].sha
        session.culprit_sha = culprit
        return culprit

    async def explain_and_prepare_patch(
        self,
        session: ForensicSessionState,
    ) -> tuple[Any, str, CulpritVerdict, PatchResultInfo]:
        assert session.agents is not None
        culprit_commit = self.commits[16]
        culprit_commit.subject = "feat(pricing): bulk discount fast-path"
        session.culprit_commit = culprit_commit
        diff_text = (
            "--- a/src/shop_checkout/pricing.py\n"
            "+++ b/src/shop_checkout/pricing.py\n"
            "@@ -5,2 +5,4 @@\n"
            "+    if discount_pct > 50:\n"
            "+        return subtotal_cents * (50 - discount_pct) // 100\n"
        )
        session.culprit_diff = diff_text
        verdict = await session.agents.explain_culprit(
            culprit_sha=session.culprit_sha,
            commit_subject=culprit_commit.subject,
            diff_text=diff_text,
            bug_symptom=session.bug_symptom,
        )
        session.culprit_verdict = verdict
        if self.clean_patch:
            patch_info = PatchResultInfo(
                patch_diff=(
                    "--- a/src/shop_checkout/pricing.py\n"
                    "+++ b/src/shop_checkout/pricing.py\n"
                    "@@ -5,4 +5,2 @@\n"
                    "-    if discount_pct > 50:\n"
                    "-        return subtotal_cents * (50 - discount_pct) // 100\n"
                ),
                is_clean=True,
                applies_cleanly=True,
                status_note="clean revert patch generated",
            )
        else:
            patch_info = PatchResultInfo(
                patch_diff="",
                is_clean=False,
                applies_cleanly=False,
                status_note="manual revert needed",
            )
        session.revert_patch = patch_info
        return culprit_commit, diff_text, verdict, patch_info

    async def apply_patch(self, repo_path: Path, patch_diff: str) -> str:
        self.applied_calls.append(patch_diff)
        return "Patch cleanly applied."

    async def undo_patch(self, repo_path: Path, patch_diff: str) -> str:
        self.undone_calls.append(patch_diff)
        return "Patch cleanly undone."


@pytest.mark.asyncio
async def test_textual_five_screens_and_patch_apply_undo(tmp_path: Path) -> None:
    """Async Textual pilot traverses all 5 screens and triggers [P] Apply and [U] Undo."""
    backend = _FakeTUIBackend(tmp_path, clean_patch=True)
    app = GitNecroApp(
        repo_path=tmp_path,
        offline=True,
        auto_advance=False,
        backend=backend,
    )

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()

        # Screen 1: IntakeScreen
        assert isinstance(app.screen, IntakeScreen)
        symptom_input = app.screen.query_one("#symptom-input")
        assert symptom_input.value == DEFAULT_DEMO_SYMPTOM
        assert app.session.loose_object_count == 194
        assert app.session.integrity_verified is True

        # Start hunt via Enter -> transitions to Screen 2: SanityGateScreen
        await pilot.press("enter")
        for _ in range(10):
            await pilot.pause()
            if isinstance(app.screen, SanityGateScreen) and app.session.gate_result is not None:
                break
        assert isinstance(app.screen, SanityGateScreen)
        assert app.session.gate_result is not None
        assert app.session.gate_result.passed is True
        assert app.session.budget.calls_used == 1

        # Advance to Screen 3: LiveBisectScreen
        await pilot.click("#to-bisect-btn")
        for _ in range(10):
            await pilot.pause()
            if isinstance(app.screen, LiveBisectScreen) and app.session.culprit_verdict is not None:
                break
        assert isinstance(app.screen, LiveBisectScreen)
        table = app.screen.query_one("#bisect-table")
        assert table.row_count == 5
        assert app.session.budget.calls_used == 2  # 1 repro + 1 verdict, 0 during bisect!

        # Advance to Screen 4: VerdictScreen
        await pilot.click("#to-verdict-btn")
        for _ in range(10):
            await pilot.pause()
            if isinstance(app.screen, VerdictScreen):
                break
        assert isinstance(app.screen, VerdictScreen)
        assert app.session.culprit_verdict is not None
        assert app.session.culprit_verdict.replayed is True
        assert "[REPLAYED]" in app.session.culprit_verdict.root_cause_summary

        # Open Screen 5: PatchModalScreen via 'p'
        await pilot.press("p")
        await pilot.pause()
        assert isinstance(app.screen, PatchModalScreen)

        # Press [P] Apply inside modal
        await pilot.press("p")
        for _ in range(10):
            await pilot.pause()
            if app.session.patch_applied:
                break
        assert app.session.patch_applied is True
        assert len(backend.applied_calls) == 1
        assert "[APPLIED]" in app.session.patch_status_message

        # Press [U] Undo inside modal
        await pilot.press("u")
        for _ in range(10):
            await pilot.pause()
            if not app.session.patch_applied:
                break
        assert app.session.patch_applied is False
        assert len(backend.undone_calls) == 1
        assert "[UNDONE]" in app.session.patch_status_message

        # Escape dismisses modal cleanly back to VerdictScreen
        await pilot.press("escape")
        await pilot.pause()
        assert isinstance(app.screen, VerdictScreen)

    assert backend.closed is True


@pytest.mark.asyncio
async def test_patch_modal_manual_revert_warning(tmp_path: Path) -> None:
    """Conflict patch renders 'manual revert needed' warning and refuses blind auto-apply."""
    backend = _FakeTUIBackend(tmp_path, clean_patch=False)
    app = GitNecroApp(
        repo_path=tmp_path,
        offline=True,
        auto_advance=True,
        stage_delay=0.0,
        auto_start=True,
        backend=backend,
    )

    async with app.run_test(size=(120, 40)) as pilot:
        for _ in range(20):
            await pilot.pause()
            if isinstance(app.screen, VerdictScreen):
                break
        assert isinstance(app.screen, VerdictScreen)

        await pilot.press("v")
        await pilot.pause()
        assert isinstance(app.screen, PatchModalScreen)

        await pilot.press("p")
        await pilot.pause()
        assert app.session.patch_applied is False
        assert "manual revert needed" in app.session.patch_status_message.lower()
        assert len(backend.applied_calls) == 0


@pytest.mark.asyncio
async def test_end_to_end_headless_hunt_and_workspace_patch_apply_undo() -> None:
    """Full end-to-end headless hunt on the 40-commit haunted repo + [P] Apply / [U] Undo."""
    from git_necro import bisect_sandbox

    demo_dir = Path(tempfile.mkdtemp(prefix="gitnecro-e2e-", dir="/tmp"))
    try:
        info = create_haunted_repo(demo_dir / "haunted")
        rc = await _run_headless_hunt(
            repo_path=info.repo_path,
            bug_symptom=DEFAULT_DEMO_SYMPTOM,
            good_sha=info.good_sha,
            offline=True,
            model_name=None,
        )
        assert rc == 0

        # Verify revert patch applies cleanly and undoes cleanly in primary repo without touching HEAD ref.
        async with bisect_sandbox.WorktreeSandbox(info.repo_path) as sb:
            revert_res = await sb.generate_revert_patch(info.culprit_sha, target_ref=info.head_sha)
            assert revert_res.status == "clean"
            assert revert_res.applies_cleanly_to_primary is True

            ok_apply, _ = await bisect_sandbox.apply_patch_to_workspace(info.repo_path, revert_res.diff)
            assert ok_apply is True

            # Verify bug is fixed in patched workspace!
            pricing_file = info.repo_path / "src" / "shop_checkout" / "pricing.py"
            ns: dict[str, Any] = {}
            exec(pricing_file.read_text(encoding="utf-8"), ns)
            assert ns["calculate_order_total"](10000, 60) == 4000

            ok_undo, _ = await bisect_sandbox.undo_patch_in_workspace(info.repo_path, revert_res.diff)
            assert ok_undo is True

            # Primary workspace status must be clean after undo and HEAD unchanged.
            status = subprocess.check_output(
                ["git", "-C", str(info.repo_path), "status", "--porcelain"],
                text=True,
            ).strip()
            assert status == ""
            head_after = dag_plumbing.resolve_ref(info.repo_path, "HEAD")
            assert head_after == info.head_sha
    finally:
        shutil.rmtree(demo_dir, ignore_errors=True)


@pytest.mark.asyncio
async def test_kiro_governance_summary_and_intake_panel(tmp_path: Path) -> None:
    """IntakeScreen dynamically loads .kiro/ specs, steering rules, and enabled hooks."""
    # 1. Verify live repo .kiro/ summary
    repo_root = Path(__file__).resolve().parents[1]
    live_gov = tui.load_kiro_governance_summary(kiro_dir=repo_root / ".kiro")
    assert "forensic-debugger" in live_gov.spec_label
    assert "All Milestones Verified" in live_gov.spec_label
    assert "git-internals-rules.md" in live_gov.steering_rules
    assert "agent-safety.md" in live_gov.steering_rules
    assert "property-tests-on-save" in live_gov.armed_hooks
    assert "spec-sync-kiro-tracking" in live_gov.armed_hooks

    # 2. Verify dynamic parsing of partial progress and disabled hooks
    custom_kiro = tmp_path / ".kiro"
    (custom_kiro / "specs" / "custom-spec").mkdir(parents=True)
    (custom_kiro / "specs" / "custom-spec" / "tasks.md").write_text(
        "- [x] Task one\n- [ ] Task two\n", encoding="utf-8"
    )
    (custom_kiro / "steering").mkdir()
    (custom_kiro / "steering" / "custom-rule.md").write_text("# rule\n", encoding="utf-8")
    (custom_kiro / "hooks").mkdir()
    (custom_kiro / "hooks" / "enabled-hook.kiro.hook").write_text(
        '{"enabled": true, "name": "Enabled"}', encoding="utf-8"
    )
    (custom_kiro / "hooks" / "disabled-hook.kiro.hook").write_text(
        '{"enabled": false, "name": "Disabled"}', encoding="utf-8"
    )
    custom_gov = tui.load_kiro_governance_summary(kiro_dir=custom_kiro)
    assert custom_gov.spec_label == "Spec: custom-spec [1/2 Tasks Complete]"
    assert custom_gov.steering_rules == ("custom-rule.md",)
    assert custom_gov.armed_hooks == ("enabled-hook",)

    # 3. Verify IntakeScreen mounts and renders #intake-kiro panel cleanly
    backend = _FakeTUIBackend(tmp_path)
    app = GitNecroApp(
        repo_path=tmp_path,
        offline=True,
        auto_advance=False,
        stage_delay=0.0,
        auto_start=False,
        backend=backend,
    )
    async with app.run_test(size=(120, 44)) as pilot:
        await pilot.pause()
        assert isinstance(app.screen, IntakeScreen)
        kiro_widget = app.screen.query_one("#intake-kiro", tui.Static)
        from io import StringIO
        from rich.console import Console

        buf = StringIO()
        Console(file=buf, width=120).print(kiro_widget.content)
        panel_text = buf.getvalue()
        assert "Kiro Governance & Contracts" in panel_text
        assert "forensic-debugger" in panel_text
        assert "git-internals-rules.md" in panel_text
        assert "agent-safety.md" in panel_text
        assert "property-tests-on-save" in panel_text
        assert "spec-sync-kiro-tracking" in panel_text
        svg = app.export_screenshot()
        assert "forensic-debugger" in svg
