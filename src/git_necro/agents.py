"""Boundary-capped Pydantic AI agents and sanity-gate validation for GitNecro.

Implements the probabilistic guessing brain of GitNecro:
- Strict <= 3 LLM call budget per hunt session (LLMBudgetTracker / LLMBudgetExceededError)
- Structured outputs via pydantic-ai v2.77+ (ReproducerSynthesis, CulpritVerdict)
- Two-Point + 3x HEAD Determinism Sanity Gate with at most 1 retry
- Deterministic offline replay mode (--demo-offline / no-API-key fallback) tagged [REPLAYED]
"""

from __future__ import annotations

import ast
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import inspect
import os
from pathlib import Path
import re
import time
from typing import Any

# Suppress any stdout banner before importing pydantic_ai so Textual TUI rendering stays clean.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models import Model

MAX_LLM_CALLS_PER_SESSION = 3
HEAD_DETERMINISM_RUNS = 3
REPRO_TIMEOUT_SECONDS = 30.0

_API_KEY_ENV_VARS: tuple[tuple[str, str], ...] = (
    ("OPENAI_API_KEY", "openai:gpt-4o-mini"),
    ("ANTHROPIC_API_KEY", "anthropic:claude-3-5-haiku-latest"),
    ("GEMINI_API_KEY", "google:gemini-2.5-flash"),
    ("GOOGLE_API_KEY", "google:gemini-2.5-flash"),
    ("GROQ_API_KEY", "groq:llama-3.3-70b-versatile"),
    ("MISTRAL_API_KEY", "mistral:mistral-small-latest"),
    ("OPENROUTER_API_KEY", "openrouter:openai/gpt-4o-mini"),
)

_CACHED_HAUNTED_REPRODUCER = '''"""[REPLAYED] Deterministic pytest reproducer for shop_checkout discount overflow."""

from shop_checkout.pricing import calculate_order_total


def test_discount_over_50_does_not_turn_negative() -> None:
    """Verify order total stays non-negative and accurate when discount_pct > 50."""
    total = calculate_order_total(10000, 60)
    assert total >= 0, f"Order total turned negative when discount_pct > 50: {total}"
    assert total == 4000, f"Expected 4000 cents for 60% off 10000, got {total}"
'''


class LLMBudgetExceededError(RuntimeError):
    """Raised when a session attempts more than the strict <= 3 LLM calls."""


@dataclass
class LLMBudgetTracker:
    """Tracks and strictly caps LLM invocations per forensic hunt session."""

    max_calls: int = MAX_LLM_CALLS_PER_SESSION
    calls_used: int = 0
    call_log: list[str] = field(default_factory=list)

    @property
    def remaining(self) -> int:
        """Return remaining permitted LLM calls in this session."""
        return max(0, self.max_calls - self.calls_used)

    def record_call(self, stage_name: str) -> int:
        """Record one LLM call or raise LLMBudgetExceededError if budget is exhausted."""
        if self.calls_used >= self.max_calls:
            raise LLMBudgetExceededError(
                f"LLM call budget exceeded ({self.calls_used}/{self.max_calls}); "
                f"refused '{stage_name}'. No more than {self.max_calls} calls allowed per session."
            )
        self.calls_used += 1
        self.call_log.append(stage_name)
        return self.calls_used


class ReproducerSynthesis(BaseModel):
    """Structured pytest reproducer emitted by the Reproducer Agent."""

    test_code: str = Field(description="Standalone valid pytest file content.")
    target_module: str = Field(description="Dotted Python module path under test.")
    rationale: str = Field(description="Concise explanation of the synthesized test invariant.")
    replayed: bool = Field(default=False, description="True when served from offline deterministic cache.")


class CulpritVerdict(BaseModel):
    """Structured forensic explanation emitted by the Archaeologist Agent."""

    broken_invariant: str = Field(description="The program invariant violated by the culprit commit.")
    root_cause_summary: str = Field(description="Concise root-cause analysis tied to the culprit diff.")
    affected_symbol: str = Field(description="Primary module/function/class symbol impacted.")
    confidence: str = Field(description="Confidence rating with brief justification.")
    replayed: bool = Field(default=False, description="True when served from offline deterministic cache.")


class GateCheckResult(BaseModel):
    """Result of the Two-Point + 3x HEAD Determinism Sanity Gate."""

    passed: bool
    head_verdicts: list[str]
    head_elapsed_seconds: list[float]
    good_verdict: str
    retry_used: bool = False
    failure_reason: str | None = None


def load_dotenv_if_present(search_dirs: tuple[Path, ...] | list[Path] | None = None) -> list[Path]:
    """Load KEY=VALUE pairs from ``.env`` files if present without overwriting existing env vars."""
    candidates = list(search_dirs) if search_dirs is not None else [
        Path.cwd(),
        Path(__file__).resolve().parents[2],
    ]
    loaded: list[Path] = []
    seen: set[Path] = set()
    for base_dir in candidates:
        env_path = Path(base_dir) / ".env"
        try:
            resolved = env_path.resolve()
        except OSError:
            resolved = env_path
        if resolved in seen or not env_path.is_file():
            continue
        seen.add(resolved)
        for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
                val = val[1:-1]
            if key:
                os.environ.setdefault(key, val)
        loaded.append(resolved)
    return loaded


def _detect_configured_model() -> str | None:
    """Return a default pydantic-ai model identifier if an API key env var is set."""
    load_dotenv_if_present()
    explicit = os.environ.get("GITNECRO_MODEL", "").strip()
    if explicit:
        return explicit
    for env_var, default_model in _API_KEY_ENV_VARS:
        if os.environ.get(env_var, "").strip():
            return default_model
    return None


def _strip_code_fences(code: str) -> str:
    """Remove outer Markdown triple-backtick fences if an LLM includes them."""
    stripped = code.strip()
    match = re.match(r"^```(?:python|py)?\s*\n(.*?)\n```$", stripped, flags=re.DOTALL)
    if match:
        return match.group(1).strip() + "\n"
    return stripped + ("\n" if stripped and not stripped.endswith("\n") else "")


def _infer_target_module(repo_context: str, diff_text: str = "") -> str:
    """Best-effort module path extraction for fallback/offline responses."""
    combined = f"{repo_context}\n{diff_text}"
    if "shop_checkout" in combined or "calculate_order_total" in combined:
        return "shop_checkout.pricing"
    py_path_match = re.search(r"(?:src/)?([a-zA-Z_][a-zA-Z0-9_]*(?:/[a-zA-Z_][a-zA-Z0-9_]*)*)\.py", combined)
    if py_path_match:
        return py_path_match.group(1).replace("/", ".")
    return "repro_target"


def _build_custom_offline_reproducer(bug_symptom: str, repo_context: str, feedback: str | None) -> ReproducerSynthesis:
    """Build valid pytest code tagged [REPLAYED] when offline mode receives a custom context."""
    module_name = _infer_target_module(repo_context)
    safe_symptom = bug_symptom.replace('"', "'").strip() or "unspecified regression"
    code = f'''"""[REPLAYED] Offline fallback pytest reproducer for {module_name}."""

import importlib


def test_repro_offline_symptom() -> None:
    """[REPLAYED] Offline deterministic check for: {safe_symptom}."""
    mod = importlib.import_module("{module_name}")
    assert mod is not None
'''
    # Guarantee generated fallback code is always valid Python syntax.
    try:
        ast.parse(code)
    except SyntaxError:
        code = (
            '"""[REPLAYED] Offline fallback pytest reproducer."""\n\n\n'
            "def test_repro_offline_symptom() -> None:\n"
            "    assert True\n"
        )
    prefix = "[REPLAYED] Retry offline reproducer" if feedback else "[REPLAYED] Offline reproducer"
    return ReproducerSynthesis(
        test_code=code,
        target_module=module_name,
        rationale=f"{prefix} for custom repository context ({module_name}): {safe_symptom[:140]}",
        replayed=True,
    )


class ForensicAgents:
    """Boundary-capped Reproducer and Archaeologist agents."""

    def __init__(
        self,
        offline: bool = False,
        model_name: str | Model | None = None,
        budget: LLMBudgetTracker | None = None,
    ) -> None:
        self.budget = budget if budget is not None else LLMBudgetTracker()
        self.requested_offline = offline
        self._explicit_model: str | Model | None = model_name

        if offline:
            self.offline = True
            self.model_name: str | Model | None = None
        elif isinstance(model_name, Model) or model_name == "test":
            self.offline = False
            self.model_name = model_name
        else:
            configured = _detect_configured_model()
            if configured is None:
                # Auto-fall back cleanly when no external LLM credentials are present.
                self.offline = True
                self.model_name = None
            else:
                self.offline = False
                self.model_name = model_name or configured

    async def synthesize_reproducer(
        self,
        bug_symptom: str,
        repo_context: str,
        feedback: str | None = None,
    ) -> ReproducerSynthesis:
        """Synthesize a standalone pytest reproducer (consumes 1 LLM budget call)."""
        stage = "synthesize_reproducer_retry" if feedback else "synthesize_reproducer"
        self.budget.record_call(stage)

        if self.offline:
            combined = f"{bug_symptom}\n{repo_context}".lower()
            is_haunted = (
                "shop_checkout" in combined
                or "calculate_order_total" in combined
                or "discount" in combined
                or not repo_context.strip()
            )
            if is_haunted:
                retry_note = " (retry after gate feedback)" if feedback else ""
                return ReproducerSynthesis(
                    test_code=_CACHED_HAUNTED_REPRODUCER,
                    target_module="shop_checkout.pricing",
                    rationale=(
                        f"[REPLAYED] Deterministic offline reproducer{retry_note} verifying "
                        "shop_checkout.pricing.calculate_order_total(10000, 60) >= 0 and == 4000."
                    ),
                    replayed=True,
                )
            return _build_custom_offline_reproducer(bug_symptom, repo_context, feedback)

        assert self.model_name is not None
        agent: Agent[None, ReproducerSynthesis] = Agent(
            self.model_name,
            output_type=ReproducerSynthesis,
            defer_model_check=True,
            instructions=(
                "You are GitNecro's Reproducer Agent. Inspect the repository context at HEAD and "
                "emit a minimal, fast, deterministic standalone pytest file (`test_code`) that "
                "passes (exit 0) when healthy and fails (exit 1) when the described bug manifests. "
                "Do not write subprocess calls or flaky sleeps. Target the exact Python module."
            ),
        )
        prompt_parts = [
            f"Bug symptom:\n{bug_symptom}",
            f"HEAD repository context:\n{repo_context}",
        ]
        if feedback:
            prompt_parts.append(
                "Previous reproducer FAILED the Two-Point & 3x Determinism Sanity Gate. "
                f"Fix the test based on this diagnostic feedback:\n{feedback}"
            )
        result = await agent.run("\n\n".join(prompt_parts))
        output = result.output
        return ReproducerSynthesis(
            test_code=_strip_code_fences(output.test_code),
            target_module=output.target_module,
            rationale=output.rationale,
            replayed=False,
        )

    async def explain_culprit(
        self,
        culprit_sha: str,
        commit_subject: str,
        diff_text: str,
        bug_symptom: str,
    ) -> CulpritVerdict:
        """Explain the empirically bisected culprit commit (consumes 1 LLM budget call)."""
        self.budget.record_call("explain_culprit")

        if self.offline:
            short_sha = culprit_sha[:8]
            combined = f"{commit_subject}\n{diff_text}\n{bug_symptom}".lower()
            if "discount" in combined or "calculate_order_total" in combined or "shop_checkout" in combined:
                return CulpritVerdict(
                    broken_invariant=(
                        "[REPLAYED] Non-negative order total invariant violated when discount_pct > 50"
                    ),
                    root_cause_summary=(
                        f"[REPLAYED] Commit {short_sha} ('{commit_subject}') introduced a buggy "
                        "discount calculation branch / integer sign inversion in "
                        "`shop_checkout.pricing.calculate_order_total` when `discount_pct > 50`, "
                        "turning the returned order total negative instead of computing "
                        "`subtotal * (100 - discount_pct) // 100`."
                    ),
                    affected_symbol="shop_checkout.pricing.calculate_order_total",
                    confidence="high (replayed forensic match)",
                    replayed=True,
                )

            target_mod = _infer_target_module("", diff_text)
            return CulpritVerdict(
                broken_invariant=f"[REPLAYED] Behavioral invariant violated for symptom: {bug_symptom[:100]}",
                root_cause_summary=(
                    f"[REPLAYED] Bisection isolated commit {short_sha} ('{commit_subject}') as the "
                    "earliest commit failing the validated reproducer."
                ),
                affected_symbol=target_mod,
                confidence="medium (replayed)",
                replayed=True,
            )

        assert self.model_name is not None
        agent: Agent[None, CulpritVerdict] = Agent(
            self.model_name,
            output_type=CulpritVerdict,
            defer_model_check=True,
            instructions=(
                "You are GitNecro's Archaeologist Agent. Given the empirically bisected culprit "
                "commit SHA, subject, unified diff, and user bug symptom, state the exact broken "
                "invariant, root cause summary, affected symbol, and confidence."
            ),
        )
        prompt = (
            f"Culprit SHA: {culprit_sha}\n"
            f"Commit subject: {commit_subject}\n"
            f"Bug symptom: {bug_symptom}\n\n"
            f"Unified diff:\n{diff_text}"
        )
        result = await agent.run(prompt)
        output = result.output
        return CulpritVerdict(
            broken_invariant=output.broken_invariant,
            root_cause_summary=output.root_cause_summary,
            affected_symbol=output.affected_symbol,
            confidence=output.confidence,
            replayed=False,
        )


async def _evaluate_commit_on_sandbox(
    sandbox: Any,
    sha: str,
    repro_file: Path,
    *,
    timeout_seconds: float = REPRO_TIMEOUT_SECONDS,
    target_module: str | None = None,
) -> tuple[str, float]:
    """Invoke the sandbox's single-commit evaluation method and normalize (verdict, elapsed)."""
    candidate_names = ("evaluate_commit", "run_reproducer", "test_commit", "run_commit", "evaluate")
    fn = None
    for name in candidate_names:
        fn = getattr(sandbox, name, None)
        if callable(fn):
            break
    if fn is None:
        raise AttributeError(
            "Sandbox object does not expose an evaluate_commit/run_reproducer/test_commit method."
        )

    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {}
    if "timeout_seconds" in sig.parameters:
        kwargs["timeout_seconds"] = timeout_seconds
    elif "timeout" in sig.parameters:
        kwargs["timeout"] = timeout_seconds
    if target_module is not None and target_module != "repro_target":
        if "module_name" in sig.parameters:
            kwargs["module_name"] = target_module
        elif "target_module" in sig.parameters:
            kwargs["target_module"] = target_module

    start = time.monotonic()
    raw = fn(sha, repro_file, **kwargs)
    if inspect.isawaitable(raw):
        raw = await raw
    measured = time.monotonic() - start

    if isinstance(raw, str):
        return raw.upper(), measured
    if isinstance(raw, tuple) and len(raw) >= 2:
        return str(raw[0]).upper(), float(raw[1])
    if isinstance(raw, dict):
        verdict = str(raw.get("verdict") or raw.get("status") or "SKIP").upper()
        elapsed = float(raw.get("elapsed_seconds") or raw.get("elapsed") or measured)
        return verdict, elapsed

    verdict = str(getattr(raw, "verdict", None) or getattr(raw, "status", "SKIP")).upper()
    elapsed_val = getattr(raw, "elapsed_seconds", None)
    if elapsed_val is None:
        elapsed_val = getattr(raw, "elapsed", None)
    elapsed = float(elapsed_val) if elapsed_val is not None else measured
    return verdict, elapsed


def _assert_external_repro_dir(sandbox: Any, repro_dir: Path) -> None:
    """Ensure test_repro_necro.py is staged outside the ephemeral worktree."""
    wt_attr = getattr(sandbox, "worktree_path", None) or getattr(sandbox, "wt_path", None)
    if wt_attr is None:
        return
    wt_real = Path(os.path.realpath(wt_attr))
    repro_real = Path(os.path.realpath(repro_dir))
    if repro_real == wt_real or wt_real in repro_real.parents:
        raise ValueError(
            f"repro_dir ({repro_real}) must reside OUTSIDE worktree ({wt_real}) "
            "so git clean -fdx never deletes test_repro_necro.py."
        )


async def _emit_gate_event(
    callback: Callable[[str, dict[str, Any]], Awaitable[None] | None] | None,
    event_type: str,
    payload: dict[str, Any],
) -> None:
    """Safely invoke an optional sync/async progress callback."""
    if callback is None:
        return
    res = callback(event_type, payload)
    if inspect.isawaitable(res):
        await res


async def run_two_point_and_determinism_gate(
    sandbox: Any,
    head_sha: str,
    good_sha: str,
    repro_file: Path,
    *,
    target_module: str | None = None,
    retry_used: bool = False,
    timeout_seconds: float = REPRO_TIMEOUT_SECONDS,
    on_gate_event: Callable[[str, dict[str, Any]], Awaitable[None] | None] | None = None,
) -> GateCheckResult:
    """Run the Two-Point (good=GOOD, HEAD=BAD) & 3x HEAD Determinism Sanity Gate."""
    good_verdict, good_elapsed = await _evaluate_commit_on_sandbox(
        sandbox,
        good_sha,
        repro_file,
        timeout_seconds=timeout_seconds,
        target_module=target_module,
    )
    await _emit_gate_event(
        on_gate_event,
        "good_checked",
        {"sha": good_sha, "verdict": good_verdict, "elapsed": good_elapsed},
    )

    head_verdicts: list[str] = []
    head_elapsed_seconds: list[float] = []
    for run_idx in range(1, HEAD_DETERMINISM_RUNS + 1):
        verdict, elapsed = await _evaluate_commit_on_sandbox(
            sandbox,
            head_sha,
            repro_file,
            timeout_seconds=timeout_seconds,
            target_module=target_module,
        )
        head_verdicts.append(verdict)
        head_elapsed_seconds.append(elapsed)
        await _emit_gate_event(
            on_gate_event,
            "head_checked",
            {
                "run": run_idx,
                "total_runs": HEAD_DETERMINISM_RUNS,
                "sha": head_sha,
                "verdict": verdict,
                "elapsed": elapsed,
            },
        )

    failures: list[str] = []
    if good_verdict != "GOOD":
        failures.append(
            f"Baseline good commit {good_sha[:8]} returned '{good_verdict}' instead of 'GOOD'."
        )
    elif good_elapsed > timeout_seconds:
        failures.append(
            f"Baseline good commit {good_sha[:8]} exceeded {timeout_seconds:.1f}s ({good_elapsed:.2f}s)."
        )

    if any(v != "BAD" for v in head_verdicts) or len(head_verdicts) != HEAD_DETERMINISM_RUNS:
        failures.append(
            f"HEAD ({head_sha[:8]}) 3x determinism check failed: verdicts={head_verdicts} (expected 3x BAD)."
        )
    if any(t > timeout_seconds for t in head_elapsed_seconds):
        failures.append(
            f"HEAD ({head_sha[:8]}) exceeded {timeout_seconds:.1f}s timeout: timings={head_elapsed_seconds}."
        )

    passed = len(failures) == 0
    return GateCheckResult(
        passed=passed,
        head_verdicts=head_verdicts,
        head_elapsed_seconds=head_elapsed_seconds,
        good_verdict=good_verdict,
        retry_used=retry_used,
        failure_reason=None if passed else " ".join(failures),
    )


async def run_validated_repro_synthesis(
    sandbox: Any,
    head_sha: str,
    good_sha: str,
    bug_symptom: str,
    repo_context: str,
    agents: ForensicAgents,
    repro_dir: Path,
    *,
    on_gate_event: Callable[[str, dict[str, Any]], Awaitable[None] | None] | None = None,
) -> tuple[ReproducerSynthesis, Path, GateCheckResult]:
    """Synthesize test_repro_necro.py externally and validate via Two-Point + 3x Gate (max 1 retry)."""
    repro_dir = Path(repro_dir)
    _assert_external_repro_dir(sandbox, repro_dir)
    repro_dir.mkdir(parents=True, exist_ok=True)
    repro_file = repro_dir / "test_repro_necro.py"

    synthesis = await agents.synthesize_reproducer(
        bug_symptom=bug_symptom,
        repo_context=repo_context,
    )
    repro_file.write_text(synthesis.test_code, encoding="utf-8")
    await _emit_gate_event(
        on_gate_event,
        "synthesized",
        {"synthesis": synthesis, "retry_used": False, "calls_used": agents.budget.calls_used},
    )

    gate_result = await run_two_point_and_determinism_gate(
        sandbox,
        head_sha=head_sha,
        good_sha=good_sha,
        repro_file=repro_file,
        target_module=synthesis.target_module,
        retry_used=False,
        on_gate_event=on_gate_event,
    )

    if gate_result.passed:
        return synthesis, repro_file, gate_result

    # At most 1 self-correction retry inside the strict <= 3 LLM call cap.
    synthesis = await agents.synthesize_reproducer(
        bug_symptom=bug_symptom,
        repo_context=repo_context,
        feedback=gate_result.failure_reason or "Sanity gate did not produce GOOD at baseline and 3x BAD at HEAD.",
    )
    repro_file.write_text(synthesis.test_code, encoding="utf-8")
    await _emit_gate_event(
        on_gate_event,
        "synthesized",
        {"synthesis": synthesis, "retry_used": True, "calls_used": agents.budget.calls_used},
    )

    gate_result = await run_two_point_and_determinism_gate(
        sandbox,
        head_sha=head_sha,
        good_sha=good_sha,
        repro_file=repro_file,
        target_module=synthesis.target_module,
        retry_used=True,
        on_gate_event=on_gate_event,
    )
    return synthesis, repro_file, gate_result
