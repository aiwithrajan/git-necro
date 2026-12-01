# GitNecro: Forensic Time-Travel Debugger

> **A Probabilistic Guessing Brain Sewn onto a Deterministic Proving Body** — Exhuming Culprit Commits from Raw `.git/objects`

GitNecro stitches a 2005-era deterministic content-addressed Merkle DAG engine (raw `zlib`-compressed `.git/objects` + isolated `git worktree` bisection) to 2026 boundary-capped structured-output agents (`pydantic-ai`), strictly isolating LLM inference to test synthesis (max 1 retry) and final culprit explanation (`<= 3` calls/session) while keeping $O(\log N)$ binary search 100% deterministic.

---

## Quickstart

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"

# 1. Offline 5-screen Textual TUI demo (40-commit haunted checkout repo + [REPLAYED] agents)
gitnecro --demo-offline

# 2. Browser-accessible terminal UI via textual serve
textual serve "gitnecro --demo-offline"

# 3. Headless CLI forensic hunt (offline demo)
gitnecro hunt --demo-offline --error "Order total turns negative when discount_pct > 50 during checkout"

# 4. Run against a live repository (auto-loads .env or exported API keys)
# Supported env vars: GEMINI_API_KEY, GOOGLE_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, GITNECRO_MODEL
gitnecro hunt --repo /path/to/repo --error "Failing behavior or traceback"
```

---

## Built with Kiro (Spec-Driven Development, Steering, Hooks & PBT)

GitNecro is governed end-to-end by root `.kiro/` contracts, surfaced live inside the **Kiro Governance & Contracts** panel on Screen 1 (`IntakeScreen`) of the Textual TUI:

| Kiro Capability | `.kiro/` Artifact | Enforced Code Modules & Verification |
| :--- | :--- | :--- |
| **Spec-Driven Requirements** | [`.kiro/specs/forensic-debugger/requirements.md`](.kiro/specs/forensic-debugger/requirements.md) | Defines `FR-1`..`FR-6` & `NFR-1`..`NFR-4`: raw `zlib` parsing, `sha256` rejection, packfile fallback, Two-Point & 3x `HEAD` Determinism Gates, `PYTHONPATH` isolation (`FR-4.3`), 5-screen Textual TUI, and `--demo-offline`. |
| **Architecture & Contracts** | [`.kiro/specs/forensic-debugger/design.md`](.kiro/specs/forensic-debugger/design.md) | Defines typed interfaces and boundaries across [`dag_plumbing.py`](src/git_necro/dag_plumbing.py), [`bisect_sandbox.py`](src/git_necro/bisect_sandbox.py), [`agents.py`](src/git_necro/agents.py), [`tui.py`](src/git_necro/tui.py), and [`tests/make_haunted_repo.py`](tests/make_haunted_repo.py). |
| **Milestone Progression** | [`.kiro/specs/forensic-debugger/tasks.md`](.kiro/specs/forensic-debugger/tasks.md) | Tracks spec-driven checkboxes across Milestones 0–3; read dynamically at TUI startup into `IntakeScreen`. |
| **Git Internals Steering** | [`.kiro/steering/git-internals-rules.md`](.kiro/steering/git-internals-rules.md) | Enforces direct `zlib.decompress` + SHA-1 verification (`'<type> <size>\0' + body`), `extensions.objectformat=sha256` erroring, `git cat-file` packfile fallback, `parents[0]` spine traversal, and zero primary-repo `checkout`/`reset` in [`dag_plumbing.py`](src/git_necro/dag_plumbing.py) & [`tests/test_dag_plumbing.py`](tests/test_dag_plumbing.py). |
| **Agent Safety Steering** | [`.kiro/steering/agent-safety.md`](.kiro/steering/agent-safety.md) | Enforces `LLMBudgetTracker` (`<= 3` calls/session, 0 inside bisect) in [`agents.py`](src/git_necro/agents.py), `shell=False` subprocess execution, `/tmp/gitnecro-wt-*` path guards, `<wt>`/`<wt>/src` `PYTHONPATH` precedence + `module.__file__` assertion, and `atexit`/`SIGINT`/`finally` cleanup in [`bisect_sandbox.py`](src/git_necro/bisect_sandbox.py) & [`tests/test_bisect_sandbox.py`](tests/test_bisect_sandbox.py). |
| **Automated Test Hook** | [`.kiro/hooks/property-tests-on-save.kiro.hook`](.kiro/hooks/property-tests-on-save.kiro.hook) | `fileEdited` hook executing `.venv/bin/pytest tests/test_properties.py -v` whenever `dag_plumbing.py` or `bisect_sandbox.py` changes. |
| **Spec-Sync Hook** | [`.kiro/hooks/spec-sync-kiro-tracking.kiro.hook`](.kiro/hooks/spec-sync-kiro-tracking.kiro.hook) | Verifies `.kiro/` remains unignored and tracked in Git whenever specs or tasks are edited. |
| **Property-Based Testing** | [`tests/test_properties.py`](tests/test_properties.py) | Hypothesis tests generating arbitrary commit histories (including dirty working trees and untracked files) and asserting primary `HEAD` ref, `HEAD^{tree}` hash, and full working-tree contents remain bit-for-bit identical before and after bisection + revert diff generation. |

---

## Verification

```bash
# Run full test suite (unit, async Textual TUI, and Hypothesis property tests)
.venv/bin/pytest -v

# Run property-based zero-mutation suite alone
.venv/bin/pytest tests/test_properties.py -v
```
