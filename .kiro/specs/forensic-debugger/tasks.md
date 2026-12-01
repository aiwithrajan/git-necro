# GitNecro — Implementation Tasks

## Milestone 0: `.kiro/` Scaffolding & Environment
- [x] Initialize Git repository and Python 3.11 virtual environment via `uv`
- [x] Author `.kiro/specs/forensic-debugger/requirements.md`, `design.md`, and `tasks.md`
- [x] Author `.kiro/steering/git-internals-rules.md` and `.kiro/steering/agent-safety.md`
- [x] Author `.kiro/hooks/` automated test and spec-sync hooks

## Milestone 1: Core Plumbing, Isolated Sandbox & Haunted Demo Repo (Phase 1)
- [x] Implement `tests/make_haunted_repo.py` (40-commit loose `.git/objects` repo, commit #17 `discount_pct > 50` negative total bug)
- [x] Implement `src/git_necro/dag_plumbing.py` (raw `zlib` parser, SHA-1 header check, `sha256` detection, `git cat-file` packfile fallback, first-parent spine)
- [x] Implement `src/git_necro/bisect_sandbox.py` (single `/tmp/gitnecro-wt-*` worktree, external repro file, `<wt>`/`<wt>/src` `PYTHONPATH` precedence, `module.__file__` assertion, exit code mapping, `git revert --no-commit` unified diff engine, `atexit`/`SIGINT`/`finally` cleanup)
- [x] Implement `tests/test_properties.py` (Hypothesis property-based test proving primary repo `HEAD` ref and tree hash zero-mutation invariance)

## Milestone 2: Boundary Agents & 5-Screen Textual TUI (Phase 2)
- [x] Implement `src/git_necro/agents.py` (Pydantic AI structured outputs, `<= 3` LLM call hard cap, Two-Point & 3x Determinism Sanity Gate with max 1 retry, `--demo-offline` `[REPLAYED]` cache)
- [x] Implement `src/git_necro/tui.py` (5-screen Textual app: Intake with raw `zlib` object count, Sanity Gate, Live Bisect convergence timeline, Culprit Verdict, `[P]` Apply / `[U]` Undo patch modal, `textual serve "gitnecro --demo-offline"`)

## Milestone 3: Verification & Final Kiroween Polish
- [x] Run full unit, integration, and Hypothesis property test suites (`pytest`)
- [x] Verify `gitnecro --demo-offline` end-to-end and `textual serve` compatibility
- [x] Update all task checkboxes and commit `.kiro/` + source cleanly
