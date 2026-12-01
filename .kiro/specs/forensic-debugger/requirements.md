# GitNecro — Forensic Time-Travel Debugger Requirements

## 1. Overview
GitNecro fuses a deterministic 2005-era Merkle DAG engine (raw `zlib`-compressed `.git/objects` parsing and isolated `git worktree` binary search) with boundary-capped 2026 probabilistic structured-output agents (`pydantic-ai`).

## 2. Functional Requirements

### FR-1: Bug Intake & Baseline Resolution
- **FR-1.1 Symptom Ingestion**: Accept a natural-language bug description, stacktrace, or failing assertion via CLI (`gitnecro hunt --error "..."`) or Screen 1 of the Textual TUI.
- **FR-1.2 Baseline Selection**: Accept an optional `--good <sha>`; if omitted, resolve the earliest reachable commit in the active search window (default: up to 100 first-parent commits).

### FR-2: Raw `.git/objects` Merkle DAG Plumbing
- **FR-2.1 Loose Object Decoding**: `src/git_necro/dag_plumbing.py` MUST read `.git/objects/<2-hex>/<38-hex>` directly via `zlib.decompress`, parse `<type> <size>\0<body>`, verify SHA-1 digest integrity against the object path, and extract `tree`, `parent`, `author`, `committer`, and commit message metadata.
- **FR-2.2 SHA-256 Detection**: Detect `extensions.objectformat=sha256` in `.git/config` and raise a clear `UnsupportedObjectFormatError` before traversal.
- **FR-2.3 Packfile Fallback**: When target objects reside in `.git/objects/pack/*.pack` rather than loose files, seamlessly fall back to `git cat-file` (`shell=False`) without interrupting graph traversal.
- **FR-2.4 First-Parent Spine Extraction**: For histories with merge commits, build a deterministic first-parent spine ordered oldest-to-newest for $O(\log N)$ binary search.

### FR-3: Autonomous Reproduction Synthesis & Validation Gates
- **FR-3.1 Test Generation**: The Reproducer Agent inspects relevant source files at `HEAD` and emits a standalone `pytest` file (`test_repro_necro.py`) returning exit code `0` when healthy and `1` when the bug manifests.
- **FR-3.2 Two-Point Sanity Gate**: Prior to bisection, execute `test_repro_necro.py` against both `HEAD` (must fail, exit `1`) and baseline `good` (must pass, exit `0`). Allow at most 1 self-correction retry before reporting an inconclusive baseline.
- **FR-3.3 Reproducer Determinism Gate**: Generated tests MUST complete within 30 seconds at `HEAD` and run 3 consecutive times at `HEAD`. Disagreements (flakiness) trigger re-synthesis within the FR-3.2 retry budget.

### FR-4: Single Reused Worktree & Environment Inheritance
- **FR-4.1 Single Ephemeral Worktree**: Allocate ONE detached `git worktree` per session under `/tmp/gitnecro-wt-*`, advancing candidates via `git -C <wt> checkout --detach <sha>` and `git -C <wt> clean -fdx`. Never execute `git checkout` or `git reset` in the user's primary working tree.
- **FR-4.2 External Repro File**: Store generated `test_repro_necro.py` OUTSIDE `<wt>` so `git clean -fdx` never deletes it.
- **FR-4.3 Environment Inheritance & Import Isolation**: Resolve the parent project's active `sys.executable` and `site-packages`. Prepend `<wt>` and `<wt>/src` BEFORE parent `site-packages` on `PYTHONPATH` so editable installs never shadow the worktree checkout, and assert imported target `module.__file__` starts with `<wt>`.
- **FR-4.4 Exit Code Mapping & Live Streaming**: Map pytest exit codes `0 -> GOOD`, `1 -> BAD`, `2 | 5 -> SKIP`. Stream each bisection step asynchronously (`SHA`, `subject`, `verdict`, `elapsed`, remaining range).

### FR-5: Forensic Verdict & Deterministic Revert Patching
- **FR-5.1 Root-Cause Explanation**: The Archaeologist Agent inspects the empirically verified culprit commit's unified diff and outputs a structured `CulpritVerdict` identifying the broken invariant.
- **FR-5.2 Deterministic Revert Patch**: Generate the candidate revert patch inside the worktree checked out at `HEAD` via `git revert --no-commit <culprit_sha>` + `git diff`, returning a clean unified diff or `"manual revert needed"` on conflict, and validate against the user's workspace via `git apply --check`. Support `[P]` Apply (`git apply`) and `[U]` Undo (`git apply -R`).

### FR-6: 5-Screen Textual Terminal UI & Offline Demo
- **FR-6.1 Screen Inventory**:
  1. Intake (bug prompt, repo path, raw `zlib` loose object count, baseline SHA, commit count)
  2. Sanity Gate (syntax-highlighted `pytest` code, 3x `HEAD` determinism status, baseline pass verdict, retry indicator)
  3. Live Bisect (live-updating table of SHA, subject, `GOOD`/`BAD`/`SKIP`, elapsed time, shrinking candidate range)
  4. Verdict (culprit SHA, author/timestamp, highlighted diff hunk, Archaeologist summary)
  5. Patch (`[P]` Apply / `[U]` Undo modal, unified revert diff preview, confirmation banner)
- **FR-6.2 `--demo-offline` & Browser Serve**: Bundle a deterministic 40-commit haunted Python e-commerce checkout generator (`tests/make_haunted_repo.py`) where commit #17 introduces an integer overflow/negative total bug when `discount_pct > 50`, and cached `[REPLAYED]` agent responses so `textual serve "gitnecro --demo-offline"` works end-to-end without API keys.

## 3. Non-Functional Requirements
- **NFR-1 Working-Tree Safety**: Zero `git checkout` or `git reset` commands in the user's primary repository; verified by Hypothesis property tests checking `HEAD` tree hash and ref invariance. Mandatory worktree cleanup in `finally` / `atexit` / `SIGINT`.
- **NFR-2 LLM Budget**: Strict hard cap of `<= 3` LLM calls per session (1 initial reproducer + max 1 retry + 1 culprit verdict). Zero LLM calls inside the bisect loop.
- **NFR-3 Subprocess Hygiene**: All subprocesses execute with `shell=False` (`asyncio.create_subprocess_exec` / `subprocess.run`), with path guards confining temp worktrees to `/tmp/gitnecro-wt-*`.
