# GitNecro — Technical Design Document

## 1. Architecture Thesis
GitNecro implements the **Frankenstein Chimera**: a probabilistic guessing brain (`pydantic-ai`, strictly boundary-capped at `<= 3` calls/session) sewn onto a deterministic proving body (raw `zlib` `.git/objects` Merkle DAG traversal + single reused detached `git worktree` bisection).

```
[1. Intake (CLI/TUI)]
        │
        ▼
[2. dag_plumbing.py] ──► zlib .git/objects + SHA-1 check + packfile fallback ──► First-Parent Spine [0..N-1]
        │
        ▼
[3. agents.py (LLM #1, optional retry #2)] ──► test_repro_necro.py (external to worktree)
        │                                            │
        │◄── Two-Point Gate (HEAD=BAD, good=GOOD) & 3x HEAD Determinism Gate (<30s)
        ▼
[4. bisect_sandbox.py] ──► ONE /tmp/gitnecro-wt-* worktree + PYTHONPATH (<wt>:<wt>/src:site-packages)
        │                    O(log N) binary search, ZERO LLM calls, exit 0->GOOD, 1->BAD, 2/5->SKIP
        ▼
[5. agents.py (LLM #3) + bisect_sandbox.py revert] ──► CulpritVerdict + deterministic git revert diff
        │
        ▼
[6. tui.py] ──► 5-Screen Textual UI + [P] Apply / [U] Undo + `textual serve "gitnecro --demo-offline"`
```

## 2. Module Contracts & Interfaces

### 2.1 `src/git_necro/dag_plumbing.py`
- Exceptions:
  - `UnsupportedObjectFormatError(RuntimeError)`
  - `ObjectIntegrityError(ValueError)`
- Data models:
  - `RawGitObject(sha: str, obj_type: str, size: int, body: bytes, source: Literal["loose", "pack"])`
  - `CommitNode(sha: str, tree_sha: str, parents: tuple[str, ...], author: str, author_timestamp: int, committer: str, message: str, subject: str, source: Literal["loose", "pack"])`
- Functions:
  - `resolve_git_dir(repo_path: Path) -> Path`
  - `check_object_format(repo_path: Path) -> str` (raises `UnsupportedObjectFormatError` on `extensions.objectformat=sha256`)
  - `count_loose_objects(repo_path: Path) -> int`
  - `read_raw_object(repo_path: Path, sha: str) -> RawGitObject`
  - `parse_commit(repo_path: Path, sha: str) -> CommitNode`
  - `resolve_ref(repo_path: Path, ref: str = "HEAD") -> str`
  - `extract_first_parent_spine(repo_path: Path, head_ref: str = "HEAD", good_sha: str | None = None, max_commits: int = 100) -> list[CommitNode]` (ordered oldest -> newest)

### 2.2 `tests/make_haunted_repo.py`
- `HauntedRepoInfo(repo_path: Path, good_sha: str, culprit_sha: str, head_sha: str, commit_shas: tuple[str, ...], loose_object_count: int)`
- `create_haunted_repo(target_dir: Path | str | None = None) -> HauntedRepoInfo`
  - Generates a 40-commit Python e-commerce checkout package (`src/shop_checkout/pricing.py` + `pyproject.toml`) with NO `git gc` so all objects remain loose in `.git/objects`.
  - Commit #17 (`commit_shas[16]`) introduces a bug when `discount_pct > 50` causing integer overflow / negative order total.
  - Commits #18–#40 add unrelated cosmetic/refactor/feature changes so naive `git blame` / `HEAD` inspection is misleading.

### 2.3 `src/git_necro/bisect_sandbox.py`
- Path & Symlink Safety:
  - On macOS, `/tmp` symlinks to `/private/tmp`. Path guards normalize with `os.path.realpath` and require worktree roots to reside strictly under `/tmp/gitnecro-wt-*` (or `/private/tmp/gitnecro-wt-*`).
  - `test_repro_necro.py` is staged outside `<wt>` (e.g., `/tmp/gitnecro-repro-<uuid>/test_repro_necro.py`) so `git clean -fdx` inside `<wt>` never deletes it.
- Environment Inheritance (`FR-4.3`):
  - `resolve_parent_environment(repo_path: Path) -> EnvironmentSpec(python_executable: Path, site_packages: tuple[Path, ...])`
  - Constructs `PYTHONPATH` with `[str(wt), str(wt / "src"), *parent_site_packages]` so `<wt>` and `<wt>/src` precede editable installs in parent `site-packages`.
  - Injects a sitecustomize/runner check verifying `Path(module.__file__).resolve()` starts with `wt.resolve()`.
- Subprocess Execution:
  - `asyncio.create_subprocess_exec(..., shell=False)` exclusively.
  - Maps pytest exit code `0 -> "GOOD"`, `1 -> "BAD"`, `2 | 5 -> "SKIP"`.
- Revert Engine:
  - `generate_revert_patch(culprit_sha: str, target_ref: str = "HEAD") -> RevertPatchResult`
  - Runs `git -C <wt> checkout --detach <target_ref>`, `git -C <wt> clean -fdx`, `git -C <wt> revert --no-commit <culprit_sha>`.
  - Returns clean unified diff or `"manual revert needed"` on conflict, and runs `git -C <primary_repo> apply --check` (read-only).
  - `apply_patch_to_workspace(repo_path: Path, patch_diff: str)` (`git apply`) & `undo_patch_in_workspace(repo_path: Path, patch_diff: str)` (`git apply -R`).

### 2.4 `src/git_necro/agents.py`
- `LLMBudgetTracker(max_calls: int = 3)` enforcing `<= 3` total invocations.
- `ReproducerSynthesis(BaseModel)` and `CulpritVerdict(BaseModel)` via `pydantic-ai`.
- `run_two_point_and_determinism_gate(...)` running `HEAD` (must return `BAD`), `good` (must return `GOOD`), and 3x consecutive `HEAD` runs (< 30s each, all `BAD`).
- `offline: bool` (`--demo-offline`) mode returning deterministic cached outputs tagged with `[REPLAYED]`.

### 2.5 `src/git_necro/tui.py`
- 5-Screen Textual application (`IntakeScreen`, `SanityGateScreen`, `LiveBisectScreen`, `VerdictScreen`, `PatchModalScreen`).
- CLI entry point `gitnecro`:
  - `gitnecro --demo-offline` launches the 5-screen Textual TUI against a fresh 40-commit haunted repo.
  - `gitnecro hunt --error "..." [--repo <path>] [--good <sha>] [--demo-offline]` supports headless/CLI or TUI execution.
  - Compatible with `textual serve "gitnecro --demo-offline"`.
