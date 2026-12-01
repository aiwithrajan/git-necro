# Steering Rule: Agent Safety, Subprocess Hygiene & Sandbox Isolation

1. **Strict LLM Boundary (`<= 3` Calls/Session)**:
   - Total LLM invocations per hunt session MUST NEVER exceed `3` (1 initial reproducer + at most 1 self-correction retry + 1 culprit root-cause explanation).
   - ZERO LLM calls are permitted inside the `O(log N)` binary search bisection loop.
2. **Subprocess Hygiene (`shell=False`)**:
   - All Git and test subprocess calls MUST use `asyncio.create_subprocess_exec` or `subprocess.run` with `shell=False` and explicit argument arrays. Never interpolate shell strings.
3. **Confined Worktree Path Guards**:
   - Ephemeral worktrees MUST be allocated strictly inside `/tmp/gitnecro-wt-*` (resolving macOS `/private/tmp` symlinks safely) with ONE worktree per session.
   - `test_repro_necro.py` MUST live outside `<wt>` so `git -C <wt> clean -fdx` cannot wipe it.
4. **Environment Inheritance & Editable Install Guard**:
   - Prepend `<wt>` and `<wt>/src` BEFORE parent `site-packages` on `PYTHONPATH`.
   - Assert imported repo `module.__file__` resolves inside `<wt>` so editable installs in the parent environment never leak into historical commit evaluation.
5. **Mandatory Cleanup**:
   - Always clean up ephemeral `/tmp/gitnecro-wt-*` worktrees and temporary repro files inside `try...finally`, `atexit`, and `SIGINT` signal handlers.
6. **Offline Determinism**:
   - `--demo-offline` MUST work with zero network access or API keys and visibly tag replayed model outputs with `[REPLAYED]`.
