"""Isolated ephemeral git worktree sandbox for deterministic O(log N) bisection."""

from __future__ import annotations

import asyncio
import atexit
from dataclasses import dataclass
import inspect
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Literal, Mapping, Protocol, Sequence

if TYPE_CHECKING:
    from git_necro.dag_plumbing import CommitNode  # noqa: F401


class SandboxError(RuntimeError):
    """Raised when sandbox creation, confinement, git worktree ops, or isolation fails."""


class EnvironmentResolutionError(SandboxError):
    """Raised when the parent Python interpreter or site-packages cannot be resolved."""


class CommitLike(Protocol):
    """Structural protocol compatible with dag_plumbing.CommitNode and test dataclasses."""

    @property
    def sha(self) -> str: ...

    @property
    def subject(self) -> str: ...


@dataclass(frozen=True, slots=True)
class EnvironmentSpec:
    """Resolved Python interpreter and site-packages roots for subprocess execution."""

    python_executable: Path
    site_packages: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class EvalResult:
    """Outcome of running the reproduction test at a single historical commit."""

    sha: str
    verdict: Literal["GOOD", "BAD", "SKIP"]
    exit_code: int
    elapsed_seconds: float
    stdout: str
    stderr: str


@dataclass(frozen=True, slots=True)
class BisectStep:
    """Progress snapshot emitted after each binary-search step."""

    step_index: int
    sha: str
    subject: str
    verdict: Literal["GOOD", "BAD", "SKIP"]
    elapsed_seconds: float
    remaining_low: int
    remaining_high: int
    remaining_count: int


@dataclass(frozen=True, slots=True)
class BisectResult:
    """Final result of O(log N) binary search over the first-parent commit spine."""

    culprit: Any | None
    steps: tuple[BisectStep, ...]
    inconclusive_reason: str | None = None


@dataclass(frozen=True, slots=True)
class RevertPatchResult:
    """Candidate revert patch generated inside the detached sandbox worktree."""

    status: Literal["clean", "conflict"]
    diff: str
    message: str
    applies_cleanly_to_primary: bool


_WORKTREE_PREFIX = "gitnecro-wt-"
_REPRO_PREFIX = "gitnecro-repro-"
_ISOLATION_EXIT_CODE = 98
_PYTEST_MISSING_EXIT_CODE = 97

_GIT_ENV_STRIP_VARS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
)

_ALLOWED_PRIMARY_GIT_SUBCOMMANDS: frozenset[tuple[str, str]] = frozenset(
    {
        ("worktree", "add"),
        ("worktree", "remove"),
        ("worktree", "prune"),
        ("apply", "--check"),
        ("rev-parse", "--verify"),
    }
)

# Executed via `python -c _BOOTSTRAP_SCRIPT <wt> <repo> <repro_file> <module_name> [excluded_roots...]`
# so no paths or module names are ever interpolated into Python source code.
_BOOTSTRAP_SCRIPT = """
import importlib
import os
import pathlib
import sys

wt_real = pathlib.Path(os.path.realpath(sys.argv[1]))
repo_real = pathlib.Path(os.path.realpath(sys.argv[2]))
repro_file = sys.argv[3]
module_name = sys.argv[4]
excluded_roots = [pathlib.Path(os.path.realpath(p)) for p in sys.argv[5:] if p]
for prefix in (sys.prefix, sys.base_prefix):
    if prefix:
        excluded_roots.append(pathlib.Path(os.path.realpath(prefix)))

# Enforce <wt> then <wt>/src precedence ahead of any .pth or site-packages entries.
for entry in (str(wt_real / "src"), str(wt_real)):
    while entry in sys.path:
        sys.path.remove(entry)
    sys.path.insert(0, entry)

def _is_under_excluded(path: pathlib.Path) -> bool:
    return any(path == root or path.is_relative_to(root) for root in excluded_roots)

def _find_isolation_violation(mod: object, name: str) -> str | None:
    mod_file = getattr(mod, "__file__", None)
    if mod_file is not None:
        resolved = pathlib.Path(os.path.realpath(mod_file))
        if not resolved.is_relative_to(wt_real):
            return f"{name}:{resolved}"
        return None
    mod_paths = [pathlib.Path(os.path.realpath(p)) for p in getattr(mod, "__path__", ())]
    if not mod_paths or not all(p.is_relative_to(wt_real) for p in mod_paths):
        joined = ",".join(str(p) for p in mod_paths) or "<namespace:empty>"
        return f"{name}:{joined}"
    return None

if module_name:
    try:
        target_mod = importlib.import_module(module_name)
    except (ImportError, SyntaxError) as exc:
        sys.stderr.write(f"GITNECRO_MODULE_IMPORT_SKIP:{module_name}:{exc}\\n")
        sys.stderr.flush()
        sys.exit(2)
    violation = _find_isolation_violation(target_mod, module_name)
    if violation is not None:
        sys.stderr.write(f"GITNECRO_ISOLATION_ERROR:{violation}\\n")
        sys.stderr.flush()
        sys.exit(98)

try:
    import pytest
except ImportError as exc:
    sys.stderr.write(f"GITNECRO_PYTEST_MISSING:{exc}\\n")
    sys.stderr.flush()
    sys.exit(97)

baseline_modules = set(sys.modules.keys())

class _IsolationAuditPlugin:
    def __init__(self) -> None:
        self.violation: str | None = None

    def pytest_sessionfinish(self, session, exitstatus) -> None:
        if module_name and module_name in sys.modules:
            self.violation = _find_isolation_violation(sys.modules[module_name], module_name)
            if self.violation is not None:
                return
        for name, mod in list(sys.modules.items()):
            if mod is None or name in baseline_modules:
                continue
            mod_file = getattr(mod, "__file__", None)
            if not mod_file:
                continue
            resolved = pathlib.Path(os.path.realpath(mod_file))
            if resolved.is_relative_to(wt_real):
                continue
            if resolved.is_relative_to(repo_real) and not _is_under_excluded(resolved):
                self.violation = f"{name}:{resolved}"
                return

audit_plugin = _IsolationAuditPlugin()
rc = int(pytest.main([repro_file, "-q"], plugins=[audit_plugin]))
if audit_plugin.violation is not None:
    sys.stderr.write(f"GITNECRO_ISOLATION_ERROR:{audit_plugin.violation}\\n")
    sys.stderr.flush()
    sys.exit(98)
sys.exit(rc)
"""


def _assert_confined_worktree_path(path: Path, primary_repo: Path | None = None) -> Path:
    """Verify ``path`` resolves strictly to ``/tmp/gitnecro-wt-*`` (or ``/private/tmp/gitnecro-wt-*``).

    Rejects symlink worktree entries, directory traversal outside ``/tmp``,
    the temp root itself, and any path overlapping ``primary_repo``.
    """
    raw = Path(path)
    if not str(raw).strip():
        raise SandboxError("Worktree path cannot be empty.")
    if os.path.islink(raw):
        raise SandboxError(f"Worktree path cannot itself be a symlink: {raw}")

    resolved = Path(os.path.realpath(raw))
    tmp_real = Path(os.path.realpath("/tmp"))
    allowed_parents = {tmp_real, Path("/tmp"), Path("/private/tmp")}

    if resolved in allowed_parents:
        raise SandboxError(f"Worktree path cannot be the temp root itself: {resolved}")
    if resolved.parent not in allowed_parents:
        raise SandboxError(
            f"Worktree path {resolved} must reside directly inside /tmp or /private/tmp."
        )
    if not resolved.name.startswith(_WORKTREE_PREFIX):
        raise SandboxError(
            f"Worktree directory name {resolved.name!r} must start with {_WORKTREE_PREFIX!r}."
        )

    if primary_repo is not None:
        repo_real = Path(os.path.realpath(primary_repo))
        if (
            resolved == repo_real
            or repo_real in resolved.parents
            or resolved in repo_real.parents
        ):
            raise SandboxError(
                f"Worktree path {resolved} must not overlap primary repository {repo_real}."
            )

    return resolved


def map_pytest_exit_code(exit_code: int) -> Literal["GOOD", "BAD", "SKIP"]:
    """Map pytest exit codes: 0 -> GOOD, 1 -> BAD, 2|5 (and others) -> SKIP."""
    if exit_code == 0:
        return "GOOD"
    if exit_code == 1:
        return "BAD"
    return "SKIP"


def _clean_git_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return an environment dictionary stripped of GIT_* overrides so ``-C`` stays authoritative."""
    env = dict(os.environ if base_env is None else base_env)
    for var in _GIT_ENV_STRIP_VARS:
        env.pop(var, None)
    return env


def _probe_python_environment(python_exe: Path) -> tuple[Path, ...]:
    """Validate an interpreter exists/is executable and inspect its site-packages paths."""
    if not python_exe.exists():
        raise EnvironmentResolutionError(
            f"Python interpreter does not exist: {python_exe}. "
            "Verify your virtual environment or sys.executable."
        )
    if not python_exe.is_file():
        raise EnvironmentResolutionError(
            f"Python interpreter path is not an executable file: {python_exe}."
        )
    if not os.access(python_exe, os.X_OK):
        raise EnvironmentResolutionError(
            f"Python interpreter lacks execute permission: {python_exe}."
        )

    probe_code = (
        "import json, site\n"
        "paths = []\n"
        "if hasattr(site, 'getsitepackages'):\n"
        "    paths.extend(site.getsitepackages())\n"
        "if hasattr(site, 'getusersitepackages'):\n"
        "    user_site = site.getusersitepackages()\n"
        "    if user_site:\n"
        "        paths.append(user_site)\n"
        "print(json.dumps(paths))\n"
    )
    try:
        proc = subprocess.run(
            [str(python_exe), "-c", probe_code],
            capture_output=True,
            text=True,
            timeout=10,
            shell=False,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise EnvironmentResolutionError(
            f"Failed to invoke Python interpreter {python_exe}: {exc}"
        ) from exc

    if proc.returncode != 0:
        stderr_snippet = proc.stderr.strip() or "<empty stderr>"
        raise EnvironmentResolutionError(
            f"Python interpreter {python_exe} exited with code {proc.returncode} "
            f"when querying site-packages: {stderr_snippet}"
        )

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise EnvironmentResolutionError(
            f"Could not parse site-packages JSON from {python_exe}: {proc.stdout!r}"
        ) from exc

    if not isinstance(payload, list) or not all(isinstance(item, str) for item in payload):
        raise EnvironmentResolutionError(
            f"Unexpected site-packages payload from {python_exe}: {payload!r}"
        )

    return tuple(Path(p) for p in dict.fromkeys(p for p in payload if p))


def resolve_parent_environment(
    repo_path: Path,
    python_executable: Path | None = None,
) -> EnvironmentSpec:
    """Resolve the active Python interpreter and parent site-packages for ``repo_path``.

    Checks ``repo_path / ".venv" / "bin" / "python"`` first when ``python_executable`` is
    omitted; falls back to ``sys.executable`` if absent or unusable.
    """
    repo = Path(repo_path)
    if python_executable is not None:
        chosen = Path(python_executable)
        site_packages = _probe_python_environment(chosen)
        return EnvironmentSpec(python_executable=chosen, site_packages=site_packages)

    venv_python = repo / ".venv" / "bin" / "python"
    if venv_python.exists():
        try:
            site_packages = _probe_python_environment(venv_python)
            return EnvironmentSpec(python_executable=venv_python, site_packages=site_packages)
        except EnvironmentResolutionError:
            pass

    if not sys.executable:
        raise EnvironmentResolutionError(
            "sys.executable is empty and no usable .venv/bin/python was found in "
            f"{repo}. Pass an explicit python_executable."
        )

    fallback = Path(sys.executable)
    site_packages = _probe_python_environment(fallback)
    return EnvironmentSpec(python_executable=fallback, site_packages=site_packages)


def stage_repro_file(source_code: str, filename: str = "test_repro_necro.py") -> Path:
    """Stage a reproduction pytest file under ``/tmp/gitnecro-repro-*`` outside any worktree."""
    safe_name = Path(filename).name
    if not safe_name or safe_name in {".", ".."}:
        raise SandboxError(f"Invalid repro filename: {filename!r}")
    repro_dir = Path(tempfile.mkdtemp(prefix=_REPRO_PREFIX, dir="/tmp"))
    repro_path = repro_dir / safe_name
    repro_path.write_text(source_code, encoding="utf-8")
    return repro_path


def _find_nearest_untested(
    low: int,
    high: int,
    mid: int,
    evaluated: Mapping[int, EvalResult],
) -> int | None:
    """Return the nearest untested index to ``mid`` within ``[low, high]``, or ``None``."""
    if mid not in evaluated:
        return mid
    max_offset = max(mid - low, high - mid)
    for offset in range(1, max_offset + 1):
        left = mid - offset
        if left >= low and left not in evaluated:
            return left
        right = mid + offset
        if right <= high and right not in evaluated:
            return right
    return None


async def _run_exec(
    cmd: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    input_bytes: bytes | None = None,
    timeout: float | None = None,
) -> tuple[int, bytes, bytes, bool]:
    """Execute a subprocess via ``create_subprocess_exec`` (``shell=False``).

    Returns ``(returncode, stdout_bytes, stderr_bytes, timed_out)``.
    """
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=dict(env) if env is not None else None,
        stdin=asyncio.subprocess.PIPE if input_bytes is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(input=input_bytes),
            timeout=timeout,
        )
        rc = proc.returncode if proc.returncode is not None else -1
        return rc, stdout_bytes, stderr_bytes, False
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        except Exception:
            try:
                await proc.wait()
            except Exception:
                pass
            stdout_bytes, stderr_bytes = b"", b""
        return -1, stdout_bytes, stderr_bytes, True


async def _run_workspace_apply(
    repo_path: Path,
    patch_diff: str,
    *,
    reverse: bool,
) -> tuple[bool, str]:
    """Shared helper for applying or reverse-applying a unified diff in ``repo_path``."""
    repo = Path(repo_path)
    action = "undo" if reverse else "apply"
    if not patch_diff.strip():
        return False, f"Empty patch diff; nothing to {action}."

    args = ["git", "-C", str(repo), "apply"]
    if reverse:
        args.append("-R")
    args.append("-")

    rc, stdout_b, stderr_b, _ = await _run_exec(
        args,
        env=_clean_git_env(),
        input_bytes=patch_diff.encode("utf-8"),
    )
    if rc == 0:
        msg = "Patch undone cleanly in workspace." if reverse else "Patch applied cleanly to workspace."
        return True, msg
    err = stderr_b.decode("utf-8", errors="replace").strip() or stdout_b.decode(
        "utf-8", errors="replace"
    ).strip()
    flag = " -R" if reverse else ""
    return False, err or f"git apply{flag} failed with exit code {rc}."


async def apply_patch_to_workspace(repo_path: Path, patch_diff: str) -> tuple[bool, str]:
    """Apply a unified revert diff to ``repo_path`` via ``git -C <repo> apply -``."""
    return await _run_workspace_apply(repo_path, patch_diff, reverse=False)


async def undo_patch_in_workspace(repo_path: Path, patch_diff: str) -> tuple[bool, str]:
    """Reverse-apply a unified revert diff in ``repo_path`` via ``git -C <repo> apply -R -``."""
    return await _run_workspace_apply(repo_path, patch_diff, reverse=True)


class WorktreeSandbox:
    """Single-worktree isolated sandbox confined to ``/tmp/gitnecro-wt-*``."""

    def __init__(
        self,
        repo_path: Path,
        env_spec: EnvironmentSpec | None = None,
        initial_ref: str = "HEAD",
        default_timeout: float = 30.0,
    ) -> None:
        self.repo_path: Path = Path(repo_path)
        self.env_spec: EnvironmentSpec | None = env_spec
        self.initial_ref: str = initial_ref
        self.default_timeout: float = default_timeout
        self.worktree_path: Path | None = None

        self._atexit_registered: bool = False
        self._prior_sigint_handler: Any = None
        self._our_sigint_handler: Any = None
        self._sigint_installed: bool = False
        self._cleaned: bool = False

    async def __aenter__(self) -> WorktreeSandbox:
        await self.setup()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.cleanup()

    def _assert_wt(self) -> Path:
        if self.worktree_path is None:
            raise SandboxError("WorktreeSandbox has not been set up; call await setup() first.")
        return _assert_confined_worktree_path(self.worktree_path, self.repo_path)

    async def _run_primary_git(
        self,
        subcommand: tuple[str, str],
        *extra_args: str,
        input_bytes: bytes | None = None,
    ) -> tuple[int, str, str]:
        """Run an allowlisted read-only/worktree git command against ``self.repo_path``."""
        if subcommand not in _ALLOWED_PRIMARY_GIT_SUBCOMMANDS:
            raise SandboxError(
                f"Disallowed primary-repo git command {subcommand!r}; "
                "mutations must happen inside the confined /tmp worktree."
            )
        rc, out_b, err_b, _ = await _run_exec(
            ["git", "-C", str(self.repo_path), *subcommand, *extra_args],
            env=_clean_git_env(),
            input_bytes=input_bytes,
        )
        return (
            rc,
            out_b.decode("utf-8", errors="replace"),
            err_b.decode("utf-8", errors="replace"),
        )

    async def _run_wt_git(self, *args: str) -> tuple[int, str, str]:
        """Run a git command strictly inside the confined ``/tmp/gitnecro-wt-*`` worktree."""
        wt_real = self._assert_wt()
        rc, out_b, err_b, _ = await _run_exec(
            ["git", "-C", str(wt_real), *args],
            env=_clean_git_env(),
        )
        return (
            rc,
            out_b.decode("utf-8", errors="replace"),
            err_b.decode("utf-8", errors="replace"),
        )

    def _install_cleanup_hooks(self) -> None:
        if not self._atexit_registered:
            atexit.register(self._cleanup_sync)
            self._atexit_registered = True

        if not self._sigint_installed and threading.current_thread() is threading.main_thread():
            prior = signal.getsignal(signal.SIGINT)
            self._prior_sigint_handler = prior

            def _handle_sigint(signum: int, frame: Any) -> None:
                try:
                    self._cleanup_sync()
                except Exception:
                    pass
                self._restore_sigint_handler()
                if prior is signal.SIG_DFL or prior is signal.default_int_handler:
                    signal.default_int_handler(signum, frame)
                elif callable(prior):
                    prior(signum, frame)

            self._our_sigint_handler = _handle_sigint
            signal.signal(signal.SIGINT, _handle_sigint)
            self._sigint_installed = True

    def _restore_sigint_handler(self) -> None:
        if self._sigint_installed and threading.current_thread() is threading.main_thread():
            try:
                if signal.getsignal(signal.SIGINT) is self._our_sigint_handler:
                    signal.signal(signal.SIGINT, self._prior_sigint_handler)
            except ValueError:
                pass
            finally:
                self._sigint_installed = False
                self._our_sigint_handler = None

    def _unregister_atexit(self) -> None:
        if self._atexit_registered:
            try:
                atexit.unregister(self._cleanup_sync)
            except Exception:
                pass
            self._atexit_registered = False

    def _cleanup_sync(self) -> None:
        """Synchronous best-effort cleanup used by ``atexit`` and ``SIGINT`` hooks."""
        if self._cleaned:
            return
        self._cleaned = True
        wt_path = self.worktree_path
        self.worktree_path = None
        if wt_path is None:
            return

        try:
            wt_real = _assert_confined_worktree_path(wt_path, self.repo_path)
        except SandboxError:
            return

        clean_env = _clean_git_env()
        if self.repo_path.is_dir():
            try:
                subprocess.run(
                    ["git", "-C", str(self.repo_path), "worktree", "remove", "--force", str(wt_real)],
                    capture_output=True,
                    env=clean_env,
                    timeout=10,
                    shell=False,
                    check=False,
                )
            except Exception:
                pass
        shutil.rmtree(wt_real, ignore_errors=True)
        shutil.rmtree(wt_path, ignore_errors=True)
        if self.repo_path.is_dir():
            try:
                subprocess.run(
                    ["git", "-C", str(self.repo_path), "worktree", "prune"],
                    capture_output=True,
                    env=clean_env,
                    timeout=10,
                    shell=False,
                    check=False,
                )
            except Exception:
                pass

    async def setup(self) -> Path:
        """Allocate and attach the single detached ``/tmp/gitnecro-wt-*`` worktree."""
        if self.worktree_path is not None:
            return self._assert_wt()

        if not self.repo_path.is_dir():
            raise SandboxError(f"Primary repository path does not exist: {self.repo_path}")

        if self.env_spec is None:
            self.env_spec = resolve_parent_environment(self.repo_path)

        raw_wt = Path(tempfile.mkdtemp(prefix=_WORKTREE_PREFIX, dir="/tmp"))
        try:
            wt_real = _assert_confined_worktree_path(raw_wt, self.repo_path)
            self.worktree_path = raw_wt
            self._cleaned = False
            self._install_cleanup_hooks()

            rc, _, err = await self._run_primary_git(
                ("worktree", "add"),
                "--detach",
                str(wt_real),
                self.initial_ref,
            )
            if rc != 0:
                raise SandboxError(
                    f"git worktree add failed for {self.repo_path} at {self.initial_ref!r}: {err.strip()}"
                )
            return self.worktree_path
        except Exception:
            await self.cleanup()
            raise

    async def cleanup(self) -> None:
        """Remove and prune the ephemeral worktree and restore signal/atexit hooks."""
        self._restore_sigint_handler()
        self._unregister_atexit()

        if self._cleaned and self.worktree_path is None:
            return
        self._cleaned = True
        wt_path = self.worktree_path
        self.worktree_path = None
        if wt_path is None:
            return

        try:
            wt_real = _assert_confined_worktree_path(wt_path, self.repo_path)
        except SandboxError:
            return

        if self.repo_path.is_dir():
            try:
                await self._run_primary_git(
                    ("worktree", "remove"),
                    "--force",
                    str(wt_real),
                )
            except Exception:
                pass

        shutil.rmtree(wt_real, ignore_errors=True)
        shutil.rmtree(wt_path, ignore_errors=True)

        if self.repo_path.is_dir():
            try:
                await self._run_primary_git(("worktree", "prune"),)
            except Exception:
                pass

    def build_subprocess_env(self, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
        """Build subprocess env with ``PYTHONPATH=<wt>:<wt>/src:<site_packages>:<existing>``."""
        if self.env_spec is None:
            raise SandboxError("EnvironmentSpec is not resolved; call setup() first.")
        wt_real = self._assert_wt()
        env = _clean_git_env(base_env)

        entries: list[str] = [
            str(wt_real),
            str(wt_real / "src"),
            *(str(p) for p in self.env_spec.site_packages),
        ]
        existing_pp = env.get("PYTHONPATH", "")
        if existing_pp:
            entries.extend(part for part in existing_pp.split(os.pathsep) if part)

        deduped = list(dict.fromkeys(part for part in entries if part))
        env["PYTHONPATH"] = os.pathsep.join(deduped)
        return env

    async def evaluate_commit(
        self,
        sha: str,
        repro_file: Path,
        module_name: str | None = None,
        timeout: float | None = None,
    ) -> EvalResult:
        """Check out ``sha`` in the confined worktree, clean untracked files, and run pytest."""
        wt_real = self._assert_wt()
        if self.env_spec is None:
            raise SandboxError("EnvironmentSpec is not resolved; call setup() first.")

        repro_path = Path(repro_file)
        repro_real = Path(os.path.realpath(repro_path))
        if not repro_real.is_file():
            raise SandboxError(f"Repro test file does not exist: {repro_path}")
        if repro_real.is_relative_to(wt_real):
            raise SandboxError(
                f"Repro file {repro_real} must live outside worktree {wt_real} "
                "so `git clean -fdx` cannot delete it."
            )

        rc, _, err = await self._run_wt_git("checkout", "--detach", "--force", sha)
        if rc != 0:
            raise SandboxError(
                f"Failed to check out commit {sha!r} in worktree {wt_real}: {err.strip()}"
            )

        rc, _, err = await self._run_wt_git("clean", "-fdx")
        if rc != 0:
            raise SandboxError(
                f"Failed to clean worktree {wt_real} after checking out {sha!r}: {err.strip()}"
            )

        eval_timeout = self.default_timeout if timeout is None else timeout
        repo_real = Path(os.path.realpath(self.repo_path))
        excluded_roots = [
            *(str(p) for p in self.env_spec.site_packages),
            str(self.repo_path / ".venv"),
            str(repro_real),
        ]

        cmd = [
            str(self.env_spec.python_executable),
            "-c",
            _BOOTSTRAP_SCRIPT,
            str(wt_real),
            str(repo_real),
            str(repro_real),
            module_name or "",
            *excluded_roots,
        ]
        env = self.build_subprocess_env()

        start = time.monotonic()
        proc_rc, stdout_b, stderr_b, timed_out = await _run_exec(
            cmd,
            cwd=wt_real,
            env=env,
            timeout=eval_timeout,
        )
        elapsed = time.monotonic() - start

        stdout_text = stdout_b.decode("utf-8", errors="replace")
        stderr_text = stderr_b.decode("utf-8", errors="replace")

        if timed_out:
            timeout_note = f"Evaluation timed out after {eval_timeout:.2f}s."
            merged_err = f"{stderr_text}\n{timeout_note}".strip()
            return EvalResult(
                sha=sha,
                verdict="SKIP",
                exit_code=-1,
                elapsed_seconds=elapsed,
                stdout=stdout_text,
                stderr=merged_err,
            )

        if proc_rc == _ISOLATION_EXIT_CODE or "GITNECRO_ISOLATION_ERROR:" in stderr_text:
            raise SandboxError(
                f"Sandbox import isolation violated at commit {sha}: {stderr_text.strip()}"
            )

        if proc_rc == _PYTEST_MISSING_EXIT_CODE or "GITNECRO_PYTEST_MISSING:" in stderr_text:
            raise EnvironmentResolutionError(
                f"Configured Python interpreter {self.env_spec.python_executable} "
                f"cannot import pytest: {stderr_text.strip()}"
            )

        verdict = map_pytest_exit_code(proc_rc)
        return EvalResult(
            sha=sha,
            verdict=verdict,
            exit_code=proc_rc,
            elapsed_seconds=elapsed,
            stdout=stdout_text,
            stderr=stderr_text,
        )

    async def run_bisect(
        self,
        spine: Sequence[CommitLike],
        repro_file: Path,
        module_name: str | None = None,
        on_step: Callable[[BisectStep], Awaitable[None] | None] | None = None,
        timeout: float | None = None,
    ) -> BisectResult:
        """Execute O(log N) binary search over ``spine`` (ordered oldest -> newest)."""
        self._assert_wt()
        if not spine:
            return BisectResult(
                culprit=None,
                steps=(),
                inconclusive_reason="Empty commit spine; nothing to bisect.",
            )

        low = 0
        high = len(spine) - 1
        evaluated: dict[int, EvalResult] = {}
        steps: list[BisectStep] = []
        step_counter = 0

        async def _emit(idx: int, res: EvalResult) -> None:
            nonlocal step_counter
            step_counter += 1
            step = BisectStep(
                step_index=step_counter,
                sha=spine[idx].sha,
                subject=spine[idx].subject,
                verdict=res.verdict,
                elapsed_seconds=res.elapsed_seconds,
                remaining_low=low,
                remaining_high=high,
                remaining_count=max(0, high - low + 1),
            )
            steps.append(step)
            if on_step is not None:
                maybe_awaitable = on_step(step)
                if inspect.isawaitable(maybe_awaitable):
                    await maybe_awaitable

        while low <= high:
            if low == high:
                if low in evaluated:
                    break
                res = await self.evaluate_commit(
                    spine[low].sha,
                    repro_file,
                    module_name=module_name,
                    timeout=timeout,
                )
                evaluated[low] = res
                if res.verdict == "GOOD":
                    low += 1
                    await _emit(low - 1, res)
                    break
                await _emit(low, res)
                break

            mid = (low + high) // 2
            idx = _find_nearest_untested(low, high, mid, evaluated)
            if idx is None:
                break

            res = await self.evaluate_commit(
                spine[idx].sha,
                repro_file,
                module_name=module_name,
                timeout=timeout,
            )
            evaluated[idx] = res

            if res.verdict == "GOOD":
                low = idx + 1
            elif res.verdict == "BAD":
                high = idx
            # SKIP leaves [low, high] unchanged and excludes idx from future probes.

            await _emit(idx, res)

        if low > high:
            return BisectResult(
                culprit=None,
                steps=tuple(steps),
                inconclusive_reason="No BAD commit found in spine (evaluated candidates were GOOD).",
            )

        high_eval = evaluated.get(high)
        if high_eval is not None and high_eval.verdict == "BAD":
            if low == high:
                return BisectResult(
                    culprit=spine[high],
                    steps=tuple(steps),
                    inconclusive_reason=None,
                )
            return BisectResult(
                culprit=None,
                steps=tuple(steps),
                inconclusive_reason=(
                    f"Ambiguous boundary: skipped commit(s) remain in range [{low}, {high - 1}] "
                    f"before BAD commit {spine[high].sha[:8]}."
                ),
            )

        return BisectResult(
            culprit=None,
            steps=tuple(steps),
            inconclusive_reason=(
                f"Inconclusive bisection: remaining window [{low}, {high}] contains only SKIP commits."
            ),
        )

    async def generate_revert_patch(
        self,
        culprit_sha: str,
        target_ref: str = "HEAD",
    ) -> RevertPatchResult:
        """Generate a clean unified revert diff for ``culprit_sha`` against ``target_ref`` inside ``<wt>``."""
        wt_real = self._assert_wt()

        # Resolve target_ref against the primary repository so "HEAD" does not
        # resolve to the worktree's leftover detached HEAD from bisection.
        rp_rc, rp_out, rp_err = await self._run_primary_git(
            ("rev-parse", "--verify"),
            f"{target_ref}^{{commit}}",
        )
        if rp_rc != 0 or not rp_out.strip():
            raise SandboxError(
                f"Failed to resolve target_ref {target_ref!r} in primary repo {self.repo_path}: {rp_err.strip()}"
            )
        resolved_target_sha = rp_out.strip()

        rc, _, err = await self._run_wt_git("checkout", "--detach", "--force", resolved_target_sha)
        if rc != 0:
            raise SandboxError(
                f"Failed to checkout target_ref {target_ref!r} in worktree {wt_real}: {err.strip()}"
            )

        rc, _, err = await self._run_wt_git("clean", "-fdx")
        if rc != 0:
            raise SandboxError(
                f"Failed to clean worktree {wt_real}: {err.strip()}"
            )

        rc, _, err = await self._run_wt_git("rev-parse", "--verify", "--quiet", f"{culprit_sha}^{{commit}}")
        if rc != 0:
            raise SandboxError(
                f"Unknown culprit commit SHA {culprit_sha!r} in repository {self.repo_path}."
            )

        rc, _, revert_err = await self._run_wt_git("revert", "--no-commit", culprit_sha)
        if rc != 0 and "is a merge but no -m option was given" in revert_err:
            rc, _, revert_err = await self._run_wt_git(
                "revert", "--no-commit", "-m", "1", culprit_sha
            )

        if rc != 0:
            await self._run_wt_git("revert", "--abort")
            await self._run_wt_git("reset", "--hard", "HEAD")
            await self._run_wt_git("clean", "-fdx")
            return RevertPatchResult(
                status="conflict",
                diff="",
                message="manual revert needed",
                applies_cleanly_to_primary=False,
            )

        diff_rc, diff_text, diff_err = await self._run_wt_git("diff", "HEAD")
        if diff_rc != 0:
            await self._run_wt_git("reset", "--hard", "HEAD")
            await self._run_wt_git("clean", "-fdx")
            raise SandboxError(f"Failed to capture revert diff in {wt_real}: {diff_err.strip()}")

        applies_cleanly = False
        if diff_text.strip():
            check_rc, _, _ = await self._run_primary_git(
                ("apply", "--check"),
                "-",
                input_bytes=diff_text.encode("utf-8"),
            )
            applies_cleanly = check_rc == 0

        await self._run_wt_git("reset", "--hard", "HEAD")
        await self._run_wt_git("clean", "-fdx")

        return RevertPatchResult(
            status="clean",
            diff=diff_text,
            message="clean revert patch generated",
            applies_cleanly_to_primary=applies_cleanly,
        )
