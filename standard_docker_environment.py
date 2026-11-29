"""Standard isolated Docker execution backend for Ariel tools.

Typical usage:
    env = ExecutionEnvironment(name="sandbox", type="standard-docker", shared=True, default=True)
    manager = DockerEnvironmentManager(workspace_dir=".")
    try:
        output = manager.execute_tool(tool, {"a": 1, "b": 2}, env=env)
    finally:
        manager.close()
"""

from __future__ import annotations

import atexit
from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
import posixpath
import subprocess
import time
from typing import Any, Dict, List, Literal, Optional, Sequence
import weakref

try:
    import docker  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - tested via explicit monkeypatch
    docker = None  # type: ignore[assignment]

from tools import (
    DEFAULT_COMMAND_TIMEOUT,
    DEFAULT_MAX_OUTPUT_CHARS,
    Tool,
    _render_command,
    _truncate_output,
)


STANDARD_DOCKER_IMAGE = "python:3.12-slim"
STANDARD_DOCKER_WORKDIR = "/workspace"
STANDARD_DOCKER_NETWORK = "bridge"
DEFAULT_DOCKER_MEMORY = "512m"
DEFAULT_DOCKER_PIDS_LIMIT = 64
DEFAULT_DOCKER_CPUS = 1.0

_ENV_TYPES = ("native", "standard-docker")
_ENV_ALLOWED_KEYS = frozenset({"name", "type", "shared", "default"})


@dataclass(frozen=True)
class ExecutionEnvironment:
    """Validated declaration for a native or standard-docker tool runtime.

    Why it exists:
        Keeps tool YAML portable by describing *where* tools should run (`native`
        or Ariel's locked `standard-docker` sandbox) without exposing raw Docker
        CLI flags, host paths, or private container names inside `tools.yaml`.

    Attributes:
        name: Unique environment identifier referenced by `Tool.execution_environment`.
        type: Backend type — either `"native"` (host) or `"standard-docker"`.
        shared: For `"standard-docker"`, `True` reuses one background container
            across tool calls; `False` runs each call in a fresh container.
        default: Marks this entry as the registry fallback when a `Tool` omits
            `execution_environment` (at most one entry may set `default=True`).
    """

    name: str
    type: Literal["native", "standard-docker"] = "native"
    shared: bool = True
    default: bool = False

    def __post_init__(self) -> None:
        """Validate `name`, `type`, `shared`, and `default` fields on setup.

        Raises:
            TypeError: If any field has an invalid Python type.
            ValueError: If `name` is blank or `type` is unsupported.
        """
        if not isinstance(self.name, str):
            raise TypeError(
                f"Execution environment name must be a string, got {type(self.name).__name__}."
            )
        cleaned_name = self.name.strip()
        if not cleaned_name:
            raise ValueError("Execution environment name must be a non-empty string.")
        object.__setattr__(self, "name", cleaned_name)

        if not isinstance(self.type, str) or self.type not in _ENV_TYPES:
            raise ValueError(
                f"Unsupported execution environment type {self.type!r} for '{cleaned_name}'. "
                f"Supported types: {_ENV_TYPES}."
            )
        if not isinstance(self.shared, bool):
            raise TypeError(
                f"Execution environment '{cleaned_name}' 'shared' must be a bool, "
                f"got {type(self.shared).__name__}."
            )
        if not isinstance(self.default, bool):
            raise TypeError(
                f"Execution environment '{cleaned_name}' 'default' must be a bool, "
                f"got {type(self.default).__name__}."
            )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this execution environment to a YAML/JSON-ready dict.

        Returns:
            Dictionary containing `name`, `type`, and optional `shared` / `default`.
        """
        payload: Dict[str, Any] = {
            "name": self.name,
            "type": self.type,
        }
        if self.type == "standard-docker":
            payload["shared"] = self.shared
        if self.default:
            payload["default"] = True
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutionEnvironment:
        """Create and validate an `ExecutionEnvironment` from a mapping.

        Args:
            data: Mapping containing `"name"`, `"type"`, and optional `"shared"` / `"default"`.

        Returns:
            Validated `ExecutionEnvironment` instance.

        Raises:
            TypeError: If `data` is not a mapping or field types fail.
            ValueError: If required keys are missing or unknown keys appear.
        """
        if not isinstance(data, Mapping):
            raise TypeError(
                f"Execution environment entry must be a mapping, got {type(data).__name__}."
            )
        unknown = set(data.keys()) - _ENV_ALLOWED_KEYS
        if unknown:
            raise ValueError(
                f"Unsupported execution environment keys: {sorted(unknown)}. "
                f"Allowed keys: {sorted(_ENV_ALLOWED_KEYS)}."
            )
        if "name" not in data:
            raise ValueError("Execution environment entry requires a 'name' field.")
        if "type" not in data:
            raise ValueError(
                f"Execution environment '{data.get('name')}' requires a 'type' field."
            )
        return cls(
            name=data["name"],
            type=data["type"],
            shared=data.get("shared", True),
            default=data.get("default", False),
        )


def _resolve_docker_host_from_context() -> Optional[str]:
    """Read active Docker endpoint from `docker context inspect` when `DOCKER_HOST` is unset.

    Why it exists:
        Setups such as Docker Desktop, Rootless Docker, or Colima configure a
        non-default socket via `docker context`, which `docker.from_env()` does
        not inspect automatically.

    Returns:
        Socket/endpoint URI string if found, otherwise `None`.
    """
    try:
        completed = subprocess.run(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            shell=False,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if completed.returncode != 0:
        return None
    endpoint = (completed.stdout or "").strip()
    return endpoint or None


def _resolve_container_workdir(working_dir: Optional[str]) -> str:
    """Resolve `Tool.working_dir` safely inside `/workspace` inside the container.

    Args:
        working_dir: Optional relative or `/workspace`-rooted working directory.

    Returns:
        Normalized POSIX path inside `/workspace`.

    Raises:
        ValueError: If `working_dir` is blank or escapes `/workspace`.
    """
    if working_dir is None:
        return STANDARD_DOCKER_WORKDIR
    cleaned = working_dir.strip()
    if not cleaned:
        raise ValueError("Docker working_dir cannot be empty.")

    if posixpath.isabs(cleaned):
        resolved = posixpath.normpath(cleaned)
    else:
        resolved = posixpath.normpath(posixpath.join(STANDARD_DOCKER_WORKDIR, cleaned))

    if resolved != STANDARD_DOCKER_WORKDIR and not resolved.startswith(
        f"{STANDARD_DOCKER_WORKDIR}/"
    ):
        raise ValueError(
            f"Docker working_dir must stay inside '{STANDARD_DOCKER_WORKDIR}', got {working_dir!r}."
        )
    return resolved


def _decode_stream(data: Optional[Union[bytes, str]]) -> str:
    """Decode optional container stdout/stderr bytes cleanly into UTF-8 text."""
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return str(data)


def _is_timeout_error(err: BaseException) -> bool:
    """Return `True` when a Docker SDK / requests exception indicates a socket timeout."""
    if isinstance(err, TimeoutError):
        return True
    name = type(err).__name__.lower()
    if "timeout" in name:
        return True
    cause = getattr(err, "__cause__", None) or getattr(err, "__context__", None)
    if cause is not None and cause is not err:
        return _is_timeout_error(cause)
    return False


class DockerEnvironmentManager:
    """Manages container lifecycle and tool execution for `standard-docker` environments.

    Why it exists:
        Keeps all `docker` SDK imports, socket discovery, hardened container
        defaults, keep-alive session tracking, and two-layer timeouts isolated in
        one optional module.

    Attributes:
        workspace_dir: Host workspace path mounted to `/workspace` inside containers.
        image: Standard Docker image used for `standard-docker` environments.
    """

    def __init__(
        self,
        *,
        workspace_dir: Optional[Union[str, os.PathLike]] = None,
        image: str = STANDARD_DOCKER_IMAGE,
    ) -> None:
        """Initialize the Docker manager without starting containers until first use.

        Args:
            workspace_dir: Host directory mounted to `/workspace` (`os.getcwd()` by default).
            image: Container image name (`STANDARD_DOCKER_IMAGE` by default).
        """
        self.workspace_dir: str = str(
            Path(workspace_dir).resolve() if workspace_dir is not None else Path.cwd().resolve()
        )
        self.image: str = image
        self._shared_containers: Dict[str, str] = {}
        self._cached_base_url: Optional[str] = None
        self._context_checked: bool = False

        manager_ref = weakref.ref(self)
        atexit.register(_cleanup_on_exit, manager_ref)

    def _connect_client(self, *, socket_timeout: float) -> Any:
        """Create a connected `DockerClient` with `docker context inspect` fallback."""
        if docker is None:
            raise ImportError(
                "docker package is required for 'standard-docker' execution environments. "
                "Install it with: pip install docker"
            )

        if os.getenv("DOCKER_HOST"):
            client = docker.from_env(timeout=socket_timeout)
            client.ping()
            return client

        if self._cached_base_url:
            client = docker.DockerClient(base_url=self._cached_base_url, timeout=socket_timeout)
            client.ping()
            return client

        try:
            client = docker.from_env(timeout=socket_timeout)
            client.ping()
            return client
        except Exception as first_err:
            if not self._context_checked:
                self._context_checked = True
                self._cached_base_url = _resolve_docker_host_from_context()
            if self._cached_base_url:
                try:
                    fallback_client = docker.DockerClient(
                        base_url=self._cached_base_url,
                        timeout=socket_timeout,
                    )
                    fallback_client.ping()
                    return fallback_client
                except Exception as ctx_err:
                    raise RuntimeError(
                        f"Could not connect to Docker daemon via default socket or context "
                        f"'{self._cached_base_url}': {ctx_err}"
                    ) from ctx_err
            raise RuntimeError(f"Could not connect to Docker daemon: {first_err}") from first_err

    def _base_container_kwargs(self, *, command: List[str], container_workdir: str) -> Dict[str, Any]:
        """Build hardened `containers.run` keyword arguments for `standard-docker`."""
        if not Path(self.workspace_dir).is_dir():
            raise FileNotFoundError(
                f"Workspace directory does not exist for Docker mount: '{self.workspace_dir}'."
            )

        kwargs: Dict[str, Any] = {
            "image": self.image,
            "command": command,
            "detach": True,
            "init": True,
            "working_dir": container_workdir,
            "network_mode": STANDARD_DOCKER_NETWORK,
            "volumes": {
                self.workspace_dir: {
                    "bind": STANDARD_DOCKER_WORKDIR,
                    "mode": "rw",
                }
            },
            "environment": {},
            "cap_drop": ["ALL"],
            "security_opt": ["no-new-privileges:true"],
            "mem_limit": DEFAULT_DOCKER_MEMORY,
            "pids_limit": DEFAULT_DOCKER_PIDS_LIMIT,
            "nano_cpus": int(DEFAULT_DOCKER_CPUS * 1_000_000_000),
        }
        if hasattr(os, "getuid") and hasattr(os, "getgid"):
            kwargs["user"] = f"{os.getuid()}:{os.getgid()}"
        return kwargs

    def _ensure_shared_container(self, client: Any, env_name: str) -> Any:
        """Return the active shared container for `env_name`, starting one if needed."""
        existing_id = self._shared_containers.get(env_name)
        if existing_id is not None:
            try:
                container = client.containers.get(existing_id)
                if getattr(container, "status", None) == "running":
                    return container
                try:
                    container.remove(force=True)
                except Exception:
                    pass
            except Exception:
                pass
            self._shared_containers.pop(env_name, None)

        run_kwargs = self._base_container_kwargs(
            command=["sleep", "infinity"],
            container_workdir=STANDARD_DOCKER_WORKDIR,
        )
        container = client.containers.run(**run_kwargs)
        self._shared_containers[env_name] = container.id
        return container

    def _drop_shared_container(self, client: Any, env_name: str) -> None:
        """Force-remove a shared container after a stalled call or close()."""
        container_id = self._shared_containers.pop(env_name, None)
        if container_id is None:
            return
        try:
            container = client.containers.get(container_id)
            container.remove(force=True)
        except Exception:
            pass

    def execute_tool(
        self,
        tool: Tool,
        args: Optional[Mapping[str, Any]],
        *,
        env: ExecutionEnvironment,
    ) -> Any:
        """Execute `tool` inside the specified `standard-docker` environment.

        Why it exists:
            Provides the isolated runtime counterpart to `Tool.execute()`,
            supporting both `Tool.command` and dotted `"module:func"` Python
            `handler` tools while enforcing two-layer timeouts and output caps.

        Args:
            tool: Validated `Tool` configured with `command` or dotted `handler`.
            args: Optional keyword argument mapping decoded from the LLM call.
            env: Resolved `ExecutionEnvironment` with `type == "standard-docker"`.

        Returns:
            Truncated command output string or deserialized handler return value.

        Raises:
            TypeError: If `args` is invalid or `tool.handler` is an in-memory Python
                callable (which cannot run across a Docker container boundary).
            ValueError: If `tool` has no executor, placeholders are missing, or
                `working_dir` escapes `/workspace`.
            RuntimeError: If Docker fails, command times out, or command exits non-zero.
        """
        if args is not None and not isinstance(args, Mapping):
            raise TypeError(
                f"Tool arguments must be a mapping or None, got {type(args).__name__}."
            )
        kwargs = dict(args) if args is not None else {}

        if tool.command is not None:
            argv = _render_command(tool.command, kwargs)
            is_dotted_handler = False
        elif isinstance(tool.handler, str):
            argv = _build_dotted_handler_argv(tool.handler, kwargs)
            is_dotted_handler = True
        elif callable(tool.handler):
            raise TypeError(
                f"Tool '{tool.name}' uses an in-memory Python callable handler and cannot run "
                f"inside '{env.name}' ({env.type}). Use a dotted 'module:func' handler path, "
                "a CLI 'command', or execution_environment='native'."
            )
        else:
            raise ValueError(
                f"Tool '{tool.name}' has no handler or command configured."
            )

        effective_timeout = (
            float(tool.timeout) if tool.timeout is not None else DEFAULT_COMMAND_TIMEOUT
        )
        effective_limit = (
            tool.max_output_chars
            if tool.max_output_chars is not None
            else DEFAULT_MAX_OUTPUT_CHARS
        )
        container_workdir = _resolve_container_workdir(tool.working_dir)
        wrapped_argv = [
            "timeout",
            "--signal=TERM",
            "--kill-after=2",
            f"{effective_timeout:g}",
            "--",
            *argv,
        ]
        socket_timeout = effective_timeout + 5.0

        client = self._connect_client(socket_timeout=socket_timeout)
        try:
            if env.shared:
                exit_code, stdout_text, stderr_text = self._run_in_shared(
                    client,
                    env_name=env.name,
                    wrapped_argv=wrapped_argv,
                    container_workdir=container_workdir,
                    effective_timeout=effective_timeout,
                )
            else:
                exit_code, stdout_text, stderr_text = self._run_isolated(
                    client,
                    wrapped_argv=wrapped_argv,
                    container_workdir=container_workdir,
                    effective_timeout=effective_timeout,
                    socket_timeout=socket_timeout,
                )
        finally:
            try:
                client.close()
            except Exception:
                pass

        if exit_code != 0:
            raw_detail = (stderr_text or stdout_text).strip()
            detail = _truncate_output(raw_detail, limit=effective_limit) if raw_detail else ""
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(f"Command exited with code {exit_code}{suffix}")

        if is_dotted_handler:
            return _parse_dotted_handler_output(
                stdout_text,
                max_output_chars=tool.max_output_chars,
            )

        output = stdout_text if stdout_text else stderr_text
        return _truncate_output(output, limit=effective_limit)

    def _run_in_shared(
        self,
        client: Any,
        *,
        env_name: str,
        wrapped_argv: List[str],
        container_workdir: str,
        effective_timeout: float,
    ) -> tuple[int, str, str]:
        """Execute `wrapped_argv` inside the session's shared container via `exec_run`."""
        container = self._ensure_shared_container(client, env_name)
        started_at = time.monotonic()
        try:
            exec_res = container.exec_run(
                wrapped_argv,
                workdir=container_workdir,
                demux=True,
                stdin=False,
            )
        except Exception as err:
            if _is_timeout_error(err):
                self._drop_shared_container(client, env_name)
                raise RuntimeError(f"Command timed out after {effective_timeout:g}s") from err
            raise

        elapsed = time.monotonic() - started_at
        exit_code = int(getattr(exec_res, "exit_code", 0) or 0)
        output_pair = getattr(exec_res, "output", (b"", b""))
        stdout_raw, stderr_raw = (
            output_pair if isinstance(output_pair, tuple) and len(output_pair) == 2 else (output_pair, b"")
        )
        if exit_code == 124 or (exit_code == 137 and elapsed >= effective_timeout):
            raise RuntimeError(f"Command timed out after {effective_timeout:g}s")
        return exit_code, _decode_stream(stdout_raw), _decode_stream(stderr_raw)

    def _run_isolated(
        self,
        client: Any,
        *,
        wrapped_argv: List[str],
        container_workdir: str,
        effective_timeout: float,
        socket_timeout: float,
    ) -> tuple[int, str, str]:
        """Execute `wrapped_argv` inside a fresh one-shot container and remove it afterward."""
        run_kwargs = self._base_container_kwargs(
            command=wrapped_argv,
            container_workdir=container_workdir,
        )
        container = client.containers.run(**run_kwargs)
        started_at = time.monotonic()
        try:
            try:
                wait_result = container.wait(timeout=socket_timeout)
            except Exception as err:
                if _is_timeout_error(err):
                    raise RuntimeError(
                        f"Command timed out after {effective_timeout:g}s"
                    ) from err
                raise

            elapsed = time.monotonic() - started_at
            exit_code = int(wait_result.get("StatusCode", 0))
            stdout_text = _decode_stream(container.logs(stdout=True, stderr=False))
            stderr_text = _decode_stream(container.logs(stdout=False, stderr=True))
            if exit_code == 124 or (exit_code == 137 and elapsed >= effective_timeout):
                raise RuntimeError(f"Command timed out after {effective_timeout:g}s")
            return exit_code, stdout_text, stderr_text
        finally:
            try:
                container.remove(force=True)
            except Exception:
                pass

    def close(self) -> None:
        """Stop and remove all shared containers started by this manager."""
        if not self._shared_containers:
            return
        names = list(self._shared_containers.keys())
        try:
            client = self._connect_client(socket_timeout=10.0)
        except Exception:
            self._shared_containers.clear()
            return
        try:
            for env_name in names:
                self._drop_shared_container(client, env_name)
        finally:
            try:
                client.close()
            except Exception:
                pass


def _build_dotted_handler_argv(handler_path: str, args: Dict[str, Any]) -> List[str]:
    """Build container Python argv executing a dotted `"module:func"` handler with JSON args."""
    runner_script = (
        "import importlib, json, sys; "
        "mod_name, attr_path = sys.argv[1].split(':', 1); "
        "target = importlib.import_module(mod_name); "
        "for part in attr_path.split('.'): target = getattr(target, part); "
        "payload = json.loads(sys.argv[2]); "
        "res = target(**payload); "
        "try: encoded = json.dumps({'ok': True, 'result': res}); "
        "except TypeError: encoded = json.dumps({'ok': True, 'result': str(res)}); "
        "sys.stdout.write('\\n' + encoded)"
    )
    return ["python", "-c", runner_script, handler_path, json.dumps(args)]


def _parse_dotted_handler_output(
    stdout_text: str, *, max_output_chars: Optional[int]
) -> Any:
    """Decode JSON result payload returned by `_build_dotted_handler_argv` inside Docker."""
    raw = stdout_text.strip()
    if not raw:
        return None
    # If the Python handler printed extra lines to stdout before our final JSON object,
    # inspect the last line cleanly before failing.
    candidate = raw.splitlines()[-1]
    try:
        envelope = json.loads(candidate)
    except json.JSONDecodeError as err:
        raise RuntimeError(f"Invalid output from containerized handler: {raw}") from err
    result = envelope.get("result") if isinstance(envelope, dict) else envelope
    if max_output_chars is not None and isinstance(result, str):
        return _truncate_output(result, limit=max_output_chars)
    return result


def _cleanup_on_exit(manager_ref: weakref.ReferenceType[DockerEnvironmentManager]) -> None:
    """Best-effort interpreter-exit cleanup for shared containers."""
    manager = manager_ref()
    if manager is not None:
        manager.close()
