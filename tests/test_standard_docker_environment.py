"""Unit tests for `standard_docker_environment.py` (with mocked `docker` SDK)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import standard_docker_environment
from standard_docker_environment import (
    DEFAULT_DOCKER_MEMORY,
    DEFAULT_DOCKER_PIDS_LIMIT,
    DockerEnvironmentManager,
    ExecutionEnvironment,
    STANDARD_DOCKER_IMAGE,
    STANDARD_DOCKER_NETWORK,
    STANDARD_DOCKER_WORKDIR,
    _resolve_container_workdir,
)
from tools import Tool


class _FakeContainer:
    """Lightweight test double for a `docker` SDK container object."""

    def __init__(
        self,
        cid: str,
        *,
        status: str = "running",
        exec_fn=None,
        wait_fn=None,
        stdout: bytes = b"",
        stderr: bytes = b"",
    ) -> None:
        self.id = cid
        self.status = status
        self._exec_fn = exec_fn
        self._wait_fn = wait_fn
        self._stdout = stdout
        self._stderr = stderr
        self.exec_calls: list[dict] = []
        self.wait_calls: list[dict] = []
        self.removed_force: list[bool] = []

    def exec_run(self, cmd, *, workdir=None, demux=True, stdin=False):
        self.exec_calls.append(
            {"cmd": list(cmd), "workdir": workdir, "demux": demux, "stdin": stdin}
        )
        if self._exec_fn is not None:
            return self._exec_fn(cmd, workdir=workdir, demux=demux, stdin=stdin)
        return SimpleNamespace(exit_code=0, output=(self._stdout, self._stderr))

    def wait(self, *, timeout=None):
        self.wait_calls.append({"timeout": timeout})
        if self._wait_fn is not None:
            return self._wait_fn(timeout=timeout)
        return {"StatusCode": 0}

    def logs(self, *, stdout=True, stderr=True):
        if stdout and not stderr:
            return self._stdout
        if stderr and not stdout:
            return self._stderr
        return self._stdout + self._stderr

    def remove(self, *, force=False):
        self.removed_force.append(force)
        self.status = "removed"


class _FakeContainersAPI:
    def __init__(self, client: _FakeDockerClient) -> None:
        self._client = client

    def run(self, **kwargs):
        self._client.run_calls.append(kwargs)
        factory = self._client.container_factory
        container = factory(kwargs)
        self._client.store[container.id] = container
        return container

    def get(self, container_id: str):
        if container_id not in self._client.store:
            raise KeyError(f"Missing container {container_id}")
        return self._client.store[container_id]


class _FakeDockerClient:
    def __init__(self, *, container_factory=None, ping_err=None) -> None:
        self.container_factory = container_factory or (
            lambda kwargs: _FakeContainer(f"cid-{len(self.store) + 1}")
        )
        self.ping_err = ping_err
        self.store: dict[str, _FakeContainer] = {}
        self.run_calls: list[dict] = []
        self.closed = 0
        self.ping_calls = 0
        self.containers = _FakeContainersAPI(self)

    def ping(self):
        self.ping_calls += 1
        if self.ping_err is not None:
            raise self.ping_err
        return True

    def close(self):
        self.closed += 1


class TestExecutionEnvironment(unittest.TestCase):
    """Validates `ExecutionEnvironment` config model and `_resolve_container_workdir`."""

    def test_valid_configs_and_roundtrip(self) -> None:
        native = ExecutionEnvironment(name=" host ", type="native")
        self.assertEqual(native.name, "host")
        self.assertEqual(native.type, "native")
        self.assertEqual(native.to_dict(), {"name": "host", "type": "native"})

        sandbox = ExecutionEnvironment.from_dict(
            {"name": "sandbox", "type": "standard-docker", "shared": False, "default": True}
        )
        self.assertEqual(sandbox.name, "sandbox")
        self.assertEqual(sandbox.type, "standard-docker")
        self.assertFalse(sandbox.shared)
        self.assertTrue(sandbox.default)
        self.assertEqual(
            sandbox.to_dict(),
            {"name": "sandbox", "type": "standard-docker", "shared": False, "default": True},
        )
        self.assertEqual(ExecutionEnvironment.from_dict(sandbox.to_dict()), sandbox)

    def test_validation_rejects_bad_types_and_extra_keys(self) -> None:
        with self.assertRaises(TypeError):
            ExecutionEnvironment(name=123, type="native")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ExecutionEnvironment(name="   ", type="native")
        with self.assertRaises(ValueError):
            ExecutionEnvironment(name="bad", type="custom-image")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ExecutionEnvironment(name="s", type="standard-docker", shared="yes")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ExecutionEnvironment(name="s", type="standard-docker", default=1)  # type: ignore[arg-type]

        for bad_dict in (
            {},
            {"name": "x"},
            {"name": "x", "type": "standard-docker", "image": "ubuntu:latest"},
            {"name": "x", "type": "standard-docker", "network": "none"},
        ):
            with self.subTest(bad_dict=bad_dict):
                with self.assertRaises(ValueError):
                    ExecutionEnvironment.from_dict(bad_dict)

        with self.assertRaises(TypeError):
            ExecutionEnvironment.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]

    def test_container_workdir_containment(self) -> None:
        self.assertEqual(_resolve_container_workdir(None), STANDARD_DOCKER_WORKDIR)
        self.assertEqual(_resolve_container_workdir("."), STANDARD_DOCKER_WORKDIR)
        self.assertEqual(_resolve_container_workdir("src/app"), "/workspace/src/app")
        self.assertEqual(_resolve_container_workdir("/workspace/pkg"), "/workspace/pkg")

        for bad_wd in ("", "   ", "..", "../etc", "/etc", "/workspace2"):
            with self.subTest(bad_wd=bad_wd):
                with self.assertRaises(ValueError):
                    _resolve_container_workdir(bad_wd)


class TestDockerEnvironmentManager(unittest.TestCase):
    """Tests mocked Docker SDK container reuse, isolation, timeouts, and context fallback."""

    def test_missing_docker_package_raises_clear_import_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = DockerEnvironmentManager(workspace_dir=tmp)
            env = ExecutionEnvironment(name="sandbox", type="standard-docker")
            tool = Tool(name="ls_ws", description="List files.", command=["ls"])
            with patch.object(standard_docker_environment, "docker", None):
                with self.assertRaises(ImportError) as ctx:
                    mgr.execute_tool(tool, {}, env=env)
            self.assertIn("pip install docker", str(ctx.exception))

    def test_shared_container_reused_and_hardened(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_client = _FakeDockerClient(
                container_factory=lambda kwargs: _FakeContainer(
                    "shared-1",
                    exec_fn=lambda cmd, **kw: SimpleNamespace(
                        exit_code=0, output=(b"hello-from-docker\n", b"")
                    ),
                )
            )
            fake_docker = SimpleNamespace(
                from_env=lambda timeout=None: fake_client,
                DockerClient=lambda base_url=None, timeout=None: fake_client,
            )
            env = ExecutionEnvironment(name="py", type="standard-docker", shared=True)
            tool = Tool(
                name="greet",
                description="Echo greeting.",
                parameters={
                    "type": "object",
                    "properties": {"who": {"type": "string"}},
                    "required": ["who"],
                },
                command=["echo", "{who}"],
                working_dir="subdir",
                timeout=12,
                max_output_chars=50,
            )
            with patch.object(standard_docker_environment, "docker", fake_docker), patch.dict(
                os.environ, {"DOCKER_HOST": "unix:///tmp/test.sock"}
            ):
                mgr = DockerEnvironmentManager(workspace_dir=tmp)
                out1 = mgr.execute_tool(tool, {"who": "world"}, env=env)
                out2 = mgr.execute_tool(tool, {"who": "again"}, env=env)

                self.assertEqual(out1, "hello-from-docker\n")
                self.assertEqual(out2, "hello-from-docker\n")
                # Started only ONE keep-alive container across two executions
                self.assertEqual(len(fake_client.run_calls), 1)
                run_kw = fake_client.run_calls[0]
                self.assertEqual(run_kw["image"], STANDARD_DOCKER_IMAGE)
                self.assertEqual(run_kw["command"], ["sleep", "infinity"])
                self.assertTrue(run_kw["detach"])
                self.assertTrue(run_kw["init"])
                self.assertEqual(run_kw["network_mode"], STANDARD_DOCKER_NETWORK)
                self.assertEqual(run_kw["environment"], {})
                self.assertEqual(run_kw["cap_drop"], ["ALL"])
                self.assertEqual(run_kw["security_opt"], ["no-new-privileges:true"])
                self.assertEqual(run_kw["mem_limit"], DEFAULT_DOCKER_MEMORY)
                self.assertEqual(run_kw["pids_limit"], DEFAULT_DOCKER_PIDS_LIMIT)
                expected_ws = str(Path(tmp).resolve())
                self.assertEqual(
                    run_kw["volumes"],
                    {expected_ws: {"bind": STANDARD_DOCKER_WORKDIR, "mode": "rw"}},
                )

                shared = fake_client.store["shared-1"]
                self.assertEqual(len(shared.exec_calls), 2)
                self.assertEqual(shared.exec_calls[0]["workdir"], "/workspace/subdir")
                self.assertEqual(
                    shared.exec_calls[0]["cmd"],
                    ["timeout", "--signal=TERM", "--kill-after=2", "12", "--", "echo", "world"],
                )
                self.assertTrue(shared.exec_calls[0]["demux"])
                self.assertFalse(shared.exec_calls[0]["stdin"])

                mgr.close()
                self.assertEqual(shared.removed_force, [True])

    def test_isolated_container_runs_per_call_and_always_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            created: list[_FakeContainer] = []

            def factory(kwargs):
                c = _FakeContainer(
                    f"iso-{len(created) + 1}",
                    stdout=b"isolated output",
                    wait_fn=lambda timeout=None: {"StatusCode": 0},
                )
                created.append(c)
                return c

            fake_client = _FakeDockerClient(container_factory=factory)
            fake_docker = SimpleNamespace(
                from_env=lambda timeout=None: fake_client,
                DockerClient=lambda base_url=None, timeout=None: fake_client,
            )
            env = ExecutionEnvironment(name="ephemeral", type="standard-docker", shared=False)
            tool = Tool(name="pwd_cmd", description="Print dir.", command=["pwd"], timeout=5)

            with patch.object(standard_docker_environment, "docker", fake_docker), patch.dict(
                os.environ, {"DOCKER_HOST": "unix:///tmp/test.sock"}
            ):
                mgr = DockerEnvironmentManager(workspace_dir=tmp)
                out1 = mgr.execute_tool(tool, {}, env=env)
                out2 = mgr.execute_tool(tool, {}, env=env)

            self.assertEqual(out1, "isolated output")
            self.assertEqual(out2, "isolated output")
            self.assertEqual(len(created), 2)
            self.assertEqual(created[0].wait_calls, [{"timeout": 10.0}])
            self.assertEqual(created[0].removed_force, [True])
            self.assertEqual(created[1].removed_force, [True])

    def test_two_layer_timeouts_and_shared_container_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Layer-1 in-container timeout (exit code 124) in shared mode keeps message clean
            shared_l1 = _FakeContainer(
                "shared-l1",
                exec_fn=lambda cmd, **kw: SimpleNamespace(exit_code=124, output=(b"", b"")),
            )
            fake_client = _FakeDockerClient(container_factory=lambda kw: shared_l1)
            fake_docker = SimpleNamespace(
                from_env=lambda timeout=None: fake_client,
                DockerClient=lambda base_url=None, timeout=None: fake_client,
            )
            env_shared = ExecutionEnvironment(name="s", type="standard-docker", shared=True)
            tool = Tool(name="slow", description="Slow command.", command=["sleep", "99"], timeout=4)

            with patch.object(standard_docker_environment, "docker", fake_docker), patch.dict(
                os.environ, {"DOCKER_HOST": "unix:///tmp/test.sock"}
            ):
                mgr = DockerEnvironmentManager(workspace_dir=tmp)
                with self.assertRaises(RuntimeError) as ctx:
                    mgr.execute_tool(tool, {}, env=env_shared)
                self.assertIn("timed out after 4s", str(ctx.exception))

            # 2) Layer-2 SDK socket timeout drops and force-removes shared container
            def raise_timeout(cmd, **kw):
                raise TimeoutError("Read timed out")

            shared_l2 = _FakeContainer("shared-l2", exec_fn=raise_timeout)
            fake_client2 = _FakeDockerClient(container_factory=lambda kw: shared_l2)
            fake_docker2 = SimpleNamespace(
                from_env=lambda timeout=None: fake_client2,
                DockerClient=lambda base_url=None, timeout=None: fake_client2,
            )
            with patch.object(standard_docker_environment, "docker", fake_docker2), patch.dict(
                os.environ, {"DOCKER_HOST": "unix:///tmp/test.sock"}
            ):
                mgr2 = DockerEnvironmentManager(workspace_dir=tmp)
                with self.assertRaises(RuntimeError) as ctx2:
                    mgr2.execute_tool(tool, {}, env=env_shared)
                self.assertIn("timed out after 4s", str(ctx2.exception))
                self.assertEqual(shared_l2.removed_force, [True])
                self.assertEqual(mgr2._shared_containers, {})

            # 3) Layer-2 isolated wait timeout still removes container in finally
            iso_timeout = _FakeContainer(
                "iso-to",
                wait_fn=lambda timeout=None: (_ for _ in ()).throw(TimeoutError("wait timeout")),
            )
            fake_client3 = _FakeDockerClient(container_factory=lambda kw: iso_timeout)
            fake_docker3 = SimpleNamespace(
                from_env=lambda timeout=None: fake_client3,
                DockerClient=lambda base_url=None, timeout=None: fake_client3,
            )
            env_iso = ExecutionEnvironment(name="iso", type="standard-docker", shared=False)
            with patch.object(standard_docker_environment, "docker", fake_docker3), patch.dict(
                os.environ, {"DOCKER_HOST": "unix:///tmp/test.sock"}
            ):
                mgr3 = DockerEnvironmentManager(workspace_dir=tmp)
                with self.assertRaises(RuntimeError) as ctx3:
                    mgr3.execute_tool(tool, {}, env=env_iso)
                self.assertIn("timed out after 4s", str(ctx3.exception))
                self.assertEqual(iso_timeout.removed_force, [True])

    def test_dotted_handler_and_rejection_of_live_callable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            def run_exec(cmd, **kw):
                # Emulate extra debug output printed by handler before final JSON line
                stdout = b"debug note\n" + json.dumps({"ok": True, "result": 42}).encode("utf-8")
                return SimpleNamespace(exit_code=0, output=(stdout, b""))

            fake_client = _FakeDockerClient(
                container_factory=lambda kw: _FakeContainer("py-box", exec_fn=run_exec)
            )
            fake_docker = SimpleNamespace(
                from_env=lambda timeout=None: fake_client,
                DockerClient=lambda base_url=None, timeout=None: fake_client,
            )
            env = ExecutionEnvironment(name="py", type="standard-docker", shared=True)

            dotted_tool = Tool(
                name="compute",
                description="Compute answer.",
                parameters={
                    "type": "object",
                    "properties": {"x": {"type": "integer"}},
                    "required": ["x"],
                },
                handler="my_pkg.mod:calc",
            )
            live_tool = Tool(
                name="live",
                description="Live callable.",
                handler=lambda x: x,
            )

            with patch.object(standard_docker_environment, "docker", fake_docker), patch.dict(
                os.environ, {"DOCKER_HOST": "unix:///tmp/test.sock"}
            ):
                mgr = DockerEnvironmentManager(workspace_dir=tmp)
                result = mgr.execute_tool(dotted_tool, {"x": 7}, env=env)
                self.assertEqual(result, 42)
                exec_cmd = fake_client.store["py-box"].exec_calls[0]["cmd"]
                self.assertIn("my_pkg.mod:calc", exec_cmd)
                self.assertEqual(exec_cmd[-1], json.dumps({"x": 7}))

                with self.assertRaises(TypeError) as ctx:
                    mgr.execute_tool(live_tool, {"x": 1}, env=env)
                self.assertIn("in-memory Python callable", str(ctx.exception))

    def test_docker_context_inspect_fallback_when_docker_host_unset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_client = _FakeDockerClient(ping_err=RuntimeError("default socket missing"))
            good_client = _FakeDockerClient(
                container_factory=lambda kw: _FakeContainer(
                    "ctx-c1",
                    exec_fn=lambda cmd, **kw: SimpleNamespace(exit_code=0, output=(b"ok", b"")),
                )
            )
            seen_urls: list[str] = []

            def make_docker_client(*, base_url=None, timeout=None):
                seen_urls.append(base_url)
                return good_client

            fake_docker = SimpleNamespace(
                from_env=lambda timeout=None: bad_client,
                DockerClient=make_docker_client,
            )
            env = ExecutionEnvironment(name="ctx", type="standard-docker")
            tool = Tool(name="ping", description="Ping.", command=["echo", "ok"])

            clean_env = {k: v for k, v in os.environ.items() if k != "DOCKER_HOST"}
            completed = SimpleNamespace(
                returncode=0,
                stdout="unix:///home/user/.docker/desktop/docker.sock\n",
            )
            with patch.dict(os.environ, clean_env, clear=True), patch.object(
                standard_docker_environment, "docker", fake_docker
            ), patch("standard_docker_environment.subprocess.run", return_value=completed) as mock_sub:
                mgr = DockerEnvironmentManager(workspace_dir=tmp)
                self.assertEqual(mgr.execute_tool(tool, {}, env=env), "ok")
                self.assertEqual(mgr.execute_tool(tool, {}, env=env), "ok")

            # docker context inspect called once and cached for subsequent calls
            self.assertEqual(mock_sub.call_count, 1)
            self.assertEqual(
                seen_urls,
                [
                    "unix:///home/user/.docker/desktop/docker.sock",
                    "unix:///home/user/.docker/desktop/docker.sock",
                ],
            )

    def test_nonzero_exit_and_missing_workspace_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_exec = _FakeContainer(
                "err-c",
                exec_fn=lambda cmd, **kw: SimpleNamespace(
                    exit_code=2, output=(b"", b"fatal: something broke carefully")
                ),
            )
            fake_client = _FakeDockerClient(container_factory=lambda kw: bad_exec)
            fake_docker = SimpleNamespace(
                from_env=lambda timeout=None: fake_client,
                DockerClient=lambda base_url=None, timeout=None: fake_client,
            )
            env = ExecutionEnvironment(name="s", type="standard-docker")
            tool = Tool(
                name="fail_cmd",
                description="Fails.",
                command=["false"],
                max_output_chars=15,
            )
            with patch.object(standard_docker_environment, "docker", fake_docker), patch.dict(
                os.environ, {"DOCKER_HOST": "unix:///tmp/test.sock"}
            ):
                mgr = DockerEnvironmentManager(workspace_dir=tmp)
                with self.assertRaises(RuntimeError) as ctx:
                    mgr.execute_tool(tool, {}, env=env)
                self.assertIn("exited with code 2", str(ctx.exception))
                self.assertIn("fatal:", str(ctx.exception))

        # Missing workspace path raises FileNotFoundError before launching Docker container
        fake_client_ws = _FakeDockerClient()
        fake_docker_ws = SimpleNamespace(
            from_env=lambda timeout=None: fake_client_ws,
            DockerClient=lambda base_url=None, timeout=None: fake_client_ws,
        )
        missing_dir = Path(tmp) / "does-not-exist"
        with patch.object(standard_docker_environment, "docker", fake_docker_ws), patch.dict(
            os.environ, {"DOCKER_HOST": "unix:///tmp/test.sock"}
        ):
            mgr_missing = DockerEnvironmentManager(workspace_dir=missing_dir)
            with self.assertRaises(FileNotFoundError):
                mgr_missing.execute_tool(tool, {}, env=env)


if __name__ == "__main__":
    unittest.main()
