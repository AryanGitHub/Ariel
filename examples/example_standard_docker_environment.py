"""End-to-end example showing `execution_environments` and `standard-docker` isolation.

Demonstrates:
1. Declaring multiple `standard-docker` environments (`shared: true` keep-alive session
   as `default: true`, plus a `shared: false` one-shot sandbox) alongside `native` host tools.
2. Mounting a workspace directory cleanly to `/workspace` while excluding `execution_environment`
   from exported OpenAI tool schemas.
3. Executing a CLI `command` tool and a dotted `"module:func"` Python handler inside Docker,
   plus opting a tool out via `execution_environment: native`.
4. Running an `Agent` turn with `with Agent(...) as agent:` automatic container cleanup, and
   spawning a child agent (`agent.spawn(...)`) that retains workspace & sandbox settings.

Runs offline cleanly by default using mocked Docker SDK + simulated LLM responses.
To execute real containers (requires `pip install docker` and a running Docker daemon):
    RUN_LIVE_DOCKER=1 python examples/example_standard_docker_environment.py
Add `RUN_LIVE_LLM_CALLS=1` alongside valid API keys to run a live LLM turn too.
"""

from __future__ import annotations

from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

# Ensure project root is importable when executed directly:
# `python examples/example_standard_docker_environment.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import Agent
from model_registry import ModelRegistry
import standard_docker_environment
from tool_registry import ToolRegistry


class _MockContainer:
    """Minimal Docker container test double used in offline example mode."""

    def __init__(self, cid: str, *, kwargs: dict) -> None:
        self.id = cid
        self.status = "running"
        self.kwargs = kwargs
        self.exec_calls: list[list[str]] = []

    def exec_run(self, cmd, *, workdir=None, demux=True, stdin=False):
        self.exec_calls.append(list(cmd))
        # Return realistic stdout depending on whether this is `write_report` or `calc_tools`
        if any("calc_tools:summarize_file" in part for part in cmd):
            payload = json.dumps(
                {"ok": True, "result": "lines=2 bytes=28 (computed in shared standard-docker)"}
            ).encode("utf-8")
            return SimpleNamespace(exit_code=0, output=(b"\n" + payload, b""))
        return SimpleNamespace(exit_code=0, output=(b"shared-command-ok\n", b""))

    def wait(self, *, timeout=None):
        return {"StatusCode": 0}

    def logs(self, *, stdout=True, stderr=True):
        if stdout and not stderr:
            return b"isolated-one-shot-ok\n"
        return b""

    def remove(self, *, force=False):
        self.status = "removed"


def _build_mock_docker():
    containers_by_id: dict[str, _MockContainer] = {}
    run_log: list[dict] = []

    class _Containers:
        def run(self, **kwargs):
            run_log.append(kwargs)
            cid = f"mock-container-{len(run_log)}"
            c = _MockContainer(cid, kwargs=kwargs)
            containers_by_id[cid] = c
            return c

        def get(self, cid: str):
            return containers_by_id[cid]

    class _Client:
        containers = _Containers()

        def ping(self):
            return True

        def close(self):
            return None

    fake_docker = SimpleNamespace(
        from_env=lambda timeout=None: _Client(),
        DockerClient=lambda base_url=None, timeout=None: _Client(),
    )
    return fake_docker, run_log


def main() -> None:
    models_yaml = """
version: "1.0"
models:
  - name: gpt-4o
    sdk_type: openai
    api_key_env_name: OPENAI_API_KEY
    input_token_max_size: 128000
    output_token_max_size: 16384
    supports_function_calling: true
"""

    tools_yaml = """
version: "1.0"
execution_environments:
  - name: workspace_py
    type: standard-docker
    shared: true
    default: true
  - name: clean_iso
    type: standard-docker
    shared: false
tools:
  - name: workspace_script
    description: Inspect workspace files inside the shared Python sandbox.
    parameters:
      type: object
      properties:
        note: { type: string }
      required: [note]
      additionalProperties: false
    strict: true
    command: ["python", "-c", "import pathlib, sys; pathlib.Path('note.txt').write_text(sys.argv[1]); print('wrote', sys.argv[1])", "{note}"]
    timeout: 15

  - name: summarize_file
    description: Call workspace Python module `calc_tools:summarize_file` inside Docker.
    parameters:
      type: object
      properties:
        filename: { type: string }
      required: [filename]
      additionalProperties: false
    strict: true
    handler: calc_tools:summarize_file

  - name: one_shot_check
    description: Run an isolated one-shot container check removed immediately after exit.
    parameters:
      type: object
      properties: {}
      required: []
      additionalProperties: false
    strict: true
    command: ["python", "-c", "print('isolated container check passed')"]
    execution_environment: clean_iso
    timeout: 15

  - name: host_banner
    description: Opt out to host execution using implicit `native` environment.
    parameters:
      type: object
      properties: {}
      required: []
      additionalProperties: false
    strict: true
    command: [__HOST_PYTHON__, "-c", "print('running on host native env')"]
    execution_environment: native
""".replace("__HOST_PYTHON__", repr(sys.executable))

    live_docker = os.getenv("RUN_LIVE_DOCKER") == "1"
    live_llm = os.getenv("RUN_LIVE_LLM_CALLS") == "1"

    with tempfile.TemporaryDirectory() as tmpdir:
        workspace = Path(tmpdir)
        (workspace / "models.yaml").write_text(models_yaml, encoding="utf-8")
        (workspace / "tools.yaml").write_text(tools_yaml, encoding="utf-8")
        (workspace / "sample.txt").write_text("alpha\nbeta\n1234567890123456\n", encoding="utf-8")
        (workspace / "calc_tools.py").write_text(
            "from pathlib import Path\n"
            "def summarize_file(filename: str) -> str:\n"
            "    text = Path(filename).read_text(encoding='utf-8')\n"
            "    return f'lines={len(text.splitlines())} bytes={len(text)}'\n",
            encoding="utf-8",
        )

        model_registry = ModelRegistry.from_file(workspace / "models.yaml")
        registry = ToolRegistry.from_file(workspace / "tools.yaml", workspace_dir=workspace)

        print("=== 1. Registry & OpenAI Schema Export ===")
        print("Default environment :", registry.default_execution_environment)
        print("Environments        :", list(registry.execution_environments.keys()))
        print("Workspace mount     :", registry.workspace_dir)
        for schema in registry.to_openai_tools():
            assert "execution_environment" not in schema["function"]
        print("OpenAI leak check   : execution_environment excluded cleanly")

        run_log: list[dict] = []
        if live_docker:
            docker_ctx = nullcontext()
            env_ctx = nullcontext()
        else:
            fake_docker, run_log = _build_mock_docker()
            docker_ctx = patch.object(standard_docker_environment, "docker", fake_docker)
            env_ctx = patch.dict(os.environ, {"DOCKER_HOST": "unix:///tmp/mock-docker.sock"})

        with docker_ctx, env_ctx:
            with Agent(
                model=model_registry["gpt-4o"],
                name="sandbox_coder",
                system_prompt="Use workspace sandbox tools carefully.",
                tools=registry,
            ) as agent:
                print("\n=== 2. Direct Execution Modes ===")
                print("Shared CLI tool     :", agent.tools.execute("workspace_script", {"note": "hello"}).strip())
                print("Shared dotted mod   :", agent.tools.execute("summarize_file", {"filename": "sample.txt"}))
                print("Isolated one-shot   :", agent.tools.execute("one_shot_check", {}).strip())
                print("Native opt-out tool :", agent.tools.execute("host_banner", {}).strip())

                if not live_docker and run_log:
                    first_run = run_log[0]
                    print("\nHardened container kwargs (simulated):")
                    print("  image        :", first_run["image"])
                    print("  network_mode :", first_run["network_mode"])
                    print("  cap_drop     :", first_run["cap_drop"])
                    print("  security_opt :", first_run["security_opt"])
                    print("  mem / pids   :", first_run["mem_limit"], "/", first_run["pids_limit"])
                    print("  environment  :", first_run["environment"])
                    print("  volumes      :", first_run["volumes"])

                print("\n=== 3. Agent Tool Loop & Child Spawn ===")
                prompt = "Summarize sample.txt using the sandbox."
                if live_llm:
                    print("Live reply:", agent.run(prompt))
                else:
                    simulated = [
                        SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        role="assistant",
                                        content=None,
                                        tool_calls=[
                                            SimpleNamespace(
                                                id="call_sum",
                                                type="function",
                                                function=SimpleNamespace(
                                                    name="summarize_file",
                                                    arguments='{"filename": "sample.txt"}',
                                                ),
                                            )
                                        ],
                                    )
                                )
                            ]
                        ),
                        SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        role="assistant",
                                        content="Summary complete inside `workspace_py`.",
                                        tool_calls=None,
                                    )
                                )
                            ]
                        ),
                    ]
                    with patch("runtime.run_llm_call", side_effect=simulated):
                        print("Simulated reply:", agent.run(prompt))

                child = agent.spawn(name="one_shot_helper", tool_names=["one_shot_check"])
                print("Spawned child env   :", child.tools.default_execution_environment)
                print("Spawned child tools :", child.tools.names())
                child.close()

            print("Cleanup complete (`with Agent(...)` closed shared container).")


if __name__ == "__main__":
    main()
