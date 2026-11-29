# Ariel

Lightweight, strictly validated building blocks in Python for configuring LLM models, managing OpenAI-compatible conversation history, defining Python or CLI tools, and running synchronous tool-calling agent loops via LiteLLM.

---

## Modules

| Module | Responsibility | Guide |
| --- | --- | --- |
| [`llm_model.py`](llm_model.py) | `LLMModel` dataclass, `SDKType` provider enum, env var resolution, JSON/YAML loading | [Models Schema](readMes/models_yaml_schema.md) |
| [`model_registry.py`](model_registry.py) | `ModelRegistry` catalog for loading, filtering, and saving `LLMModel` configs | [Models Schema](readMes/models_yaml_schema.md) |
| [`llm_client.py`](llm_client.py) | `LLMClient`, `resolve_litellm_model_name()`, and `run_llm_call()` wrapper around `litellm` | [Runtime & History](readMes/agent_runtime.md) |
| [`message_history.py`](message_history.py) | `MessageHistory` enforcing OpenAI message ordering, tool-call pairing, JSON roundtrips, and rollback | [Runtime & History](readMes/agent_runtime.md) |
| [`tools.py`](tools.py) | `Tool` definitions, JSON Schema / `strict=True` validation, lazy `"module:func"` handlers, and sandboxed CLI `command` execution | [Tools Schema](readMes/tools_yaml_schema.md) |
| [`standard_docker_environment.py`](standard_docker_environment.py) | `ExecutionEnvironment` config and optional `standard-docker` container runtime using the Python `docker` SDK | [Tools Schema](readMes/tools_yaml_schema.md) |
| [`tool_registry.py`](tool_registry.py) | `ToolRegistry` catalog for loading/registering tools, `.bind()` / `.bind_many()`, `subset()`, and OpenAI `tools=[...]` export | [Tools Schema](readMes/tools_yaml_schema.md) |
| [`function_to_tool_decorator.py`](function_to_tool_decorator.py) | Standalone `@function_to_tool` / `@tool` decorator converting typed Python functions into callable `DecoratedTool(Tool)` objects | [Decorator Guide](readMes/function_to_tool_decorator.md) |
| [`runtime.py`](runtime.py) | `AgentRuntime` and `run_agent_loop()` running a bounded `while True` tool loop with atomic per-turn rollback | [Runtime & History](readMes/agent_runtime.md) |
| [`agent.py`](agent.py) | High-level `Agent` facade composing `LLMModel`, `MessageHistory`, `ToolRegistry`, and `AgentRuntime` (Python or YAML/JSON configs) | [Runtime & History](readMes/agent_runtime.md) |

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional: enable isolated `standard-docker` tool execution
# pip install docker
```

---

## Quickstart

### 1. Configure `.env` (API keys & base URLs)

`.env` and `.env.*` are already listed in [`.gitignore`](.gitignore). Create a `.env` file with the provider credentials referenced by your model configs:

```dotenv
# .env
OPENAI_API_KEY=sk-...
# Optional: custom endpoint or additional providers
# OPENAI_BASE_URL=https://api.openai.com/v1
# ANTHROPIC_API_KEY=sk-ant-...
# GEMINI_API_KEY=...
```

Load the `.env` variables into your shell before running Python (Ariel reads `os.getenv(...)` directly; if you prefer loading in Python, install `python-dotenv` and call `load_dotenv()`):

```bash
set -a && source .env && set +a
```

*(Note: if `api_key_env_name` is omitted on an `LLMModel`, Ariel defaults to `"<model.name>_API_KEY"` and also falls back to an uppercase/underscore version — for example, `"gpt-4o"` checks both `gpt-4o_API_KEY` and `GPT_4O_API_KEY`.)*

### 2. Configure Models (`models.yaml`)

Define your models, token limits, and env var names (see [Models YAML Schema](readMes/models_yaml_schema.md)):

```yaml
# models.yaml
version: "1.0"
models:
  - name: gpt-4o
    sdk_type: openai
    api_key_env_name: OPENAI_API_KEY
    base_url_env_name: OPENAI_BASE_URL
    input_token_max_size: 128000
    output_token_max_size: 16384
    supports_function_calling: true

  - name: claude-3-5-sonnet-20241022
    sdk_type: anthropic
    api_key_env_name: ANTHROPIC_API_KEY
    input_token_max_size: 200000
    output_token_max_size: 8192
```

### 3. Configure Tools (`tools.yaml`)

Define tool schemas for Python handlers (bound later in code or via `"module:func"` `handler`) and/or external CLI `command` tools (see [Tools YAML Schema](readMes/tools_yaml_schema.md)):

```yaml
# tools.yaml
version: "1.0"
tools:
  - name: add
    description: Add two integers and return their sum.
    parameters:
      type: object
      properties:
        a: { type: integer, description: First integer. }
        b: { type: integer, description: Second integer. }
      required: [a, b]
      additionalProperties: false
    strict: true

  - name: list_files
    description: List files in the workspace directory.
    parameters:
      type: object
      properties: {}
      required: []
      additionalProperties: false
    strict: true
    command: ["ls", "-la"]
    working_dir: "."
    timeout: 10
```

### 4. Configure & Run an Agent (`agent.yaml` + Python)

Tie a model, system prompt, runtime limits, and selected tools together in `agent.yaml`:

```yaml
# agent.yaml
version: "1.0"
name: workspace_helper
description: Helps with math and inspects workspace files.
model: gpt-4o
system_prompt: Be concise and verify answers with tools when appropriate.
temperature: 0.2
max_iterations: 10
tools:
  - add
  - list_files
```

Load the registries and agent in Python, bind any Python tool handlers, and call `agent.run(...)`:

```python
from agent import Agent
from model_registry import ModelRegistry
from tool_registry import ToolRegistry

models = ModelRegistry.from_file("models.yaml")
tools = ToolRegistry.from_file("tools.yaml")

agent = Agent.from_file(
    "agent.yaml",
    model_registry=models,
    tool_registry=tools,
).bind_many({"add": lambda a, b: a + b})

reply = agent.run("What is 19 + 23?")
print(reply)
```

Or define everything inline in Python without YAML files:

```python
from agent import Agent
from tool_registry import ToolRegistry

tools = ToolRegistry.from_dicts(
    [
        {
            "name": "add",
            "description": "Add two integers.",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
        }
    ]
)

agent = Agent(
    model="gpt-4o",
    system_prompt="Be concise.",
    tools=tools,
).bind_many({"add": lambda a, b: a + b})

print(agent.run("What is 19 + 23?"))
```

---

## Documentation & Examples

- **Schema & Runtime Guides:**
  - [Models YAML Schema](readMes/models_yaml_schema.md)
  - [Tools YAML Schema](readMes/tools_yaml_schema.md)
  - [Function-to-Tool Decorator](readMes/function_to_tool_decorator.md)
  - [Message History, LLM Client & Agent Runtime](readMes/agent_runtime.md)
- **Runnable Examples:**
  - [`examples/example_llm_model.py`](examples/example_llm_model.py) — configuring `LLMModel` and loading from JSON/YAML strings
  - [`examples/example_llm_client.py`](examples/example_llm_client.py) — preview mode by default; pass `RUN_LIVE_LLM_CALLS=1` to invoke LiteLLM
  - [`examples/example_function_to_tool_decorator.py`](examples/example_function_to_tool_decorator.py) — `@function_to_tool` / `@tool` schemas, `strict=True`, coercion, and `Agent` wiring (simulated by default; `RUN_LIVE_LLM_CALLS=1` for live)
  - [`examples/example_agent_and_tools.py`](examples/example_agent_and_tools.py) — end-to-end `ModelRegistry`, `ToolRegistry` (YAML + CLI + `@tool`), `Agent.from_file()`, history persistence, and `spawn()` (simulated by default; `RUN_LIVE_LLM_CALLS=1` for live)
  - [`examples/example_standard_docker_environment.py`](examples/example_standard_docker_environment.py) — `execution_environments` (`standard-docker` shared vs one-shot + `native` opt-out), hardened container settings, and `with Agent(...)` cleanup (simulated by default; `RUN_LIVE_DOCKER=1` for live Docker)

---

## Running Tests

Unit tests use `unittest` and mock external `litellm` and `docker` SDK calls (no network access, API keys, or running Docker daemon needed):

```bash
.venv/bin/python -m unittest discover -s tests -v
```

GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs bytecode syntax checks, the `unittest` suite, and `pydoc` checks across Python `3.11`–`3.14` on pushes and pull requests to `main`.
