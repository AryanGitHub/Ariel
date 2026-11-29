# YAML Schema for `ToolRegistry` & `Tool`

This document defines the YAML (and JSON) schema for configuring LLM tools compatible with [`Tool`](../tools.py) and [`ToolRegistry`](../tool_registry.py), matching the catalog conventions of [`models_yaml_schema.md`](models_yaml_schema.md).

---

## 1. Catalog Schema Definition (`ToolRegistry.from_file` / `from_yaml`)

A tools catalog YAML file starts with a top-level mapping containing a string `version`, an optional `execution_environments` list (`native` or `standard-docker`), and a `tools` list of tool definitions.

```yaml
version: "1.0"
execution_environments:
  - name: py_sandbox
    type: standard-docker
    shared: true        # default; reuse one background container per registry
    default: true       # used when a tool omits `execution_environment`
  - name: clean_sandbox
    type: standard-docker
    shared: false       # start a fresh container per tool call and remove it afterward
tools:
  - name: add
    description: Add two integers and return their sum.
    parameters:
      type: object
      properties:
        a:
          type: integer
          description: First integer.
        b:
          type: integer
          description: Second integer.
      required:
        - a
        - b
      additionalProperties: false
    strict: true
    handler: my_tools:add
    execution_environment: native

  - name: check_status
    description: Check git working tree status.
    command: ["git", "status", "--short"]
    working_dir: "."
    timeout: 15
    max_output_chars: 8000
```

---

## 2. Field Reference

### Top-Level Catalog Keys

| Field | Type | Required | Constraints / Notes |
| --- | --- | --- | --- |
| `version` | `string` | Yes | Must be a quoted string (currently `"1.0"`) |
| `execution_environments` | `list[object]` | No | Optional list of named execution environments (`native` or `standard-docker`) |
| `tools` | `list[object]` | Yes | List of `Tool` entries |

### Execution Environment Keys (`execution_environments[]`)

| Field | Type | Required | Default | Constraints / Notes |
| --- | --- | --- | --- | --- |
| `name` | `string` | Yes | — | Unique non-empty identifier referenced by `Tool.execution_environment` |
| `type` | `string` | Yes | — | `"native"` (host) or `"standard-docker"` (managed `python:3.12-slim` sandbox; requires optional `pip install docker`) |
| `shared` | `boolean` | No | `true` | For `"standard-docker"`, `true` keeps one background container open across calls (`exec_run`); `false` spins up a fresh container per call |
| `default` | `boolean` | No | `false` | Fallback runtime when a tool omits `execution_environment` (at most one entry may set `true`; otherwise defaults to `"native"`) |

> **Fixed `standard-docker` sandbox policy:** `standard-docker` mounts only the registry's `workspace_dir` (default: current working directory) to `/workspace` (`rw`), passes an empty container `environment` (host `.env` / LLM API keys are never forwarded), applies `cap_drop: ["ALL"]`, `no-new-privileges:true`, `512m` memory, `64` PIDs, and `1.0` CPU, enforces `timeout` both inside the container and at the Docker socket, and falls back to `docker context inspect` when `DOCKER_HOST` is unset.

### Tool Item Keys

| Field | Type | Required | Default | Constraints / Notes |
| --- | --- | --- | --- | --- |
| `name` | `string` | Yes | — | Must be non-empty / non-whitespace |
| `description` | `string` | Yes | — | Must be non-empty (tells the LLM when to use the tool) |
| `parameters` | `object` | No | `{"type": "object", "properties": {}}` | Root `"type"` must be `"object"`; `"properties"` must be a dict; `"required"` (if set) must be a list of strings |
| `strict` | `boolean \| null` | No | `null` | Optional OpenAI strict schema mode flag (when `true`, every object must set `additionalProperties: false`, include all `properties` in `required`, and avoid `allOf`/`oneOf`/`not`/`if` keywords) |
| `handler` | `string \| null` | No | `null` | Optional `"module.path:callable_name"` Python entrypoint (mutually exclusive with `command`; never sent to OpenAI) |
| `command` | `list[string] \| null` | No | `null` | Optional external CLI argv template list like `["python", "script.py", "--", "{arg}"]` executed with `shell=False` and `stdin=DEVNULL` (mutually exclusive with `handler`; never sent to OpenAI) |
| `timeout` | `number \| null` | No | `null` *(30s when running `command`)* | Optional subprocess timeout in seconds (`> 0`); only valid with `command`; never sent to OpenAI |
| `max_output_chars` | `integer \| null` | No | `null` *(16000 when running `command`)* | Optional max output character limit (`> 0`) before truncation; never sent to OpenAI |
| `working_dir` | `string \| null` | No | `null` | Optional working directory (`cwd`) for running `command` (must resolve inside `/workspace` for `standard-docker`); only valid with `command`; never sent to OpenAI |
| `execution_environment` | `string \| null` | No | `null` | Optional environment name from `execution_environments` (or `"native"`); `null` uses the `default: true` environment or implicit `"native"`; never sent to OpenAI |

*(Note: `Tool.from_dict()` also accepts the wrapped OpenAI format `{"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}}`, plus optional outer `"handler"`, `"command"`, `"timeout"`, `"max_output_chars"`, `"working_dir"`, or `"execution_environment"`.)*

> **Tip against CLI flag injection:** When passing file paths or free-form arguments to tools like `git`, `grep`, or `cat`, include `"--"` before positional `{arg}` placeholders (for example `["cat", "--", "{file_path}"]`) so values starting with `-` are not parsed as CLI flags.

---

## 3. Inline YAML, JSON, and Dict Initialization (`ToolRegistry`)

For inline configuration in Python:
- `ToolRegistry.register_yaml(yaml_str)` / `ToolRegistry.from_yaml(yaml_str)` accept:
  1. A full versioned catalog (`version: "1.0"` + `tools: [...]`).
  2. A single tool mapping (`name`, `description`, `parameters`, ...).
  3. A YAML list of tool mappings (`- name: ...`).
- `ToolRegistry.register_json(raw_json)` / `ToolRegistry.from_json(raw_json)` accept the exact same catalog, single-tool object, or JSON array formats.
- `ToolRegistry.from_dicts(items)` constructs a `ToolRegistry` directly from an iterable of raw tool dictionaries or OpenAI `{"type": "function", "function": {...}}` schema dictionaries.

---

## 4. Loading and Running Tools with `AgentRuntime`

```python
from llm_client import LLMClient
from llm_model import LLMModel
from message_history import MessageHistory
from runtime import AgentRuntime
from tool_registry import ToolRegistry

# Option A: Load YAML schemas from disk and bind Python functions in code
registry = ToolRegistry.from_file("tools.yaml")
registry.bind_many({"add": lambda a, b: a + b})

client = LLMClient(model=LLMModel(name="gpt-4o"), context_memory=MessageHistory("Use tools."))
reply = AgentRuntime(client=client, tools=registry).run("What is 2 + 3?")

# Option B: Initialize from an inline YAML string and bind or configure handlers/commands
inline_tools = ToolRegistry.from_yaml("""
version: "1.0"
tools:
  - name: add
    description: Add two integers.
    parameters:
      type: object
      properties:
        a: { type: integer }
        b: { type: integer }
      required: [a, b]
""")
inline_tools.bind("add", lambda a, b: a + b)
reply = AgentRuntime(client=client, tools=inline_tools).run("What is 2 + 3?")
```
