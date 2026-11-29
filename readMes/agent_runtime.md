# Message History, LLM Client, AgentRuntime & Agent

This guide documents how [`MessageHistory`](../message_history.py), [`LLMClient`](../llm_client.py), [`AgentRuntime`](../runtime.py), and the high-level [`Agent`](../agent.py) facade work together to enforce valid OpenAI Chat Completions turns and safely execute multi-step tool loops.

---

## 1. `MessageHistory` ([`message_history.py`](../message_history.py))

`MessageHistory` maintains a text-only OpenAI-format `messages` list (`role` + `content` / `tool_calls` / `tool_call_id` / `refusal`) and rejects invalid transitions immediately with `MessageValidationError`.

### Key Guarantees

- **Pinned system/developer prefix (index `0`):** `MessageHistory(prompt, system_role="system" | "developer")` and `set_system_prompt()` always keep instructions at index `0`. System or developer messages cannot be inserted later in the conversation.
- **Tool-call pairing:** Once `add_assistant(...)` records `tool_calls`, `pending_tool_call_ids` tracks unanswered IDs. Adding another `user` or `assistant` message raises `MessageValidationError` until every pending ID is answered via `add_tool(id, content)` or atomic `add_tool_batch(...)`. Unknown or duplicate `tool_call_id` replies are rejected.
- **Deep copies everywhere:** `to_list()` and `add_*()` return deep copies so mutating returned dicts never corrupts internal state.
- **Checkpoints & persistence:**
  - `rollback_to(length)` restores an earlier `len(history)` checkpoint.
  - `reset(keep_system=True)` clears turns while optionally preserving index `0`.
  - `to_json(indent=2)` and `MessageHistory.from_json(raw)` round-trip conversations while replaying every validation rule on load.

```python
from message_history import MessageHistory

history = MessageHistory("You are concise.")
checkpoint = len(history)

history.add_user("Add 2 and 3.", metadata="cwd: /workspace")
history.add_assistant(
    tool_calls=[{"id": "call_1", "function": {"name": "add", "arguments": {"a": 2, "b": 3}}}]
)
history.add_tool_batch([("call_1", "5")])
history.add_assistant(content="The answer is 5.")

# Serialize and restore with full invariant validation
saved = history.to_json()
restored = MessageHistory.from_json(saved)

# Or revert back to an earlier checkpoint
history.rollback_to(checkpoint)
```

---

## 2. `LLMClient` & `run_llm_call()` ([`llm_client.py`](../llm_client.py))

[`LLMClient`](../llm_client.py) bundles three attributes:

- `model: LLMModel` — provider/model limits, credential env names, and `extra_kwargs`
- `temperature: Optional[float] = None` — optional sampling temperature
- `context_memory: MessageHistory` — strictly enforced `MessageHistory` instance (`TypeError` otherwise)

### What `run_llm_call(client, prompt=None, tools=None, tool_choice=None)` does

1. **Verifies environment & state:** Requires `litellm` to be installed and checks `client.context_memory` has no unanswered `pending_tool_call_ids`.
2. **Prepares outbound `messages` without mutating history:**
   - When `prompt` is a non-empty string, appends `{"role": "user", "content": prompt}` only to the temporary outbound payload.
   - When `prompt is None` (used on follow-up tool-loop iterations), sends `client.context_memory.to_list()` directly (requiring non-empty history).
3. **Resolves provider prefixes (`resolve_litellm_model_name`):** Names containing `"/"` (e.g. `"deepseek/deepseek-chat"`) pass through as-is; otherwise adds LiteLLM prefixes (`"anthropic/..."`, `"gemini/..."` for `SDKType.GOOGLE_GENAI`, `"mistral/..."` for `SDKType.MISTRAL`, `"ollama/..."`, etc., with plain `model.name` for `OPENAI` and `CUSTOM`).
4. **Guards token budget:** Calls `litellm.token_counter(...)` (including `tools` and `tool_choice` when tools are provided) and raises `ValueError` if tokens reach `>= client.model.input_token_max_size`.
5. **Calls `litellm.completion(...)`:** Forwards `max_tokens=client.model.output_token_max_size`, `**client.model.extra_kwargs`, optional `tools`/`tool_choice` (only when `tools` is non-empty), `temperature`, `api_key`, and `api_base`.

---

## 3. `AgentRuntime` & `run_agent_loop()` ([`runtime.py`](../runtime.py))

[`AgentRuntime`](../runtime.py) drives a synchronous `while True` tool-calling turn around `LLMClient` and a single [`ToolRegistry`](../tool_registry.py).

| Parameter | Type | Default | Notes |
| --- | --- | --- | --- |
| `client` | `LLMClient` | Required | Holds `LLMModel` and `MessageHistory` |
| `tools` | `ToolRegistry` | Empty `ToolRegistry()` | Strictly checked (`TypeError` otherwise); exported via `to_openai_tools()` |
| `tool_choice` | `str \| dict \| None` | `None` | Forwarded to `run_llm_call()` alongside `tools` |
| `max_iterations` | `int` | `10` | Positive integer (`bool` / `<= 0` raises `ValueError`) |

### Turn Lifecycle & Error Semantics

1. Saves `initial_len = len(client.context_memory)` and calls `run_llm_call(client, prompt=prompt, ...)` on iteration 1 (`prompt=None` on subsequent tool-response iterations).
2. Records the initial user message once the first LLM call returns, then appends each assistant response via `history.add_assistant(...)`.
3. **Termination:** If `assistant_msg` has no `tool_calls`, `run()` returns `content` (stringified if non-`str`), falling back to `refusal` when `content is None`, or `""`.
4. **Recoverable LLM mistakes -> fed back to the model as `"Error: ..."` `tool` messages:**
   - Unknown tool name returned by the model (`Error: unknown tool '...'`)
   - Invalid or non-object JSON in `function.arguments` (`Error: invalid arguments...`)
   - Runtime exception raised inside `tool_registry.execute(...)` (`Error executing tool '...': ...`)
5. **Setup errors & mid-turn failures -> abort & atomic rollback (`history.rollback_to(initial_len)`):**
   - Model requests tool calls when `tools` is empty, or when a matched `Tool` has neither a Python `handler` nor CLI `command` (`ValueError`)
   - `iterations >= max_iterations` while tool calls remain (`RuntimeError`)
   - Missing `choices`/`message` on LLM response (`ValueError`), network/SDK exceptions, or duplicate/invalid tool call IDs (`MessageValidationError`)
6. **Tool return conversion:** `str` stays unchanged, `None` becomes `""`, and other objects serialize via `json.dumps()` with `str()` fallback before calling `history.add_tool_batch()`.

For one-off calls without instantiating `AgentRuntime`:

```python
from runtime import run_agent_loop

reply = run_agent_loop(client=client, prompt="Add 4 and 6.", tools=registry, max_iterations=5)
```

---

## 4. `Agent` Facade ([`agent.py`](../agent.py))

[`Agent`](../agent.py) is the high-level user-facing wrapper combining `LLMModel`, `MessageHistory`, `LLMClient`, `ToolRegistry`, and `AgentRuntime` into one reusable object.

### Constructing and Running in Python

```python
from agent import Agent
from tool_registry import ToolRegistry

tools = ToolRegistry.from_dicts([{"name": "add", "description": "Add two integers."}])
agent = Agent(
    model="gpt-4o",
    system_prompt="Be concise.",
    tools=tools,
    temperature=0.2,
).bind_many({"add": lambda a, b: a + b})

reply = agent.run("What is 2 + 3?")

# Spin up an isolated child agent with a scoped subset of tools
child = agent.spawn(name="readonly-helper", tool_names=["add"], max_iterations=3)

# Persist or restore validated conversation history
agent.save_history("history.json")
agent.load_history("history.json")

# Release shared `standard-docker` containers explicitly or via `with Agent(...) as agent:`
agent.close()
```

### Loading from YAML or JSON Configs (`from_yaml`, `from_json`, `from_file`)

```yaml
version: "1.0"
name: math_assistant
model: gpt-4o          # resolved against ModelRegistry when passed, or LLMModel(name="gpt-4o")
system_prompt: Solve math questions with tools.
temperature: 0.2
max_iterations: 8
tools:                 # tool names (via ToolRegistry), inline tool dicts, or a tools.yaml path
  - add
```

```python
agent = Agent.from_file(
    "agent.yaml",
    model_registry=model_registry,
    tool_registry=tool_registry,
)
```

