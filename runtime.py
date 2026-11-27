"""Minimal synchronous agent runtime with a `while True` tool loop.

Typical usage:
    model = LLMModel(name="gpt-4o", sdk_type=SDKType.OPENAI)
    client = LLMClient(model=model, context_memory=MessageHistory("Use tools carefully."))
    tools = ToolRegistry.from_file("tools.yaml")
    tools.bind("add", lambda a, b: a + b)
    reply = run_agent_loop(
        client=client,
        prompt="What is 2 + 3?",
        tools=tools,
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Dict, Mapping, Optional, Tuple, Union

from llm_client import LLMClient, run_llm_call
from message_history import MessageHistory
from tool_registry import ToolRegistry


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Read `key` from either a mapping or an object attribute.

    Why it exists:
        Provider responses and test stubs may expose fields like `choices` or
        `message` either as dictionary keys or as object attributes. Reading both
        shapes here keeps response unwrapping uniform.

    What it does:
    1. If `obj` is a `Mapping`, returns `obj.get(key, default)`.
    2. Otherwise returns `getattr(obj, key, default)`.

    Used in:
        `_extract_response_message()` — reads `"choices"` from `response` and
        `"message"` from `choices[0]`.

    Args:
        obj: Dictionary (`Mapping`) or Python object to inspect.
        key: Field or attribute name to look up.
        default: Fallback value returned when `key` is missing.

    Returns:
        Field/attribute value on `obj`, or `default` if absent.

    Example:
        ```python
        _get_field({"choices": [msg]}, "choices")  # -> [msg]
        ```
    """
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_response_message(response: Any) -> Any:
    """Extract the first choice's assistant message object or dict from an LLM response.

    Why it exists:
        Separates unwrapping the outer `response.choices[0].message` envelope
        from recording and validating the message inside `MessageHistory`, failing
        early with a clear `ValueError` if a response has no choices or message.

    What it does:
    1. Reads `choices` from `response` via `_get_field()` and raises `ValueError`
       if missing or empty.
    2. Reads `message` from `choices[0]`, raises `ValueError` if `None`, and
       returns the raw message object or dict for `MessageHistory.add_assistant()`.

    Used in:
        `AgentRuntime.run()` — extracts the model reply after each `run_llm_call()`.

    Args:
        response: Raw completion response object or dict returned by `run_llm_call()`.

    Returns:
        Raw assistant `message` object or dictionary from `choices[0]`.

    Raises:
        ValueError: If `response` contains no `choices` or the first choice has
            no `message`.

    Example:
        ```python
        raw_msg = _extract_response_message(response)
        assistant_msg = history.add_assistant(raw_msg)
        ```
    """
    choices = _get_field(response, "choices")
    if not choices:
        raise ValueError("LLM response did not contain any choices.")

    message = _get_field(choices[0], "message")
    if message is None:
        raise ValueError("LLM response choice did not contain a message.")
    return message


def _execute_tool_call(
    tool_call: Dict[str, Any],
    tool_registry: ToolRegistry,
) -> Tuple[str, str]:
    """Parse arguments, invoke the matching tool via `tool_registry`, and return `(tool_call_id, output)`.

    Why it exists:
        When the model makes a recoverable mistake (bad JSON arguments, unknown
        tool name, or a tool raising an exception), returning a descriptive error
        string to the model lets it self-correct on the next iteration instead of
        aborting the whole turn. Conversely, calling a tool when `tool_registry`
        is empty or the matched tool has no bound `handler` or `command` is a
        caller setup bug and raises immediately.

    What it does:
    1. Checks `tool_registry`:
       - Raises `ValueError` immediately if `tool_registry` is empty.
       - Looks up `fn_name` in `tool_registry`, returning an LLM-readable
         unknown-tool message if absent.
       - Raises `ValueError` immediately if the matched `Tool` has
         `not matched_tool.has_executor`.
    2. Parses `arguments` JSON (defaulting empty/whitespace strings to `{}`),
       requiring a JSON object (`dict`); returns an error string tuple on invalid
       JSON or non-object JSON.
    3. Executes `tool_registry.execute(fn_name, args)`, catching tool exceptions
       into an error string tuple.
    4. Converts the result to text (`str` unchanged, `None` -> `""`, others via
       `json.dumps` with `str()` fallback) and returns `(tc_id, output)`.

    Used in:
        `AgentRuntime.run()` — runs each requested tool call before recording
        results with `history.add_tool_batch(...)`.

    Args:
        tool_call: Normalized OpenAI tool call dict produced by `MessageHistory.add_assistant()`.
        tool_registry: `ToolRegistry` used to look up and execute requested tools.

    Returns:
        `(tool_call_id, output)` tuple ready for `MessageHistory.add_tool_batch()`.

    Raises:
        ValueError: If `tool_registry` is empty or the matched `Tool` has no
            `handler` or `command` configured.

    Example:
        ```python
        registry = ToolRegistry.from_dicts([{"name": "add", "description": "Add ints."}])
        registry.bind("add", lambda a, b: a + b)
        tc_id, out = _execute_tool_call(tool_call, registry)
        # -> ("call_1", "5")
        ```
    """
    tc_id = tool_call["id"]
    fn_name = tool_call["function"]["name"]
    raw_args = tool_call["function"]["arguments"]

    if not tool_registry:
        raise ValueError("Model requested tool calls, but no tools are registered in ToolRegistry.")
    matched_tool = tool_registry.get(fn_name)
    if matched_tool is None:
        return tc_id, f"Error: unknown tool '{fn_name}'."
    if not matched_tool.has_executor:
        raise ValueError(
            f"Model requested tool '{fn_name}', which has no handler or command configured."
        )

    try:
        args = json.loads(raw_args) if raw_args and raw_args.strip() else {}
        if not isinstance(args, dict):
            raise ValueError(f"Tool arguments for '{fn_name}' must decode to a JSON object.")
    except (json.JSONDecodeError, ValueError) as err:
        return tc_id, f"Error: invalid arguments for tool '{fn_name}': {err}"

    try:
        result = tool_registry.execute(fn_name, args)
    except Exception as err:
        return tc_id, f"Error executing tool '{fn_name}': {err}"

    if isinstance(result, str):
        output = result
    elif result is None:
        output = ""
    else:
        try:
            output = json.dumps(result)
        except TypeError:
            output = str(result)

    return tc_id, output


@dataclass
class AgentRuntime:
    """Basic agent runtime running a `while True` LLM/tool loop.

    Why it exists:
        Encapsulates a single typed `ToolRegistry`, iteration safety limits,
        and atomic per-turn history rollback around an `LLMClient` so
        multi-step tool conversations run safely in a single `.run(prompt)` call.

    Attributes:
        client: Configured `LLMClient` holding model settings and `MessageHistory`.
        tools: `ToolRegistry` containing registered/executable tools for this agent
            (defaults to an empty `ToolRegistry()`).
        tool_choice: Optional tool selection hint forwarded alongside `tools`.
        max_iterations: Maximum LLM round-trips allowed in one `run()` turn (`> 0`).
    """

    client: LLMClient
    tools: ToolRegistry = field(default_factory=ToolRegistry)
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    max_iterations: int = 10

    def __post_init__(self) -> None:
        """Validate `tools` and `max_iterations` at setup.

        Why it exists:
            Catches configuration bugs (`tools` not being a `ToolRegistry` or
            invalid `max_iterations`) immediately instead of failing midway
            through a live LLM turn.

        What it does:
        1. Checks `isinstance(self.tools, ToolRegistry)` (`TypeError` otherwise).
        2. Checks `max_iterations` is a positive integer and not a `bool`.

        Raises:
            TypeError: If `tools` is not a `ToolRegistry` instance.
            ValueError: If `max_iterations` is a `bool`, non-integer, or `<= 0`.
        """
        if not isinstance(self.tools, ToolRegistry):
            raise TypeError(
                f"tools must be a ToolRegistry instance, got {type(self.tools).__name__}."
            )
        if (
            isinstance(self.max_iterations, bool)
            or not isinstance(self.max_iterations, int)
            or self.max_iterations <= 0
        ):
            raise ValueError(f"max_iterations must be a positive integer, got {self.max_iterations!r}")

    def run(self, prompt: str) -> str:
        """Execute one turn through the `while True` agent loop and return final text.

        Why it exists:
            Lets the LLM request and run tools across multiple iterations while
            treating the entire turn atomically: if anything raises mid-turn,
            `client.context_memory` rolls back cleanly so conversation history is
            never left half-finished.

        What it does:
        1. Validates `prompt` is a non-empty string, `self.client.context_memory`
           is a `MessageHistory`, and `self.tools` is a `ToolRegistry`, saving
           `initial_len = len(history)`.
        2. Loops indefinitely (`while True`), incrementing `iterations` and calling
           `run_llm_call()` (`prompt=next_prompt` on pass 1, `prompt=None` afterwards).
        3. Records the initial user prompt via `history.add_user(next_prompt)` once
           the first LLM call succeeds, then clears `next_prompt = None`.
        4. Unwraps the model reply via `_extract_response_message()` and appends it
           through `history.add_assistant()`.
        5. If no `tool_calls` were requested, returns `content` (stringified if
           needed), or `refusal` when `content` is `None`, or `""`.
        6. Enforces `iterations < self.max_iterations` before invoking tools, raising
           `RuntimeError` if reached.
        7. Executes every tool call via `_execute_tool_call()` and records all tool
           replies atomically with `history.add_tool_batch()`.
        8. On any `BaseException`, calls `history.rollback_to(initial_len)` and re-raises.

        Args:
            prompt: Non-empty user prompt starting this agent turn.

        Returns:
            Final assistant text (or refusal string) once no tool calls remain.

        Raises:
            ValueError: If `prompt` is empty/whitespace, `run_llm_call` validation
                fails, response has missing choices/message, or tools are requested
                without registered/executable tools in `self.tools`.
            TypeError: If `client.context_memory` is not a `MessageHistory` or
                `self.tools` is not a `ToolRegistry`.
            MessageValidationError: If assistant/tool messages fail `MessageHistory`
                invariants (e.g. duplicate tool call IDs).
            RuntimeError: If `max_iterations` is reached without a final text reply.

        Example:
            ```python
            runtime = AgentRuntime(client=client, tools=tools)
            answer = runtime.run("Add 2 and 3.")
            ```
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        history = self.client.context_memory
        if not isinstance(history, MessageHistory):
            raise TypeError(
                f"client.context_memory must be a MessageHistory instance, got {type(history).__name__}."
            )

        if not isinstance(self.tools, ToolRegistry):
            raise TypeError(
                f"tools must be a ToolRegistry instance, got {type(self.tools).__name__}."
            )

        tools_payload = self.tools.to_openai_tools() or None
        initial_len = len(history)
        next_prompt: Optional[str] = prompt
        iterations = 0

        try:
            while True:
                iterations += 1
                response = run_llm_call(
                    self.client,
                    prompt=next_prompt,
                    tools=tools_payload,
                    tool_choice=self.tool_choice,
                )
                if next_prompt is not None:
                    history.add_user(next_prompt)
                    next_prompt = None

                raw_message = _extract_response_message(response)
                assistant_msg = history.add_assistant(raw_message)
                tool_calls = assistant_msg.get("tool_calls") or []

                if not tool_calls:
                    content = assistant_msg.get("content")
                    if content is not None:
                        return content if isinstance(content, str) else str(content)
                    refusal = assistant_msg.get("refusal")
                    return refusal if isinstance(refusal, str) else ""

                if iterations >= self.max_iterations:
                    raise RuntimeError(
                        f"Agent loop exceeded max_iterations ({self.max_iterations}) without a final response."
                    )

                tool_results = [
                    _execute_tool_call(tool_call, self.tools)
                    for tool_call in tool_calls
                ]
                history.add_tool_batch(tool_results)
        except BaseException:
            history.rollback_to(initial_len)
            raise


def run_agent_loop(
    client: LLMClient,
    prompt: str,
    tools: Optional[ToolRegistry] = None,
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    max_iterations: int = 10,
) -> str:
    """Run one turn through `AgentRuntime.run`.

    Why it exists:
        Provides a one-call functional shortcut for running an agent turn when
        callers do not need to keep or reuse an `AgentRuntime` instance.

    What it does:
    1. Defaults `tools=None` to an empty `ToolRegistry()` and passes it (along
       with `client`, `tool_choice`, and `max_iterations`) to `AgentRuntime`.
    2. Invokes `.run(prompt)` and returns its final response string.

    Args:
        client: Configured `LLMClient` holding model settings and `MessageHistory`.
        prompt: Non-empty user prompt starting this agent turn.
        tools: Optional `ToolRegistry` containing tools for this turn (`None`
            creates an empty `ToolRegistry()`).
        tool_choice: Optional tool choice setting forwarded alongside `tools`.
        max_iterations: Maximum LLM round-trips allowed before raising `RuntimeError`.

    Returns:
        Final assistant response string from `AgentRuntime.run()`.

    Raises:
        ValueError: Propagated from `AgentRuntime` or `run_llm_call` on invalid
            input, missing choices/messages, or unconfigured tool execution targets.
        TypeError: Propagated if `tools` or `client.context_memory` has an
            invalid type.
        MessageValidationError: Propagated if message history invariants fail.
        RuntimeError: Propagated if `max_iterations` is exceeded.

    Example:
        ```python
        reply = run_agent_loop(client, "Add 4 and 6.", tools=registry)
        ```
    """
    return AgentRuntime(
        client=client,
        tools=ToolRegistry() if tools is None else tools,
        tool_choice=tool_choice,
        max_iterations=max_iterations,
    ).run(prompt)
