"""Simple LLM client configuration and LiteLLM API call runner.

Typical usage:
    model = LLMModel(name="gpt-4o", sdk_type=SDKType.OPENAI)
    history = MessageHistory("You are concise.")
    client = LLMClient(model=model, temperature=0.2, context_memory=history)
    response = run_llm_call(client, prompt="Say hello.")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

try:
    import litellm  # type: ignore[import-not-found]
except ImportError:
    litellm = None

from llm_model import LLMModel, SDKType
from message_history import MessageHistory, MessageValidationError


_SDK_LITELLM_PREFIX: Dict[SDKType, Optional[str]] = {
    SDKType.OPENAI: None,
    SDKType.ANTHROPIC: "anthropic",
    SDKType.GOOGLE_GENAI: "gemini",
    SDKType.MISTRAL: "mistral",
    SDKType.COHERE: "cohere",
    SDKType.GROQ: "groq",
    SDKType.OLLAMA: "ollama",
    SDKType.AZURE_OPENAI: "azure",
    SDKType.AWS_BEDROCK: "bedrock",
    SDKType.CUSTOM: None,
}


def resolve_litellm_model_name(model: LLMModel) -> str:
    """Combine `model.sdk_type` and `model.name` for LiteLLM, passing custom/prefixed names through.

    Why it exists:
        LiteLLM expects provider prefixes on model strings (for example,
        `"gemini/gemini-2.5-pro"` even though `SDKType.GOOGLE_GENAI.value` is
        `"google_genai"`, and `"mistral/..."` for `SDKType.MISTRAL`). Mapping that
        once here lets callers configure `LLMModel` cleanly without memorizing
        LiteLLM's string conventions.

    What it does:
    1. If `model.name` already contains `"/"` (such as `"deepseek/deepseek-chat"`),
       returns `model.name` unchanged.
    2. Looks up the LiteLLM prefix for `model.sdk_type` in `_SDK_LITELLM_PREFIX`.
    3. Returns `f"{prefix}/{model.name}"` when a prefix exists, or plain
       `model.name` otherwise (`OPENAI` and `CUSTOM`).

    Args:
        model: `LLMModel` configuration holding `name` and `sdk_type`.

    Returns:
        Provider-formatted model identifier ready for `litellm.completion()` and
        `litellm.token_counter()`.

    Example:
        ```python
        resolve_litellm_model_name(LLMModel(name="gemini-2.5-pro", sdk_type=SDKType.GOOGLE_GENAI))
        # -> "gemini/gemini-2.5-pro"
        ```
    """
    if "/" in model.name:
        return model.name
    prefix = _SDK_LITELLM_PREFIX.get(model.sdk_type)
    if prefix:
        return f"{prefix}/{model.name}"
    return model.name


@dataclass
class LLMClient:
    """Holds reusable model settings and conversation context memory for LLM calls.

    Why it exists:
        Bundles the chosen `LLMModel`, sampling `temperature`, and validated
        `MessageHistory` into one reusable client object passed across repeated
        `run_llm_call()` and `AgentRuntime` invocations.

    Attributes:
        model: Target `LLMModel` specification (name, SDK type, token limits,
            env credential names, and `extra_kwargs`).
        temperature: Optional sampling temperature forwarded to LiteLLM when set.
        context_memory: Strictly typed `MessageHistory` storing the active
            conversation turns (defaults to an empty `MessageHistory()`).
    """

    model: LLMModel
    temperature: Optional[float] = None
    context_memory: MessageHistory = field(default_factory=MessageHistory)

    def __post_init__(self) -> None:
        """Validate that `context_memory` is strictly a `MessageHistory` instance.

        Why it exists:
            Fails immediately at construction if a caller passes a raw `list[dict]`
            or invalid object, instead of crashing later during a completion call.

        What it does:
        1. Checks `isinstance(self.context_memory, MessageHistory)`.
        2. Raises `TypeError` with the actual type name if it does not match.

        Raises:
            TypeError: If `context_memory` is not a `MessageHistory` instance.
        """
        if not isinstance(self.context_memory, MessageHistory):
            raise TypeError(
                f"context_memory must be a MessageHistory instance, got {type(self.context_memory).__name__}."
            )


def run_llm_call(
    client: LLMClient,
    prompt: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
) -> Any:
    """Run an LLM API completion call using LiteLLM for a prompt or existing context memory.

    Why it exists:
        Gives callers and `AgentRuntime` one safe gateway to `litellm.completion()`
        that checks conversation ordering locally, prevents prompts from exceeding
        `model.input_token_max_size`, resolves env credentials/base URLs, and
        forwards tool/model parameters consistently.

    What it does:
    1. Verifies `litellm` is importable and `client.context_memory` is a `MessageHistory`.
    2. Rejects whitespace-only string `tool_choice` values.
    3. Builds the outbound `messages` list via `client.context_memory.to_list()`:
       - If `prompt` is provided, checks `prompt` is non-empty, verifies no
         `pending_tool_call_ids` are waiting, and appends `{"role": "user", "content": prompt}`
         for this request without mutating `client.context_memory`.
       - If `prompt` is `None`, checks `client.context_memory` is non-empty and
         has no `pending_tool_call_ids`.
    4. Resolves the LiteLLM model identifier via `resolve_litellm_model_name()`.
    5. Runs `litellm.token_counter(...)` (including `tools` and `tool_choice` when
       `tools` is truthy) and rejects requests whose token count is `>= input_token_max_size`.
    6. Builds completion kwargs (`model`, `messages`, `max_tokens`, `**extra_kwargs`,
       plus optional `tools`/`tool_choice`, `temperature`, `api_key`, and `api_base`)
       and returns `litellm.completion(**kwargs)`.

    Args:
        client: Configured `LLMClient` holding model settings and `MessageHistory`.
        prompt: Optional new user message sent for this call (kept separate so
            follow-up tool-loop iterations can pass `None` and send only existing
            `context_memory`).
        tools: Optional list of OpenAI-style tool schema dicts available to the model.
        tool_choice: Optional tool selection directive (e.g. `"auto"`, `"required"`,
            or a tool dict); only forwarded when `tools` is non-empty.

    Returns:
        Raw response object returned by `litellm.completion(...)`.

    Raises:
        ImportError: If the `litellm` package is not installed.
        TypeError: If `client.context_memory` is not a `MessageHistory` instance.
        MessageValidationError: If `client.context_memory` has unanswered tool calls
            when sending the request.
        ValueError: If `prompt` is empty/whitespace, `prompt` and `context_memory`
            are both empty, `tool_choice` is a blank string, or token count reaches
            `client.model.input_token_max_size`.

    Example:
        ```python
        client = LLMClient(model=LLMModel(name="gpt-4o"), context_memory=MessageHistory("Be brief."))
        resp = run_llm_call(client, prompt="What is 2 + 2?")
        ```
    """
    if litellm is None:
        raise ImportError("litellm is not installed. Run: pip install litellm")

    if not isinstance(client.context_memory, MessageHistory):
        raise TypeError(
            f"client.context_memory must be a MessageHistory instance, got {type(client.context_memory).__name__}."
        )

    if isinstance(tool_choice, str) and not tool_choice.strip():
        raise ValueError("tool_choice cannot be empty.")

    if prompt is not None:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        if client.context_memory.pending_tool_call_ids:
            raise MessageValidationError(
                "Cannot send user prompt while tool calls are pending responses: "
                f"{client.context_memory.pending_tool_call_ids}."
            )
        messages = [*client.context_memory.to_list(), {"role": "user", "content": prompt}]
    else:
        if not client.context_memory:
            raise ValueError("Prompt cannot be empty when context_memory is empty.")
        if client.context_memory.pending_tool_call_ids:
            raise MessageValidationError(
                "Cannot call LLM while tool calls are pending responses: "
                f"{client.context_memory.pending_tool_call_ids}."
            )
        messages = client.context_memory.to_list()

    model_name = resolve_litellm_model_name(client.model)

    token_counter_kwargs: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
    }
    if tools:
        token_counter_kwargs["tools"] = tools
        if tool_choice is not None:
            token_counter_kwargs["tool_choice"] = tool_choice

    context_memory_total_size = litellm.token_counter(**token_counter_kwargs)
    if context_memory_total_size >= client.model.input_token_max_size:
        raise ValueError(
            f"context_memory_total_size ({context_memory_total_size}) must be smaller than "
            f"model.input_token_max_size ({client.model.input_token_max_size})."
        )

    kwargs: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": client.model.output_token_max_size,
        **client.model.extra_kwargs,
    }
    if tools:
        kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
    if client.temperature is not None:
        kwargs["temperature"] = client.temperature

    api_key = client.model.get_api_key()
    if api_key is not None:
        kwargs["api_key"] = api_key

    base_url = client.model.get_base_url()
    if base_url is not None:
        kwargs["api_base"] = base_url

    return litellm.completion(**kwargs)
