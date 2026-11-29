"""High-level `Agent` facade composing model, history, tools, and runtime loop.

Typical usage:
    from agent import Agent
    from tool_registry import ToolRegistry

    tools = ToolRegistry.from_yaml('''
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
    ''')
    agent = Agent(
        model="gpt-4o",
        system_prompt="Be concise.",
        tools=tools,
    )
    agent.bind("add", lambda a, b: a + b)
    reply = agent.run("What is 2 + 3?")
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Union

import yaml

from llm_client import LLMClient
from llm_model import LLMModel
from message_history import MessageHistory
from model_registry import ModelRegistry
from runtime import AgentRuntime
from tool_registry import ToolRegistry
from tools import Tool


_AGENT_ALLOWED_KEYS = frozenset(
    {
        "version",
        "name",
        "description",
        "model",
        "system_prompt",
        "system_role",
        "tools",
        "temperature",
        "tool_choice",
        "max_iterations",
    }
)


class Agent:
    """User-facing agent tying together `LLMModel`, `MessageHistory`, `ToolRegistry`, and `AgentRuntime`.

    Why it exists:
        Eliminates boilerplate manual wiring across `LLMModel`, `MessageHistory`,
        `LLMClient`, `ToolRegistry`, and `AgentRuntime`, while supporting both
        direct Python initialization and YAML/JSON config loading.

    Attributes:
        SCHEMA_VERSION: Default agent config schema version (`"1.0"`).
        SUPPORTED_SCHEMA_VERSIONS: Supported agent config versions (`{"1.0"}`).
        name: Human-readable identifier for this agent (default `"agent"`).
        description: Optional short description of the agent's purpose.
        tools: `ToolRegistry` containing schemas and bound handlers/commands.
        client: Underlying `LLMClient` holding `model`, `temperature`, and `context_memory`.
        tool_choice: Optional OpenAI tool selection hint forwarded to `AgentRuntime`.
        max_iterations: Maximum LLM round-trips per `run()` call (`> 0`).
    """

    SCHEMA_VERSION = "1.0"
    SUPPORTED_SCHEMA_VERSIONS = {"1.0"}

    def __init__(
        self,
        model: Union[LLMModel, str],
        *,
        name: str = "agent",
        description: Optional[str] = None,
        system_prompt: Optional[str] = None,
        system_role: Literal["system", "developer"] = "system",
        tools: Optional[ToolRegistry] = None,
        temperature: Optional[float] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        max_iterations: int = 10,
        context_memory: Optional[MessageHistory] = None,
        model_registry: Optional[ModelRegistry] = None,
    ) -> None:
        """Create a configured `Agent` ready to bind handlers and execute turns.

        Why it exists:
            Provides one clean entry point for building an agent in Python without
            manually creating `MessageHistory`, `LLMClient`, and `AgentRuntime`.

        What it does:
        1. Validates `name`, `description`, `temperature`, and optional `model_registry`.
        2. Resolves `model`:
           - Uses an `LLMModel` instance directly.
           - If `model` is a `str` and `model_registry` is given, looks up `model_registry[model]`.
           - If `model` is a `str` without `model_registry`, constructs `LLMModel(name=model)`.
        3. Validates `tools` is a `ToolRegistry` (defaulting `None` to empty `ToolRegistry()`).
        4. Validates or initializes `MessageHistory` (disallowing `system_prompt` and
           `context_memory` together so the active prefix is unambiguous).
        5. Constructs `self.client = LLMClient(...)` and validates runtime invariants
           via `AgentRuntime`.

        Args:
            model: `LLMModel` instance or model name string.
            name: Non-empty agent identifier string (defaults to `"agent"`).
            description: Optional description of the agent's role.
            system_prompt: Optional opening system/developer instruction string.
            system_role: Prefix role (`"system"` or `"developer"`) when `system_prompt` is set.
            tools: Optional `ToolRegistry` (`None` creates an empty `ToolRegistry()`).
            temperature: Optional sampling temperature (`int` or `float`, excluding `bool`).
            tool_choice: Optional OpenAI `tool_choice` directive forwarded during `run()`.
            max_iterations: Positive integer loop cap per turn (defaults to `10`).
            context_memory: Optional existing `MessageHistory` instance (mutually
                exclusive with `system_prompt`).
            model_registry: Optional `ModelRegistry` used when resolving a string `model`.

        Raises:
            TypeError: If any typed argument (`model`, `tools`, `context_memory`,
                `model_registry`, `temperature`) has an invalid type.
            ValueError: If `name` is empty, both `system_prompt` and `context_memory`
                are supplied, or `max_iterations` / `tool_choice` validation fails.
            KeyError: If `model` is a string and missing from `model_registry`.
            MessageValidationError: If `system_prompt` or `system_role` is invalid.

        Example:
            ```python
            agent = Agent(model="gpt-4o", system_prompt="Be concise.")
            ```
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Agent name must be a non-empty string.")
        if description is not None and not isinstance(description, str):
            raise TypeError(f"description must be a string or None, got {type(description).__name__}.")
        if model_registry is not None and not isinstance(model_registry, ModelRegistry):
            raise TypeError(
                f"model_registry must be a ModelRegistry instance, got {type(model_registry).__name__}."
            )
        if temperature is not None:
            if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
                raise TypeError(
                    f"temperature must be a number or None, got {type(temperature).__name__}."
                )
        if isinstance(tool_choice, str) and not tool_choice.strip():
            raise ValueError("tool_choice cannot be empty.")

        resolved_model = _resolve_agent_model(model, model_registry=model_registry)
        resolved_tools = ToolRegistry() if tools is None else tools
        if not isinstance(resolved_tools, ToolRegistry):
            raise TypeError(
                f"tools must be a ToolRegistry instance, got {type(resolved_tools).__name__}."
            )

        if context_memory is not None:
            if not isinstance(context_memory, MessageHistory):
                raise TypeError(
                    f"context_memory must be a MessageHistory instance, got {type(context_memory).__name__}."
                )
            if system_prompt is not None:
                raise ValueError("Pass either 'system_prompt' or 'context_memory', not both.")
            resolved_history = context_memory
        else:
            resolved_history = MessageHistory(
                system_prompt=system_prompt,
                system_role=system_role,
            )

        self.name: str = name.strip()
        self.description: Optional[str] = description
        self.tools: ToolRegistry = resolved_tools
        self.tool_choice: Optional[Union[str, Dict[str, Any]]] = tool_choice
        self.max_iterations: int = max_iterations
        self.client: LLMClient = LLMClient(
            model=resolved_model,
            temperature=float(temperature) if temperature is not None else None,
            context_memory=resolved_history,
        )

        # Validate runtime fields up front via AgentRuntime so bad config fails immediately.
        AgentRuntime(
            client=self.client,
            tools=self.tools,
            tool_choice=self.tool_choice,
            max_iterations=self.max_iterations,
        )

    @property
    def model(self) -> LLMModel:
        """Return the configured `LLMModel` stored on `self.client`."""
        return self.client.model

    @property
    def history(self) -> MessageHistory:
        """Return the active `MessageHistory` stored on `self.client`."""
        return self.client.context_memory

    @property
    def temperature(self) -> Optional[float]:
        """Return the configured sampling temperature from `self.client`."""
        return self.client.temperature

    @property
    def system_prompt(self) -> Optional[str]:
        """Return the active index-0 system/developer prompt text, or `None` if absent."""
        messages = self.history.to_list()
        if messages and messages[0].get("role") in ("system", "developer"):
            content = messages[0].get("content")
            return content if isinstance(content, str) else None
        return None

    def __repr__(self) -> str:
        """Return a concise developer representation summarizing identity, model, and tools."""
        return (
            f"Agent(name={self.name!r}, model={self.model.name!r}, "
            f"tools={self.tools.names()!r}, messages={len(self.history)})"
        )

    # --- Execution & tool wiring ---

    def run(self, prompt: str) -> str:
        """Execute one multi-step tool-calling turn through `AgentRuntime.run()`.

        Why it exists:
            Lets callers converse with an agent in a single call while retaining
            atomic rollback and tool-loop safety from `AgentRuntime`.

        What it does:
        1. Builds `AgentRuntime(client=self.client, tools=self.tools, ...)` using
           current agent settings.
        2. Invokes `.run(prompt)` and returns the final assistant reply string.

        Args:
            prompt: Non-empty user message starting this turn.

        Returns:
            Final assistant text (or refusal string) returned by `AgentRuntime.run()`.

        Raises:
            ValueError: If `prompt` is empty, LLM response is invalid, or a
                requested tool has no handler/command bound.
            TypeError: If `self.tools` or `self.client.context_memory` was mutated
                to an invalid type.
            RuntimeError: If `max_iterations` is exceeded.
        """
        return AgentRuntime(
            client=self.client,
            tools=self.tools,
            tool_choice=self.tool_choice,
            max_iterations=self.max_iterations,
        ).run(prompt)

    def bind(self, name: str, func: Callable[..., Any]) -> Tool:
        """Attach a Python callable to a tool registered on this agent.

        Args:
            name: Exact registered tool name.
            func: Callable accepting the tool's decoded keyword arguments.

        Returns:
            The updated `Tool` instance.
        """
        return self.tools.bind(name, func)

    def bind_many(self, handlers: Mapping[str, Callable[..., Any]]) -> Agent:
        """Bind multiple `{tool_name: callable}` handlers atomically and return `self`.

        Args:
            handlers: Mapping `{tool_name: callable}` matching tools in `self.tools`.

        Returns:
            This `Agent` instance for clean fluent chaining.
        """
        self.tools.bind_many(handlers)
        return self

    def register_tool(self, tool: Tool, *, overwrite: bool = False) -> Tool:
        """Register a `Tool` instance directly onto `self.tools`.

        Args:
            tool: Validated `Tool` instance to add.
            overwrite: When `True`, replaces an existing tool with the same name.

        Returns:
            The registered `Tool` instance.
        """
        return self.tools.register(tool, overwrite=overwrite)

    # --- Conversation state management ---

    def set_system_prompt(
        self,
        prompt: str,
        *,
        role: Literal["system", "developer"] = "system",
    ) -> dict[str, Any]:
        """Set or replace the static system/developer prefix at index `0`."""
        return self.history.set_system_prompt(prompt, role=role)

    def reset(self, *, keep_system: bool = True) -> None:
        """Clear conversation turns while optionally keeping the system prompt."""
        self.history.reset(keep_system=keep_system)

    def save_history(self, path: Union[str, os.PathLike], *, indent: Optional[int] = 2) -> None:
        """Write `self.history` as a validated OpenAI JSON array to `path`."""
        Path(path).write_text(self.history.to_json(indent=indent), encoding="utf-8")

    def load_history(self, path: Union[str, os.PathLike]) -> MessageHistory:
        """Load and validate a saved JSON conversation from `path` into `self.client`.

        Why it exists:
            Restores persisted turns safely through `MessageHistory.from_json()`
            so corrupted files fail immediately without half-loading state.

        Args:
            path: Filesystem path to a JSON array created by `save_history()` /
                `MessageHistory.to_json()`.

        Returns:
            The newly validated and active `MessageHistory` instance.
        """
        raw = Path(path).read_text(encoding="utf-8")
        restored = MessageHistory.from_json(raw)
        self.client.context_memory = restored
        return restored

    def close(self) -> None:
        """Stop and remove any shared Docker containers created by this agent's tools."""
        self.tools.close()

    def __enter__(self) -> Agent:
        """Enter context manager returning this `Agent`."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Exit context manager and release any Docker execution containers."""
        self.close()

    def spawn(
        self,
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        system_prompt: Optional[str] = None,
        system_role: Optional[Literal["system", "developer"]] = None,
        tool_names: Optional[Iterable[str]] = None,
        temperature: Optional[float] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        max_iterations: Optional[int] = None,
    ) -> Agent:
        """Create a fresh child `Agent` sharing model settings with optional tool scoping.

        Why it exists:
            Lets a coordinator or workflow spin up an isolated sub-agent with a
            clean `MessageHistory` and restricted `ToolRegistry.subset(...)`
            without sharing mutable conversation history.

        What it does:
        1. Scopes tools via `self.tools.subset(tool_names)` when `tool_names` is given,
           otherwise copies all currently registered tools via `self.tools.subset(self.tools.names())`.
        2. Copies model reference and defaults (`system_prompt`, `system_role`,
           `temperature`, `tool_choice`, `max_iterations`) unless overridden.
        3. Initializes and returns a new `Agent` with a fresh `MessageHistory`.

        Args:
            name: Optional child agent name (defaults to `f"{self.name}-child"`).
            description: Optional child description (defaults to `self.description`).
            system_prompt: Optional starting prompt (falls back to `self.system_prompt`).
            system_role: Prefix role used when `system_prompt` is resolved (defaults
                to the parent prefix role if inherited, otherwise `"system"`).
            tool_names: Optional subset of tool names from `self.tools` to expose.
            temperature: Optional override for `self.temperature`.
            tool_choice: Optional override for `self.tool_choice`.
            max_iterations: Optional override for `self.max_iterations`.

        Returns:
            New `Agent` instance with fresh conversation history.
        """
        selected_names = self.tools.names() if tool_names is None else tool_names
        scoped_tools = self.tools.subset(selected_names)
        messages = self.history.to_list()
        parent_role: Literal["system", "developer"] = (
            messages[0]["role"]
            if messages and messages[0].get("role") in ("system", "developer")
            else "system"
        )
        effective_prompt = self.system_prompt if system_prompt is None else system_prompt
        effective_role: Literal["system", "developer"] = (
            parent_role if system_role is None and system_prompt is None else (system_role or "system")
        )
        return Agent(
            model=self.model,
            name=f"{self.name}-child" if name is None else name,
            description=self.description if description is None else description,
            system_prompt=effective_prompt,
            system_role=effective_role,
            tools=scoped_tools,
            temperature=self.temperature if temperature is None else temperature,
            tool_choice=self.tool_choice if tool_choice is None else tool_choice,
            max_iterations=self.max_iterations if max_iterations is None else max_iterations,
        )

    # --- Serialization & declarative factories ---

    def to_dict(self) -> Dict[str, Any]:
        """Serialize agent configuration and registered tools into a plain dict.

        Why it exists:
            Produces a portable YAML/JSON-ready dictionary matching `from_dict()`,
            storing tool schemas (plus string `handler` / `command` fields from
            `Tool.to_dict()`) cleanly without unserializable Python callables.

        Returns:
            Dictionary describing this `Agent` configuration.
        """
        data: Dict[str, Any] = {
            "version": self.SCHEMA_VERSION,
            "name": self.name,
            "model": self.model.to_dict(),
        }
        if self.description is not None:
            data["description"] = self.description

        messages = self.history.to_list()
        if messages and messages[0].get("role") in ("system", "developer"):
            data["system_prompt"] = messages[0]["content"]
            if messages[0]["role"] != "system":
                data["system_role"] = messages[0]["role"]

        if self.temperature is not None:
            data["temperature"] = self.temperature
        if self.tool_choice is not None:
            data["tool_choice"] = self.tool_choice
        data["max_iterations"] = self.max_iterations
        if len(self.tools) > 0:
            data["tools"] = [tool.to_dict() for tool in self.tools]
        return data

    def to_json(self, indent: Optional[int] = 2) -> str:
        """Serialize the agent configuration to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def to_yaml(self) -> str:
        """Serialize the agent configuration to a YAML string preserving key order."""
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        model_registry: Optional[ModelRegistry] = None,
        tool_registry: Optional[ToolRegistry] = None,
        base_dir: Optional[Union[str, os.PathLike]] = None,
        require_version: bool = False,
    ) -> Agent:
        """Build a validated `Agent` from a dictionary configuration.

        Why it exists:
            Centralizes config validation, model/tool resolution, and optional
            version checking so `from_yaml()`, `from_json()`, and `from_file()`
            share one consistent loader.

        What it does:
        1. Validates `data` is a `Mapping` with no unknown keys outside `_AGENT_ALLOWED_KEYS`.
        2. Checks `"version"` (required if `require_version=True`, validated against
           `SUPPORTED_SCHEMA_VERSIONS` whenever present).
        3. Resolves `"model"` via `LLMModel`, `LLMModel.from_dict()`, or string lookup
           in `model_registry` (or `LLMModel(name=...)` when no `model_registry` is given).
        4. Resolves optional `"tools"` from a `ToolRegistry`, a catalog file path
           (`tools.yaml`), or a list of tool name strings (`tool_registry`) and/or
           inline tool dicts.
        5. Returns the initialized `Agent`.

        Note:
            This is a `@classmethod` on `Agent` (`cls` is passed automatically).

        Args:
            data: Mapping containing agent configuration (`"model"` required).
            model_registry: Optional `ModelRegistry` for resolving string `"model"` refs.
            tool_registry: Optional `ToolRegistry` for resolving string tool names.
            base_dir: Optional directory used to resolve relative `"tools"` file paths.
            require_version: When `True` (used by `from_file`), requires `"version"`.

        Returns:
            Initialized `Agent` instance.

        Raises:
            TypeError: If `data` or field containers have invalid types.
            ValueError: If unknown keys, missing `"model"`, bad `"version"`, or
                invalid tool/model fields appear.
            KeyError: If a referenced model or tool name is missing from the
                corresponding registry.
        """
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected a mapping for Agent config, got {type(data).__name__}.")
        if model_registry is not None and not isinstance(model_registry, ModelRegistry):
            raise TypeError(
                f"model_registry must be a ModelRegistry instance, got {type(model_registry).__name__}."
            )
        if tool_registry is not None and not isinstance(tool_registry, ToolRegistry):
            raise TypeError(
                f"tool_registry must be a ToolRegistry instance, got {type(tool_registry).__name__}."
            )

        unknown = set(data.keys()) - _AGENT_ALLOWED_KEYS
        if unknown:
            raise ValueError(f"Unsupported Agent config keys: {sorted(unknown)}.")

        if require_version and "version" not in data:
            raise ValueError("Missing required 'version' key in Agent config.")
        if "version" in data:
            version = data["version"]
            if not isinstance(version, str) or not version.strip():
                raise ValueError(
                    f"Expected 'version' to be a non-empty string, got {type(version).__name__}."
                )
            if version not in cls.SUPPORTED_SCHEMA_VERSIONS:
                raise ValueError(
                    f"Unsupported Agent config version '{version}'. "
                    f"Supported versions: {sorted(cls.SUPPORTED_SCHEMA_VERSIONS)}."
                )

        if "model" not in data or data["model"] is None:
            raise ValueError("Agent config requires a 'model' field.")
        model_spec = data["model"]
        if isinstance(model_spec, Mapping):
            resolved_model: Union[LLMModel, str] = LLMModel.from_dict(dict(model_spec))
        elif isinstance(model_spec, (LLMModel, str)):
            resolved_model = _resolve_agent_model(model_spec, model_registry=model_registry)
        else:
            raise TypeError(
                f"Agent 'model' must be an LLMModel, string name, or mapping, got {type(model_spec).__name__}."
            )

        resolved_tools = _resolve_agent_tools(
            data.get("tools"),
            tool_registry=tool_registry,
            base_dir=base_dir,
        )

        return cls(
            model=resolved_model,
            name=data.get("name", "agent"),
            description=data.get("description"),
            system_prompt=data.get("system_prompt"),
            system_role=data.get("system_role", "system"),
            tools=resolved_tools,
            temperature=data.get("temperature"),
            tool_choice=data.get("tool_choice"),
            max_iterations=data.get("max_iterations", 10),
        )

    @classmethod
    def from_yaml(
        cls,
        raw_yaml: str,
        *,
        model_registry: Optional[ModelRegistry] = None,
        tool_registry: Optional[ToolRegistry] = None,
    ) -> Agent:
        """Create an `Agent` directly from an inline YAML configuration string.

        Args:
            raw_yaml: Non-empty YAML mapping defining the agent configuration.
            model_registry: Optional `ModelRegistry` for resolving string model names.
            tool_registry: Optional `ToolRegistry` for resolving string tool names.

        Returns:
            Initialized `Agent` instance.

        Raises:
            TypeError: If `raw_yaml` is not a `str`.
            ValueError: If YAML is blank, invalid syntax, not a mapping, or fails validation.
        """
        if not isinstance(raw_yaml, str):
            raise TypeError(f"raw_yaml must be a string, got {type(raw_yaml).__name__}.")
        if not raw_yaml.strip():
            raise ValueError("YAML agent input cannot be empty.")
        try:
            parsed = yaml.safe_load(raw_yaml)
        except yaml.YAMLError as err:
            raise ValueError(f"Invalid YAML for Agent: {err}") from err
        if not isinstance(parsed, Mapping):
            raise ValueError(
                f"Expected a top-level YAML mapping for Agent, got {type(parsed).__name__}."
            )
        return cls.from_dict(
            parsed,
            model_registry=model_registry,
            tool_registry=tool_registry,
        )

    @classmethod
    def from_json(
        cls,
        raw_json: str,
        *,
        model_registry: Optional[ModelRegistry] = None,
        tool_registry: Optional[ToolRegistry] = None,
    ) -> Agent:
        """Create an `Agent` directly from a strict JSON configuration string.

        Args:
            raw_json: Non-empty JSON object string defining the agent configuration.
            model_registry: Optional `ModelRegistry` for resolving string model names.
            tool_registry: Optional `ToolRegistry` for resolving string tool names.

        Returns:
            Initialized `Agent` instance.

        Raises:
            TypeError: If `raw_json` is not a `str`.
            json.JSONDecodeError: If JSON syntax is invalid.
            ValueError: If blank, not a JSON object, or fails validation.
        """
        if not isinstance(raw_json, str):
            raise TypeError(f"raw_json must be a string, got {type(raw_json).__name__}.")
        if not raw_json.strip():
            raise ValueError("JSON agent input cannot be empty.")
        parsed = json.loads(raw_json)
        if not isinstance(parsed, Mapping):
            raise ValueError(
                f"Expected a top-level JSON object for Agent, got {type(parsed).__name__}."
            )
        return cls.from_dict(
            parsed,
            model_registry=model_registry,
            tool_registry=tool_registry,
        )

    @classmethod
    def from_file(
        cls,
        path: Union[str, os.PathLike],
        *,
        model_registry: Optional[ModelRegistry] = None,
        tool_registry: Optional[ToolRegistry] = None,
    ) -> Agent:
        """Load a versioned YAML or JSON agent config file (`version` required).

        Args:
            path: Filesystem path to a `.yaml`, `.yml`, or `.json` agent config.
            model_registry: Optional `ModelRegistry` for resolving string model names.
            tool_registry: Optional `ToolRegistry` for resolving string tool names.

        Returns:
            Initialized `Agent` instance.

        Raises:
            OSError: If reading `path` fails.
            json.JSONDecodeError: If a `.json` file has invalid JSON syntax.
            ValueError: If empty, invalid YAML, missing/unsupported `"version"`, or
                validation fails.
        """
        file_path = Path(path)
        content = file_path.read_text(encoding="utf-8")
        if not content.strip():
            raise ValueError(f"Agent configuration file '{file_path}' is empty.")

        suffix = file_path.suffix.lower()
        if suffix == ".json":
            raw_data = json.loads(content)
        elif suffix in (".yaml", ".yml"):
            try:
                raw_data = yaml.safe_load(content)
            except yaml.YAMLError as err:
                raise ValueError(f"Invalid YAML in '{file_path}': {err}") from err
        else:
            try:
                raw_data = json.loads(content)
            except json.JSONDecodeError:
                try:
                    raw_data = yaml.safe_load(content)
                except yaml.YAMLError as err:
                    raise ValueError(
                        f"Could not parse '{file_path}' as JSON or YAML: {err}"
                    ) from err

        if not isinstance(raw_data, Mapping):
            raise ValueError(
                f"Expected a top-level mapping in '{file_path}', got {type(raw_data).__name__}."
            )

        return cls.from_dict(
            raw_data,
            model_registry=model_registry,
            tool_registry=tool_registry,
            base_dir=file_path.parent,
            require_version=True,
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_agent_model(
    model: Union[LLMModel, str],
    *,
    model_registry: Optional[ModelRegistry] = None,
) -> LLMModel:
    """Resolve an `LLMModel` from an instance or model name string.

    Why it exists:
        Keeps `Agent.__init__()` and `Agent.from_dict()` uniform regardless of
        whether a caller passes a full `LLMModel`, looks up a name inside a
        `ModelRegistry`, or passes a bare model name like `"gpt-4o"`.

    What it does:
    1. Returns `model` directly when it is already an `LLMModel`.
    2. For a non-empty `str`, looks up `model_registry[name]` if `model_registry`
       is provided, otherwise constructs `LLMModel(name=name)`.

    Args:
        model: `LLMModel` instance or non-empty model identifier string.
        model_registry: Optional `ModelRegistry` for looking up named configs.

    Returns:
        Validated `LLMModel` instance.

    Raises:
        TypeError: If `model` is neither an `LLMModel` nor a `str`.
        ValueError: If a string `model` is blank.
        KeyError: If `model` is missing from a provided `model_registry`.
    """
    if isinstance(model, LLMModel):
        return model
    if isinstance(model, str):
        model_name = model.strip()
        if not model_name:
            raise ValueError("Agent model name cannot be empty.")
        if model_registry is not None:
            if model_name not in model_registry:
                raise KeyError(f"Model '{model_name}' not found in ModelRegistry.")
            return model_registry[model_name]
        return LLMModel(name=model_name)
    raise TypeError(f"model must be an LLMModel or str, got {type(model).__name__}.")


def _resolve_agent_tools(
    tools_spec: Any,
    *,
    tool_registry: Optional[ToolRegistry] = None,
    base_dir: Optional[Union[str, os.PathLike]] = None,
) -> ToolRegistry:
    """Build an agent's `ToolRegistry` from `None`, `ToolRegistry`, path, or list.

    Why it exists:
        Allows agent YAML/JSON configs and `Agent.from_dict()` to omit `tools`,
        reference an external `tools.yaml` catalog relative to the config file,
        select named tools from a shared `ToolRegistry`, or embed inline dicts.

    What it does:
    1. Maps `None` to an empty `ToolRegistry()` and passes `ToolRegistry` objects
       through directly.
    2. Loads `str` / `os.PathLike` values via `ToolRegistry.from_file()` (resolving
       relative paths against `base_dir` unless a CWD path exists when `rel_candidate` does not).
    3. For a `list`, resolves `str` names against `tool_registry`, converts mapping
       entries via `Tool.from_dict()`, rejects duplicate tool names, and returns
       a new `ToolRegistry`.

    Args:
        tools_spec: `None`, `ToolRegistry`, file path string, or list of names/dicts/`Tool`.
        tool_registry: Optional `ToolRegistry` used to resolve string tool names.
        base_dir: Optional parent directory used when resolving relative file paths.

    Returns:
        Validated `ToolRegistry` for the constructed `Agent`.

    Raises:
        TypeError: If `tools_spec` or any list entry has an unsupported type.
        ValueError: If string tool names lack `tool_registry` or duplicate names appear.
        KeyError: If a named tool is not present in `tool_registry`.
    """
    if tools_spec is None:
        return ToolRegistry()
    if isinstance(tools_spec, ToolRegistry):
        return tools_spec
    if isinstance(tools_spec, (str, os.PathLike)):
        candidate = Path(tools_spec)
        if not candidate.is_absolute() and base_dir is not None:
            rel_candidate = Path(base_dir) / candidate
            if rel_candidate.exists() or not candidate.exists():
                candidate = rel_candidate
        return ToolRegistry.from_file(candidate)
    if not isinstance(tools_spec, list):
        raise TypeError(
            "Agent 'tools' config must be a ToolRegistry, catalog path, or list of tool names/dicts, "
            f"got {type(tools_spec).__name__}."
        )

    selected: List[Tool] = []
    seen_names: set[str] = set()
    for idx, entry in enumerate(tools_spec):
        if isinstance(entry, str):
            if tool_registry is None:
                raise ValueError(
                    f"Tool name '{entry}' at tools[{idx}] requires a 'tool_registry' to resolve."
                )
            if entry not in tool_registry:
                raise KeyError(f"Tool '{entry}' not found in ToolRegistry.")
            tool = tool_registry[entry]
        elif isinstance(entry, Mapping):
            tool = Tool.from_dict(dict(entry))
        elif isinstance(entry, Tool):
            tool = entry
        else:
            raise TypeError(
                f"Agent tools[{idx}] must be a tool name string, mapping, or Tool, "
                f"got {type(entry).__name__}."
            )
        if tool.name in seen_names:
            raise ValueError(f"Duplicate tool '{tool.name}' in Agent 'tools' list.")
        seen_names.add(tool.name)
        selected.append(tool)
    if tool_registry is not None:
        return ToolRegistry(
            selected,
            version=tool_registry.version,
            execution_environments=tool_registry.execution_environments.values(),
            workspace_dir=tool_registry.workspace_dir,
        )
    return ToolRegistry(selected)
