"""Registry and catalog loader for OpenAI-compatible `Tool` definitions.

Typical usage:
    yaml_config = '''
    version: "1.0"
    tools:
      - name: add
        description: Add two integers.
        parameters:
          type: object
          properties:
            a:
              type: integer
              description: First integer.
            b:
              type: integer
              description: Second integer.
          required: [a, b]
    '''

    registry = ToolRegistry.from_yaml(yaml_config)
    registry.bind("add", lambda a, b: a + b)
    openai_tools = registry.to_openai_tools()
    result = registry.execute("add", {"a": 2, "b": 3})  # -> 5
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import yaml

from tools import Tool


class ToolRegistry:
    """Manages a collection of `Tool` definitions loaded from YAML, JSON, or code.

    Why it exists:
        Replaces separate hand-maintained schema lists and handler dictionaries
        with one name-keyed registry that parses tool catalogs from YAML/JSON,
        guards against duplicate names, generates OpenAI `tools=[...]` schemas,
        dispatches bound/dotted handlers, and filters tool subsets cleanly.

    Attributes:
        SCHEMA_VERSION: Default catalog schema version (`"1.0"`).
        SUPPORTED_SCHEMA_VERSIONS: Supported catalog schema versions (`{"1.0"}`).
        version: Active schema version tracked for this registry instance.
    """

    SCHEMA_VERSION = "1.0"
    SUPPORTED_SCHEMA_VERSIONS = {"1.0"}

    def __init__(
        self,
        tools: Optional[Iterable[Tool]] = None,
        version: str = SCHEMA_VERSION,
    ) -> None:
        """Initialize a `ToolRegistry` with optional starting `Tool` instances.

        Why it exists:
            Creates an empty tool catalog keyed by `tool.name`, verifies schema
            `version`, and optionally registers an initial set of `Tool` objects.

        What it does:
        1. Validates `version` is in `self.SUPPORTED_SCHEMA_VERSIONS`.
        2. Initializes `self._tools` as an empty dictionary keyed by `tool.name`.
        3. If `tools` is provided, inserts every entry via `self.register_many(tools)`.

        Args:
            tools: Optional iterable of `Tool` instances to register initially.
            version: Catalog schema version string (defaults to `SCHEMA_VERSION`).

        Raises:
            ValueError: If `version` is unsupported or `tools` has duplicate names.
            TypeError: If any entry in `tools` is not a `Tool` instance.

        Example:
            ```python
            registry = ToolRegistry([Tool(name="ping", description="Check health.")])
            ```
        """
        if not isinstance(version, str) or version not in self.SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported schema version {version!r}. "
                f"Supported versions: {sorted(self.SUPPORTED_SCHEMA_VERSIONS)}."
            )
        self.version: str = version
        self._tools: Dict[str, Tool] = {}
        if tools is not None:
            self.register_many(tools)

    def __len__(self) -> int:
        """Return the number of registered tools (invoked by `len(registry)`).

        Returns:
            Count of tools stored in the registry.
        """
        return len(self._tools)

    def __iter__(self) -> Iterator[Tool]:
        """Iterate over registered `Tool` instances in insertion order.

        Returns:
            Iterator yielding each stored `Tool`.
        """
        return iter(self._tools.values())

    def __contains__(self, item: object) -> bool:
        """Check whether a tool name or equal `Tool` exists in the registry.

        Why it exists:
            Supports clean membership checks like `"add" in registry` or
            `tool_obj in registry`.

        What it does:
        1. If `item` is a `str`, checks whether that name exists in `self._tools`.
        2. If `item` is a `Tool`, checks that `item.name` is registered and equal.
        3. Returns `False` for all other types.

        Args:
            item: Tool name string or `Tool` instance.

        Returns:
            `True` if present (and equal, for a `Tool` instance); `False` otherwise.
        """
        if isinstance(item, str):
            return item in self._tools
        if isinstance(item, Tool):
            return item.name in self._tools and self._tools[item.name] == item
        return False

    def __getitem__(self, name: str) -> Tool:
        """Look up a registered `Tool` by exact `name` (`registry[name]`).

        Args:
            name: Registered tool name key.

        Returns:
            Matching `Tool` instance.

        Raises:
            KeyError: If `name` is not registered.
        """
        return self._tools[name]

    def __repr__(self) -> str:
        """Return a concise developer representation listing registered tool names.

        Returns:
            String representation like `ToolRegistry(tools=['add', 'weather'])`.
        """
        return f"ToolRegistry(tools={list(self._tools.keys())!r})"

    # --- Registration & handler binding ---

    def register(self, tool: Tool, *, overwrite: bool = False) -> Tool:
        """Register one `Tool` instance in the registry.

        Why it exists:
            Stores a validated `Tool` under its unique `tool.name` while
            preventing accidental silent overwrites unless `overwrite=True`.

        What it does:
        1. Verifies `isinstance(tool, Tool)` (`TypeError` otherwise).
        2. Checks whether `tool.name` already exists and raises `ValueError` unless
           `overwrite=True`.
        3. Stores `self._tools[tool.name] = tool` and returns `tool`.

        Args:
            tool: Validated `Tool` instance to add.
            overwrite: When `True`, replaces an existing tool with the same name.

        Returns:
            The registered `Tool` instance.

        Raises:
            TypeError: If `tool` is not a `Tool` instance.
            ValueError: If `tool.name` is already registered and `overwrite=False`.

        Example:
            ```python
            registry.register(Tool.from_yaml(yaml_str))
            ```
        """
        if not isinstance(tool, Tool):
            raise TypeError(f"Expected Tool instance, got {type(tool).__name__}.")
        if tool.name in self._tools and not overwrite:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool
        return tool

    def register_many(self, tools: Iterable[Tool], *, overwrite: bool = False) -> List[Tool]:
        """Register multiple `Tool` instances atomically (all succeed or none change).

        Why it exists:
            Prevents partial updates when registering a batch of tools if a later
            entry has a duplicate name or invalid type.

        What it does:
        1. Collects all items into a list and validates every item is a `Tool` with
           no internal duplicate names (unless `overwrite=True`) and no conflicts
           against `self._tools` (unless `overwrite=True`).
        2. Commits all tools into `self._tools` and returns them.

        Args:
            tools: Iterable of `Tool` instances to register.
            overwrite: Passed through to overwrite semantics when `True`.

        Returns:
            List of registered `Tool` instances in input order.

        Raises:
            TypeError: If any item is not a `Tool` instance.
            ValueError: If any name collides with an existing tool (or within the
                batch) when `overwrite=False`.

        Example:
            ```python
            registry.register_many([tool_a, tool_b], overwrite=True)
            ```
        """
        items = list(tools)
        seen_in_batch: set[str] = set()
        for tool in items:
            if not isinstance(tool, Tool):
                raise TypeError(f"Expected Tool instance, got {type(tool).__name__}.")
            if not overwrite:
                if tool.name in self._tools:
                    raise ValueError(f"Tool '{tool.name}' is already registered.")
                if tool.name in seen_in_batch:
                    raise ValueError(f"Duplicate tool '{tool.name}' in batch.")
            seen_in_batch.add(tool.name)

        for tool in items:
            self._tools[tool.name] = tool
        return items

    def register_dict(self, data: Mapping[str, Any], *, overwrite: bool = False) -> Tool:
        """Create and register one `Tool` from a dictionary specification.

        Why it exists:
            Shortcut for adding a tool straight from an already-parsed mapping
            without manually calling `Tool.from_dict()` first.

        What it does:
        1. Converts `data` into a `Tool` via `Tool.from_dict(dict(data))`.
        2. Registers and returns it via `self.register(..., overwrite=overwrite)`.

        Args:
            data: Dictionary holding tool fields (`name`, `description`, etc.).
            overwrite: When `True`, replaces any existing tool with the same name.

        Returns:
            The newly registered `Tool` instance.

        Raises:
            TypeError: If `data` is not a mapping or field types are invalid.
            ValueError: If validation fails or a name collides with `overwrite=False`.

        Example:
            ```python
            registry.register_dict({"name": "ping", "description": "Check health."})
            ```
        """
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected mapping for register_dict, got {type(data).__name__}.")
        return self.register(Tool.from_dict(dict(data)), overwrite=overwrite)

    def register_yaml(self, raw_yaml: str, *, overwrite: bool = False) -> List[Tool]:
        """Parse and register one tool or a tool catalog directly from a YAML string.

        Why it exists:
            Lets callers register tools straight from an inline YAML snippet, a
            YAML list of tools, or a full versioned `{"version": "1.0", "tools": [...]}`
            YAML catalog string without needing a temporary file on disk.

        What it does:
        1. Validates `raw_yaml` is a non-empty string and parses it with `yaml.safe_load()`.
        2. Delegates parsed root normalization and atomic batch registration to
           `self._register_parsed_data()`.

        Args:
            raw_yaml: YAML string defining a versioned catalog, a list of tools,
                or a single tool mapping.
            overwrite: When `True`, replaces existing tools sharing registered names.

        Returns:
            List of newly registered `Tool` instances.

        Raises:
            TypeError: If `raw_yaml` is not a string or inner fields have bad types.
            ValueError: If YAML syntax is invalid, schema checks fail, or tool names
                collide when `overwrite=False`.

        Example:
            ```python
            registry.register_yaml('''
            name: add
            description: Add two integers.
            parameters:
              type: object
              properties:
                a: { type: integer }
                b: { type: integer }
              required: [a, b]
            ''')
            ```
        """
        if not isinstance(raw_yaml, str):
            raise TypeError(f"raw_yaml must be a string, got {type(raw_yaml).__name__}.")
        if not raw_yaml.strip():
            raise ValueError("YAML tool input cannot be empty.")

        try:
            parsed = yaml.safe_load(raw_yaml)
        except yaml.YAMLError as err:
            raise ValueError(f"Invalid YAML for ToolRegistry: {err}") from err

        return self._register_parsed_data(parsed, source="YAML string", overwrite=overwrite)

    def register_json(self, raw_json: str, *, overwrite: bool = False) -> List[Tool]:
        """Parse and register one tool or a tool catalog directly from a JSON string.

        Why it exists:
            Mirrors `register_yaml()` for callers storing or receiving tool
            definitions as strict JSON strings.

        What it does:
        1. Validates `raw_json` is a non-empty string and parses it with `json.loads()`.
        2. Delegates parsed root normalization and atomic batch registration to
           `self._register_parsed_data()`.

        Args:
            raw_json: JSON string defining a versioned catalog, a list of tools,
                or a single tool object.
            overwrite: When `True`, replaces existing tools sharing registered names.

        Returns:
            List of newly registered `Tool` instances.

        Raises:
            TypeError: If `raw_json` is not a string or inner fields have bad types.
            json.JSONDecodeError: If JSON syntax is invalid.
            ValueError: If `raw_json` is blank, schema checks fail, or tool names
                collide when `overwrite=False`.

        Example:
            ```python
            registry.register_json('{"name": "ping", "description": "Health check."}')
            ```
        """
        if not isinstance(raw_json, str):
            raise TypeError(f"raw_json must be a string, got {type(raw_json).__name__}.")
        if not raw_json.strip():
            raise ValueError("JSON tool input cannot be empty.")

        parsed = json.loads(raw_json)
        return self._register_parsed_data(parsed, source="JSON string", overwrite=overwrite)

    def _register_parsed_data(
        self,
        parsed: Any,
        *,
        source: str,
        overwrite: bool = False,
    ) -> List[Tool]:
        """Validate decoded YAML/JSON root data and register its tools atomically.

        Why it exists:
            Shares one validation and registration path across `register_yaml()`
            and `register_json()` for catalogs, single-tool mappings, and lists.

        What it does:
        1. Inspects `parsed`:
           - Catalog dict (`"version"` or `"tools"` present): validates via
             `_parse_catalog_payload()` and converts each item via `Tool.from_dict()`.
           - Single-tool dict: converts `[Tool.from_dict(parsed)]`.
           - Non-empty list of dicts: converts `[Tool.from_dict(item) for item in parsed]`.
        2. Registers all tools atomically via `self.register_many(..., overwrite=overwrite)`.
        3. Updates `self.version` if a catalog version was present and returns the tools.

        Used in:
            `ToolRegistry.register_yaml()` and `ToolRegistry.register_json()`.

        Args:
            parsed: Decoded Python object produced by `yaml.safe_load()` or `json.loads()`.
            source: Human-readable label included in schema error messages.
            overwrite: Passed through to `self.register_many()`.

        Returns:
            List of registered `Tool` instances.

        Raises:
            ValueError: If `parsed` shape, catalog schema, or tool validation fails,
                or if names collide while `overwrite=False`.
        """
        catalog_version: Optional[str] = None
        if isinstance(parsed, dict) and ("version" in parsed or "tools" in parsed):
            catalog_version, raw_items = _parse_catalog_payload(
                parsed, source=source, supported_versions=self.SUPPORTED_SCHEMA_VERSIONS
            )
            built = [Tool.from_dict(item) for item in raw_items]
        elif isinstance(parsed, dict):
            built = [Tool.from_dict(parsed)]
        elif isinstance(parsed, list):
            if not parsed:
                raise ValueError(f"{source} tool list cannot be empty.")
            built = []
            for idx, item in enumerate(parsed):
                if not isinstance(item, dict):
                    raise ValueError(
                        f"Tool entry at index {idx} in {source} must be a mapping/object, "
                        f"got {type(item).__name__}."
                    )
                built.append(Tool.from_dict(item))
        else:
            raise ValueError(
                f"Expected a mapping or list of tool mappings in {source}, "
                f"got {type(parsed).__name__}."
            )

        registered = self.register_many(built, overwrite=overwrite)
        if catalog_version is not None:
            self.version = catalog_version
        return registered

    def bind(self, name: str, func: Callable[..., Any]) -> Tool:
        """Attach a Python callable handler to a registered tool by `name`.

        Why it exists:
            Connects YAML-loaded tool schemas cleanly to Python implementations in
            code without hardcoding import strings inside YAML.

        What it does:
        1. Looks up `name` in `self._tools` (`KeyError` if missing).
        2. Calls `tool.bind(func)` and returns the updated `Tool`.

        Args:
            name: Exact name of an already-registered tool.
            func: Callable accepting the tool's keyword arguments.

        Returns:
            The updated `Tool` instance.

        Raises:
            KeyError: If no tool with `name` is registered.
            TypeError: If `func` is not callable.

        Example:
            ```python
            registry.bind("add", lambda a, b: a + b)
            ```
        """
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' is not registered.")
        return self._tools[name].bind(func)

    def bind_many(self, handlers: Mapping[str, Callable[..., Any]]) -> None:
        """Bind multiple `{tool_name: callable}` handlers atomically.

        Why it exists:
            Lets callers wire all Python functions to a YAML-loaded `ToolRegistry`
            in one call, validating every name and callable before applying changes.

        What it does:
        1. Verifies `handlers` is a `Mapping`.
        2. Checks every name exists in `self._tools` (`KeyError` if missing) and
           every value is callable (`TypeError` otherwise).
        3. Binds every `(name, func)` pair cleanly.

        Args:
            handlers: Mapping `{tool_name: callable}` for registered tools.

        Raises:
            TypeError: If `handlers` is not a mapping or any value is not callable.
            KeyError: If any tool name in `handlers` is not registered.

        Example:
            ```python
            registry.bind_many({"add": add, "ping": ping})
            ```
        """
        if not isinstance(handlers, Mapping):
            raise TypeError(f"handlers must be a mapping, got {type(handlers).__name__}.")
        for name, func in handlers.items():
            if name not in self._tools:
                raise KeyError(f"Tool '{name}' is not registered.")
            if not callable(func):
                raise TypeError(f"Handler for tool '{name}' must be callable.")
        for name, func in handlers.items():
            self._tools[name].bind(func)

    # --- Lookup, subset & removal ---

    def get(self, name: str, default: Optional[Tool] = None) -> Optional[Tool]:
        """Return the registered `Tool` for `name`, or `default` if not found.

        Why it exists:
            Safe optional lookup that avoids `KeyError` when checking if a tool exists.

        What it does:
        1. Looks up `name` in `self._tools` and returns it or `default`.

        Args:
            name: Tool name to look up.
            default: Fallback value returned if `name` is missing.

        Returns:
            Matching `Tool` instance if registered, otherwise `default`.
        """
        return self._tools.get(name, default)

    def remove(self, name: str) -> Tool:
        """Remove and return a registered tool by `name`.

        Why it exists:
            Lets callers drop unwanted or obsolete tools while failing clearly
            if the name is not registered.

        What it does:
        1. Checks `name in self._tools` (`KeyError` otherwise).
        2. Pops and returns `self._tools.pop(name)`.

        Args:
            name: Name of the tool to remove.

        Returns:
            Removed `Tool` instance.

        Raises:
            KeyError: If no tool named `name` is registered.
        """
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' is not registered.")
        return self._tools.pop(name)

    def clear(self) -> None:
        """Remove all tools from the registry while keeping `self.version`.

        What it does:
        1. Clears `self._tools` in place.
        """
        self._tools.clear()

    def list_tools(self) -> List[Tool]:
        """Return a list of all registered `Tool` instances in insertion order.

        Why it exists:
            Hands callers a snapshot list without exposing the internal dictionary.

        What it does:
        1. Copies `self._tools.values()` into a new `list`.

        Returns:
            List of registered `Tool` instances.
        """
        return list(self._tools.values())

    def names(self) -> List[str]:
        """Return a list of all registered tool names in insertion order.

        Why it exists:
            Lets callers inspect available tool names without reading full schemas.

        What it does:
        1. Copies `self._tools.keys()` into a new `list`.

        Returns:
            List of registered tool name strings.
        """
        return list(self._tools.keys())

    def subset(self, names: Iterable[str]) -> ToolRegistry:
        """Return a new `ToolRegistry` containing only the named tools.

        Why it exists:
            Prepares clean tool scoping (for example, matching a skill's
            `allowed-tools` list or creating a read-only agent view) without
            mutating the main registry.

        What it does:
        1. Validates every requested name exists in `self._tools` (`KeyError` if missing).
        2. Builds and returns a new `ToolRegistry` preserving `self.version` and
           requested tool order (deduplicating repeated names cleanly).

        Args:
            names: Iterable of registered tool names to include.

        Returns:
            New `ToolRegistry` containing only the selected `Tool` objects.

        Raises:
            KeyError: If any requested tool name is not registered.

        Example:
            ```python
            read_only = registry.subset(["read_file", "search"])
            ```
        """
        selected: List[Tool] = []
        seen: set[str] = set()
        for name in names:
            if name not in self._tools:
                raise KeyError(f"Tool '{name}' is not registered.")
            if name not in seen:
                seen.add(name)
                selected.append(self._tools[name])
        return ToolRegistry(tools=selected, version=self.version)

    # --- OpenAI export & execution ---

    def to_openai_tools(self) -> List[Dict[str, Any]]:
        """Export every registered tool as OpenAI Chat Completions schema dicts.

        Why it exists:
            Produces the exact `tools=[...]` payload expected by `run_llm_call()`
            and `litellm.completion()`.

        What it does:
        1. Calls `tool.to_openai_schema()` for every tool in `self._tools.values()`.

        Returns:
            List of OpenAI `{"type": "function", "function": {...}}` dicts.

        Example:
            ```python
            schemas = registry.to_openai_tools()
            ```
        """
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def execute(self, name: str, args: Optional[Mapping[str, Any]] = None) -> Any:
        """Execute a registered tool by `name` using `args`.

        Why it exists:
            Lets `AgentRuntime` (or callers) invoke any tool in the registry by
            the name returned in an LLM tool call.

        What it does:
        1. Checks `name` exists in `self._tools` (`KeyError` if not registered).
        2. Delegates execution to `self._tools[name].execute(args)`.

        Args:
            name: Exact registered tool name.
            args: Optional dictionary of arguments decoded from tool-call JSON.

        Returns:
            Return value produced by the tool's handler.

        Raises:
            KeyError: If `name` is not registered.
            ValueError: If the tool has no handler configured or path is invalid.
            TypeError: If `args` is not a mapping/None.
        """
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' is not registered.")
        return self._tools[name].execute(args)

    # --- File I/O & serialization ---

    @classmethod
    def _parse_tools_file(
        cls, path: Union[str, os.PathLike]
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Read and validate a versioned YAML or JSON tool catalog file.

        Why it exists:
            Isolates file reading, format detection (`.json` vs `.yaml`/`.yml`),
            and top-level schema validation (`"version"` + `"tools"`) so broken
            files fail before modifying a registry.

        What it does:
        1. Reads `path` as UTF-8 text and rejects blank/empty files.
        2. Parses JSON (`.json`), YAML (`.yaml`/`.yml`), or JSON-with-YAML-fallback
           for unrecognized extensions.
        3. Validates top-level `"version"` and `"tools"` via `_parse_catalog_payload()`.
        4. Returns `(version, items)`.

        Used in:
            `ToolRegistry.load_file()` — parses and validates disk files before
            constructing `Tool` objects.

        Note:
            This is a `@classmethod` on `ToolRegistry` (`cls` is passed automatically).

        Args:
            path: Filesystem path to a `.yaml`, `.yml`, or `.json` tool catalog.

        Returns:
            2-tuple `(version, items)` containing the schema version and raw tool dicts.

        Raises:
            OSError: If reading `path` fails.
            json.JSONDecodeError: If a `.json` file has invalid JSON syntax.
            ValueError: If file content is blank, invalid YAML, missing `"version"`
                or `"tools"`, uses an unsupported version, or has non-dict entries.
        """
        file_path = Path(path)
        content = file_path.read_text(encoding="utf-8")
        if not content.strip():
            raise ValueError(f"Tool configuration file '{file_path}' is empty.")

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

        return _parse_catalog_payload(
            raw_data, source=f"'{file_path}'", supported_versions=cls.SUPPORTED_SCHEMA_VERSIONS
        )

    def load_file(
        self, path: Union[str, os.PathLike], *, overwrite: bool = False
    ) -> List[Tool]:
        """Load tools from a versioned YAML or JSON catalog file into this registry.

        Why it exists:
            Lets callers merge multiple tool config files into one registry while
            explicitly choosing whether duplicate names overwrite existing tools.

        What it does:
        1. Parses and validates `path` via `self._parse_tools_file(path)`.
        2. Converts every dict via `Tool.from_dict(item)`.
        3. Registers all tools atomically with `self.register_many(..., overwrite=overwrite)`
           and updates `self.version = version`.
        4. Returns the list of loaded `Tool` objects.

        Args:
            path: Path to a versioned `.yaml`, `.yml`, or `.json` tool catalog.
            overwrite: When `True`, replaces existing tools sharing registered names.

        Returns:
            List of newly loaded `Tool` instances.

        Raises:
            OSError: If reading `path` fails.
            json.JSONDecodeError: If `.json` syntax is invalid.
            ValueError: If file schema/tool validation fails or names collide
                while `overwrite=False`.

        Example:
            ```python
            loaded = registry.load_file("tools.yaml", overwrite=True)
            ```
        """
        version, raw_items = self._parse_tools_file(path)
        loaded_tools = [Tool.from_dict(item) for item in raw_items]
        self.register_many(loaded_tools, overwrite=overwrite)
        self.version = version
        return loaded_tools

    @classmethod
    def from_file(cls, path: Union[str, os.PathLike]) -> ToolRegistry:
        """Create a new `ToolRegistry` directly from a YAML or JSON catalog file.

        Why it exists:
            Provides the standard one-line factory to load a tool catalog from disk.

        What it does:
        1. Creates an empty `ToolRegistry` via `cls()`.
        2. Loads `path` via `registry.load_file(path)` and returns it.

        Note:
            This is a `@classmethod` on `ToolRegistry` (`cls` is passed automatically).

        Args:
            path: Path to a versioned `.yaml`, `.yml`, or `.json` tool catalog.

        Returns:
            Populated `ToolRegistry` instance.

        Raises:
            OSError: If reading `path` fails.
            json.JSONDecodeError: If `.json` syntax is invalid.
            ValueError: If schema validation or duplicate checks fail.

        Example:
            ```python
            registry = ToolRegistry.from_file("tools.yaml")
            ```
        """
        registry = cls()
        registry.load_file(path)
        return registry

    @classmethod
    def from_yaml(cls, raw_yaml: str) -> ToolRegistry:
        """Create a new `ToolRegistry` directly from a YAML string.

        Why it exists:
            Lets callers initialize a `ToolRegistry` cleanly from an inline YAML
            catalog string, list, or single tool definition without needing a file.

        What it does:
        1. Creates an empty `ToolRegistry` via `cls()`.
        2. Calls `registry.register_yaml(raw_yaml)` and returns `registry`.

        Note:
            This is a `@classmethod` on `ToolRegistry` (`cls` is passed automatically).

        Args:
            raw_yaml: YAML string defining a versioned catalog, tool list, or
                single tool mapping.

        Returns:
            Populated `ToolRegistry` instance.

        Raises:
            TypeError: If `raw_yaml` is not a `str`.
            ValueError: If YAML parsing or tool/catalog validation fails.

        Example:
            ```python
            registry = ToolRegistry.from_yaml(yaml_str)
            ```
        """
        registry = cls()
        registry.register_yaml(raw_yaml)
        return registry

    @classmethod
    def from_json(cls, raw_json: str) -> ToolRegistry:
        """Create a new `ToolRegistry` directly from a JSON string.

        Why it exists:
            Lets callers initialize a `ToolRegistry` from a JSON catalog, list,
            or single tool object cleanly alongside `from_yaml()` and `from_file()`.

        What it does:
        1. Creates an empty `ToolRegistry` via `cls()`.
        2. Calls `registry.register_json(raw_json)` and returns `registry`.

        Note:
            This is a `@classmethod` on `ToolRegistry` (`cls` is passed automatically).

        Args:
            raw_json: JSON string defining a versioned catalog, tool list, or
                single tool object.

        Returns:
            Populated `ToolRegistry` instance.

        Raises:
            TypeError: If `raw_json` is not a `str`.
            json.JSONDecodeError: If JSON syntax is invalid.
            ValueError: If schema or tool validation fails.

        Example:
            ```python
            registry = ToolRegistry.from_json('{"version": "1.0", "tools": [...]}')
            ```
        """
        registry = cls()
        registry.register_json(raw_json)
        return registry

    @classmethod
    def from_dicts(
        cls,
        items: Iterable[Mapping[str, Any]],
        *,
        version: str = SCHEMA_VERSION,
    ) -> ToolRegistry:
        """Create a new `ToolRegistry` from a sequence/iterable of tool dictionaries.

        Why it exists:
            Lets code convert in-memory lists of flat tool dicts or OpenAI
            `{"type": "function", "function": {...}}` schema dicts directly into
            a validated `ToolRegistry` for `AgentRuntime`.

        What it does:
        1. Converts each mapping in `items` via `Tool.from_dict(dict(item))`.
        2. Returns `cls(tools=built, version=version)`.

        Note:
            This is a `@classmethod` on `ToolRegistry` (`cls` is passed automatically).

        Args:
            items: Iterable of tool dictionaries or OpenAI schema dictionaries.
            version: Catalog schema version string (defaults to `SCHEMA_VERSION`).

        Returns:
            Populated `ToolRegistry` instance.

        Raises:
            TypeError: If `items` is not iterable or contains non-mapping entries.
            ValueError: If any tool fails validation, names duplicate, or `version`
                is unsupported.

        Example:
            ```python
            registry = ToolRegistry.from_dicts([{"name": "ping", "description": "Check health."}])
            ```
        """
        if isinstance(items, (str, bytes, Mapping)) or not isinstance(items, Iterable):
            raise TypeError(
                f"Expected an iterable of tool mappings, got {type(items).__name__}."
            )
        built: List[Tool] = []
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                raise TypeError(
                    f"Tool entry at index {idx} must be a mapping, got {type(item).__name__}."
                )
            built.append(Tool.from_dict(dict(item)))
        return cls(tools=built, version=version)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize all registered tools into the versioned catalog dictionary.

        Why it exists:
            Produces the canonical `{"version": ..., "tools": [...]}` payload
            that round-trips cleanly through `from_yaml()` and `from_file()`.

        What it does:
        1. Serializes every tool via `tool.to_dict()`.
        2. Returns `{"version": self.version, "tools": [...]}`.

        Returns:
            Versioned catalog dictionary containing serialized tool definitions.
        """
        return {
            "version": self.version,
            "tools": [tool.to_dict() for tool in self._tools.values()],
        }

    def to_json(self, indent: Optional[int] = 2) -> str:
        """Serialize the versioned tool catalog to a JSON string.

        Why it exists:
            Exports all registered tools in readable or compact JSON format.

        What it does:
        1. Encodes `self.to_dict()` via `json.dumps(..., indent=indent)`.

        Args:
            indent: JSON indentation spaces (`2` by default, or `None` for compact).

        Returns:
            JSON string representing the versioned tool catalog.
        """
        return json.dumps(self.to_dict(), indent=indent)

    def to_yaml(self) -> str:
        """Serialize the versioned tool catalog to a YAML string.

        Why it exists:
            Exports all registered tools in clean YAML preserving insertion order
            (`sort_keys=False`).

        What it does:
        1. Encodes `self.to_dict()` via `yaml.safe_dump(..., sort_keys=False)`.

        Returns:
            YAML string representing the versioned tool catalog.
        """
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    def save_file(
        self, path: Union[str, os.PathLike], indent: Optional[int] = 2
    ) -> None:
        """Write all registered tools to a YAML or JSON catalog file.

        Why it exists:
            Persists tool definitions back to disk, choosing JSON or YAML format
            automatically from the filename extension.

        What it does:
        1. Inspects the lowercase file extension of `path`.
        2. Writes `self.to_json(indent=indent)` for `.json` or `self.to_yaml()` for
           `.yaml`/`.yml` in UTF-8 encoding.
        3. Raises `ValueError` for unsupported extensions.

        Args:
            path: Output file path ending in `.json`, `.yaml`, or `.yml`.
            indent: JSON indentation spaces (used only for `.json`).

        Raises:
            ValueError: If `path` extension is not `.json`, `.yaml`, or `.yml`.
            OSError: If writing the file fails.
        """
        file_path = Path(path)
        suffix = file_path.suffix.lower()
        if suffix == ".json":
            file_path.write_text(self.to_json(indent=indent), encoding="utf-8")
        elif suffix in (".yaml", ".yml"):
            file_path.write_text(self.to_yaml(), encoding="utf-8")
        else:
            raise ValueError(
                f"Unsupported file extension '{file_path.suffix}'. Use .json, .yaml, or .yml."
            )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_catalog_payload(
    raw_data: Any,
    *,
    source: str,
    supported_versions: set[str],
) -> Tuple[str, List[Dict[str, Any]]]:
    """Validate a versioned `{"version": ..., "tools": [...]}` catalog mapping.

    Why it exists:
        Keeps schema validation identical whether a tool catalog is loaded from
        an inline YAML string in `register_yaml()` or from a file in `_parse_tools_file()`.

    What it does:
    1. Checks `raw_data` is a `dict`.
    2. Checks `"version"` exists, is a non-empty string, and belongs to `supported_versions`.
    3. Checks `"tools"` exists, is a `list`, and every item is a `dict`.
    4. Returns `(version, items)`.

    Used in:
        `ToolRegistry.register_yaml()` and `ToolRegistry._parse_tools_file()`.

    Args:
        raw_data: Decoded JSON/YAML root object.
        source: Human-readable origin label used in error messages (e.g. filename).
        supported_versions: Set of allowed schema version strings.

    Returns:
        2-tuple `(version, items)` containing the schema version and tool dicts.

    Raises:
        ValueError: If any root, `"version"`, or `"tools"` constraint fails.
    """
    if not isinstance(raw_data, dict):
        raise ValueError(
            f"Expected a top-level mapping with 'version' and 'tools' in {source}, "
            f"got {type(raw_data).__name__}."
        )

    if "version" not in raw_data:
        raise ValueError(f"Missing required 'version' key in {source}.")
    version = raw_data["version"]
    if not isinstance(version, str) or not version.strip():
        raise ValueError(
            f"Expected 'version' to be a non-empty string in {source}, "
            f"got {type(version).__name__}."
        )
    if version not in supported_versions:
        raise ValueError(
            f"Unsupported schema version '{version}' in {source}. "
            f"Supported versions: {sorted(supported_versions)}."
        )

    if "tools" not in raw_data:
        raise ValueError(f"Expected top-level 'tools' key in {source}.")
    items = raw_data["tools"]
    if not isinstance(items, list):
        raise ValueError(
            f"Expected 'tools' to be a list in {source}, got {type(items).__name__}."
        )
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(
                f"Tool entry at index {idx} in {source} must be a mapping/object, "
                f"got {type(item).__name__}."
            )
    return version, items
