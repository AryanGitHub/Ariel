"""
Model Registry for managing collections of `LLMModel` configurations.

Provides the `ModelRegistry` class to load, store, query, filter, modify,
and export lists of `LLMModel` instances from YAML and JSON files.

Typical usage:
    registry = ModelRegistry.from_file("models.yaml")
    vision_models = registry.filter(supports_vision=True, min_input_tokens=100_000)
    chosen = registry["claude-3-5-sonnet-20241022"]
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple, Union

import yaml

from llm_model import LLMModel, SDKType


class ModelRegistry:
    """Manages a collection of `LLMModel` instances loaded from YAML/JSON or code.

    Why it exists:
        Centralizes registered `LLMModel` configs keyed by model name so applications
        can load/save versioned model catalogs from disk, prevent accidental
        name collisions, and filter models dynamically by SDK or capabilities.

    Attributes:
        SCHEMA_VERSION: Default schema version (`"1.0"`) used for exported catalogs.
        SUPPORTED_SCHEMA_VERSIONS: Set of accepted catalog schema versions (`{"1.0"}`).
        version: Active schema version string tracked for this registry instance.
    """

    SCHEMA_VERSION = "1.0"
    SUPPORTED_SCHEMA_VERSIONS = {"1.0"}

    def __init__(
        self,
        models: Optional[Iterable[LLMModel]] = None,
        version: str = SCHEMA_VERSION,
    ) -> None:
        """Initialize the registry with an optional iterable of `LLMModel` instances.

        Why it exists:
            Sets up an empty name-keyed registry, verifies schema `version` is
            supported, and optionally bulk-loads starting `LLMModel` entries.

        What it does:
        1. Validates `version` is a string in `self.SUPPORTED_SCHEMA_VERSIONS`.
        2. Initializes `self._models` as an empty dictionary keyed by `model.name`.
        3. If `models` is provided, registers them via `self.add_many(models)`.

        Args:
            models: Optional iterable of `LLMModel` instances to register initially.
            version: Catalog schema version string (defaults to `SCHEMA_VERSION`).

        Raises:
            ValueError: If `version` is not supported or `models` contains duplicate names.
            TypeError: If any item in `models` is not an `LLMModel`.

        Example:
            ```python
            registry = ModelRegistry([LLMModel(name="gpt-4o")])
            ```
        """
        if not isinstance(version, str) or version not in self.SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported schema version {version!r}. "
                f"Supported versions: {sorted(self.SUPPORTED_SCHEMA_VERSIONS)}."
            )
        self.version: str = version
        self._models: Dict[str, LLMModel] = {}
        if models is not None:
            self.add_many(models)

    def __len__(self) -> int:
        """Return the number of registered models (invoked by `len(registry)`).

        Returns:
            Count of models stored in the registry.

        Example:
            ```python
            len(registry)  # -> 2
            ```
        """
        return len(self._models)

    def __iter__(self) -> Iterator[LLMModel]:
        """Iterate over registered `LLMModel` instances in insertion order.

        Returns:
            Iterator yielding each stored `LLMModel`.

        Example:
            ```python
            for model in registry:
                print(model.name)
            ```
        """
        return iter(self._models.values())

    def __contains__(self, item: object) -> bool:
        """Check whether a model name or equal `LLMModel` exists in the registry.

        Why it exists:
            Supports convenient `in` checks using either `"gpt-4o" in registry` or
            `model_obj in registry`.

        What it does:
        1. If `item` is a `str`, checks whether that model name exists as a key.
        2. If `item` is an `LLMModel`, checks that `item.name` is registered and
           the stored object equals `item`.
        3. Returns `False` for all other types.

        Args:
            item: Model name string or `LLMModel` instance to look up.

        Returns:
            `True` if found (and equal, for an `LLMModel` instance); `False` otherwise.

        Example:
            ```python
            "gpt-4o" in registry  # -> True
            ```
        """
        if isinstance(item, str):
            return item in self._models
        if isinstance(item, LLMModel):
            return item.name in self._models and self._models[item.name] == item
        return False

    def __getitem__(self, name: str) -> LLMModel:
        """Look up a registered `LLMModel` by exact `name` (`registry[name]`).

        Args:
            name: Registered model name key.

        Returns:
            Matching `LLMModel` instance.

        Raises:
            KeyError: If `name` is not registered.

        Example:
            ```python
            model = registry["gpt-4o"]
            ```
        """
        return self._models[name]

    def __repr__(self) -> str:
        """Return a concise developer representation listing registered model names.

        Returns:
            String representation like `ModelRegistry(models=['gpt-4o'])`.
        """
        return f"ModelRegistry(models={list(self._models.keys())!r})"

    # Collection management methods
    def add(self, model: LLMModel, overwrite: bool = False) -> None:
        """Add an `LLMModel` to the registry.

        Why it exists:
            Registers validated models by `model.name` while guarding against
            accidental silent replacement unless `overwrite=True` is requested.

        What it does:
        1. Verifies `model` is an `LLMModel` instance (`TypeError` otherwise).
        2. Checks `model.name in self._models` and raises `ValueError` unless
           `overwrite` is truthy.
        3. Stores `self._models[model.name] = model`.

        Args:
            model: `LLMModel` instance to register.
            overwrite: When `True`, replaces an existing entry with the same name.

        Raises:
            TypeError: If `model` is not an `LLMModel` instance.
            ValueError: If a model with the same name already exists and `overwrite` is `False`.

        Example:
            ```python
            registry.add(LLMModel(name="gpt-4o"), overwrite=True)
            ```
        """
        if not isinstance(model, LLMModel):
            raise TypeError(f"Expected LLMModel instance, got {type(model).__name__}")
        if model.name in self._models and not overwrite:
            raise ValueError(f"Model '{model.name}' already exists in the registry.")
        self._models[model.name] = model

    def add_many(self, models: Iterable[LLMModel], overwrite: bool = False) -> None:
        """Add multiple `LLMModel` instances to the registry.

        Why it exists:
            Convenience helper for bulk-inserting models from memory or a loaded
            file using shared `overwrite` behavior.

        What it does:
        1. Iterates over `models` and inserts each entry via `self.add(model, overwrite=overwrite)`.

        Args:
            models: Iterable of `LLMModel` instances to register.
            overwrite: Passed through to `add()` for each model.

        Raises:
            TypeError: If any item is not an `LLMModel`.
            ValueError: If a duplicate name is encountered with `overwrite=False`.

        Example:
            ```python
            registry.add_many([model_a, model_b], overwrite=True)
            ```
        """
        for model in models:
            self.add(model, overwrite=overwrite)

    def get(self, name: str, default: Optional[LLMModel] = None) -> Optional[LLMModel]:
        """Return the model with the given name, or `default` if not found.

        Why it exists:
            Safe optional lookup that avoids `KeyError` when checking whether a
            model is configured.

        What it does:
        1. Looks up `name` in `self._models` and returns it or `default`.

        Args:
            name: Model name to look up.
            default: Fallback value returned if `name` is not registered.

        Returns:
            Registered `LLMModel` if present, otherwise `default`.

        Example:
            ```python
            model = registry.get("gpt-4o")
            ```
        """
        return self._models.get(name, default)

    def remove(self, name: str) -> LLMModel:
        """Remove and return the model with the given name.

        Why it exists:
            Lets callers drop retired or unwanted model configs by name while
            failing clearly if the name does not exist.

        What it does:
        1. Verifies `name` exists in `self._models` (`KeyError` otherwise).
        2. Removes and returns `self._models.pop(name)`.

        Args:
            name: Name of the registered model to remove.

        Returns:
            The removed `LLMModel` instance.

        Raises:
            KeyError: If no model with `name` exists in the registry.

        Example:
            ```python
            removed = registry.remove("gpt-4o")
            ```
        """
        if name not in self._models:
            raise KeyError(f"Model '{name}' not found in the registry.")
        return self._models.pop(name)

    def clear(self) -> None:
        """Remove all models from the registry.

        What it does:
        1. Clears `self._models` in place while keeping `self.version`.

        Example:
            ```python
            registry.clear()
            ```
        """
        self._models.clear()

    def list_models(self) -> List[LLMModel]:
        """Return a list of all registered `LLMModel` instances.

        Why it exists:
            Gives callers a standalone list copy without exposing internal dict storage.

        What it does:
        1. Copies `self._models.values()` into a new `list`.

        Returns:
            List of registered `LLMModel` instances in insertion order.

        Example:
            ```python
            models = registry.list_models()
            ```
        """
        return list(self._models.values())

    def names(self) -> List[str]:
        """Return a list of all registered model names.

        Why it exists:
            Lets callers inspect available model IDs quickly without pulling full configs.

        What it does:
        1. Copies `self._models.keys()` into a new `list`.

        Returns:
            List of registered model name strings in insertion order.

        Example:
            ```python
            available = registry.names()
            ```
        """
        return list(self._models.keys())

    # Querying and filtering
    def filter(
        self,
        *,
        sdk_type: Optional[Union[SDKType, str]] = None,
        supports_vision: Optional[bool] = None,
        supports_streaming: Optional[bool] = None,
        supports_function_calling: Optional[bool] = None,
        min_input_tokens: Optional[int] = None,
        min_output_tokens: Optional[int] = None,
    ) -> List[LLMModel]:
        """Return models matching all specified criteria.

        Why it exists:
            Lets code select models dynamically by capabilities or minimum context/
            output budgets (e.g. vision + function calling) instead of hardcoding names.

        What it does:
        1. If `sdk_type` is given, converts it via `SDKType.from_str()`.
        2. Scans `self._models.values()`, skipping any model that fails any non-`None`
           SDK, boolean capability flag, or minimum token constraint.
        3. Returns matching `LLMModel` instances as a list.

        Args:
            sdk_type: Required provider `SDKType` (or string name).
            supports_vision: Required multimodal vision capability flag.
            supports_streaming: Required streaming capability flag.
            supports_function_calling: Required tool/function calling capability flag.
            min_input_tokens: Minimum `input_token_max_size` required (inclusive).
            min_output_tokens: Minimum `output_token_max_size` required (inclusive).

        Returns:
            List of registered `LLMModel` instances satisfying every given filter.

        Raises:
            ValueError: If `sdk_type` is provided and is not a valid `SDKType`.

        Example:
            ```python
            vision_models = registry.filter(supports_vision=True, min_input_tokens=100_000)
            ```
        """
        target_sdk = SDKType.from_str(sdk_type) if sdk_type is not None else None
        results: List[LLMModel] = []
        for model in self._models.values():
            if target_sdk is not None and model.sdk_type != target_sdk:
                continue
            if supports_vision is not None and model.supports_vision != supports_vision:
                continue
            if supports_streaming is not None and model.supports_streaming != supports_streaming:
                continue
            if (
                supports_function_calling is not None
                and model.supports_function_calling != supports_function_calling
            ):
                continue
            if min_input_tokens is not None and model.input_token_max_size < min_input_tokens:
                continue
            if min_output_tokens is not None and model.output_token_max_size < min_output_tokens:
                continue
            results.append(model)
        return results

    def find_by_sdk(self, sdk_type: Union[SDKType, str]) -> List[LLMModel]:
        """Return all models configured for the given `SDKType`.

        Why it exists:
            Shortcut for the common lookup of listing every registered model
            belonging to one provider SDK.

        What it does:
        1. Delegates directly to `self.filter(sdk_type=sdk_type)`.

        Args:
            sdk_type: Target `SDKType` enum member or provider string name.

        Returns:
            List of matching `LLMModel` instances.

        Raises:
            ValueError: If `sdk_type` is not a valid `SDKType`.

        Example:
            ```python
            anthropic_models = registry.find_by_sdk(SDKType.ANTHROPIC)
            ```
        """
        return self.filter(sdk_type=sdk_type)

    # File I/O and serialization
    @classmethod
    def _parse_models_file(
        cls, path: Union[str, os.PathLike]
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Read and parse a versioned YAML or JSON file into `(version, model dicts)`.

        Why it exists:
            Keeps file I/O, JSON/YAML format detection, and strict top-level schema
            checks (`"version"` + `"models"` list of objects) isolated from `load_file()`,
            so malformed files fail before instantiating or mutating registry entries.

        What it does:
        1. Reads `path` as UTF-8 text and rejects empty/whitespace-only files.
        2. Parses content via `json.loads()` for `.json`, `yaml.safe_load()` for
           `.yaml`/`.yml`, or JSON-with-YAML-fallback for other extensions.
        3. Validates that the parsed payload is a `dict` containing a supported
           string `"version"` (`SUPPORTED_SCHEMA_VERSIONS`) and a `"models"` list
           where every entry is a `dict`.
        4. Returns `(version, items)`.

        Used in:
            `ModelRegistry.load_file()` — parses and validates config files before
            converting each item with `LLMModel.from_dict()`.

        Note:
            This is a `@classmethod` on `ModelRegistry` (`cls` is passed automatically).

        Args:
            path: Filesystem path to a `.json`, `.yaml`, or `.yml` catalog file.

        Returns:
            2-tuple `(version, items)` where `items` is the list of raw model dicts.

        Raises:
            OSError: If `path` cannot be opened or read.
            json.JSONDecodeError: If a `.json` file has invalid JSON syntax.
            ValueError: If the file is empty, invalid YAML, missing `"version"` /
                `"models"`, uses an unsupported schema version, or contains
                non-object entries.

        Example:
            ```python
            version, items = ModelRegistry._parse_models_file("models.yaml")
            ```
        """
        file_path = Path(path)
        content = file_path.read_text(encoding="utf-8")
        if not content.strip():
            raise ValueError(f"Model configuration file '{file_path}' is empty.")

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

        if not isinstance(raw_data, dict):
            raise ValueError(
                f"Expected a top-level mapping with 'version' and 'models' in '{file_path}', "
                f"got {type(raw_data).__name__}."
            )

        if "version" not in raw_data:
            raise ValueError(f"Missing required 'version' key in '{file_path}'.")
        version = raw_data["version"]
        if not isinstance(version, str) or not version.strip():
            raise ValueError(
                f"Expected 'version' to be a non-empty string in '{file_path}', "
                f"got {type(version).__name__}."
            )
        if version not in cls.SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported schema version '{version}' in '{file_path}'. "
                f"Supported versions: {sorted(cls.SUPPORTED_SCHEMA_VERSIONS)}."
            )

        if "models" not in raw_data:
            raise ValueError(
                f"Expected top-level 'models' key in '{file_path}'."
            )
        items = raw_data["models"]

        if not isinstance(items, list):
            raise ValueError(
                f"Expected 'models' to be a list in '{file_path}', got {type(items).__name__}."
            )
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(
                    f"Model entry at index {idx} in '{file_path}' must be a mapping/object, "
                    f"got {type(item).__name__}."
                )
        return version, items

    def load_file(
        self, path: Union[str, os.PathLike], overwrite: bool = False
    ) -> List[LLMModel]:
        """Load models from a YAML or JSON file into this registry.

        Why it exists:
            Lets an existing `ModelRegistry` merge entries from multiple config
            files while explicitly controlling whether duplicate model names overwrite.

        What it does:
        1. Calls `self._parse_models_file(path)` to read `(version, raw_items)`.
        2. Converts each dict via `LLMModel.from_dict(item)`.
        3. Registers all loaded models with `self.add_many(..., overwrite=overwrite)`
           and updates `self.version = version`.
        4. Returns the list of newly loaded `LLMModel` objects.

        Args:
            path: Path to a versioned YAML or JSON model configuration file.
            overwrite: When `True`, existing models with matching names are replaced.

        Returns:
            List of `LLMModel` instances parsed from the file.

        Raises:
            OSError: If reading `path` fails.
            json.JSONDecodeError: If `.json` parsing fails.
            ValueError: If file schema or any `LLMModel` validation fails, or a
                duplicate model name collides while `overwrite=False`.

        Example:
            ```python
            loaded = registry.load_file("extra_models.yaml", overwrite=True)
            ```
        """
        version, raw_items = self._parse_models_file(path)
        loaded_models = [LLMModel.from_dict(item) for item in raw_items]
        self.add_many(loaded_models, overwrite=overwrite)
        self.version = version
        return loaded_models

    @classmethod
    def from_file(cls, path: Union[str, os.PathLike]) -> ModelRegistry:
        """Create a new `ModelRegistry` from a YAML or JSON file.

        Why it exists:
            Provides the standard one-line constructor for loading a complete
            `ModelRegistry` directly from a config file.

        What it does:
        1. Creates an empty `ModelRegistry` instance via `cls()`.
        2. Populates it from `path` via `registry.load_file(path)` and returns it.

        Note:
            This is a `@classmethod` on `ModelRegistry` (`cls` is passed automatically).

        Args:
            path: Path to a versioned YAML or JSON catalog file.

        Returns:
            New `ModelRegistry` populated with models from `path`.

        Raises:
            OSError: If reading `path` fails.
            json.JSONDecodeError: If `.json` parsing fails.
            ValueError: If schema validation, model validation, or uniqueness checks fail.

        Example:
            ```python
            registry = ModelRegistry.from_file("models.yaml")
            ```
        """
        registry = cls()
        registry.load_file(path)
        return registry

    def to_dict(self) -> Dict[str, Any]:
        """Serialize all registered models to a dictionary with `'version'` and `'models'`.

        Why it exists:
            Produces the canonical versioned catalog structure (`{"version": ..., "models": [...]}`)
            that matches `models_yaml_schema.md` and round-trips through `from_file()`.

        What it does:
        1. Serializes every model via `model.to_dict()`.
        2. Returns `{"version": self.version, "models": [...]}`.

        Returns:
            Versioned dictionary containing all registered model dicts.

        Example:
            ```python
            payload = registry.to_dict()
            ```
        """
        return {
            "version": self.version,
            "models": [model.to_dict() for model in self._models.values()],
        }

    def to_json(self, indent: Optional[int] = 2) -> str:
        """Serialize all registered models to a JSON string.

        Why it exists:
            Formats the versioned registry catalog as JSON for saving or HTTP export.

        What it does:
        1. Encodes `self.to_dict()` via `json.dumps(..., indent=indent)`.

        Args:
            indent: Indentation spaces for pretty-printed JSON (`2` by default, or
                `None` for compact JSON).

        Returns:
            JSON string representing the full versioned registry.

        Example:
            ```python
            raw_json = registry.to_json(indent=2)
            ```
        """
        return json.dumps(self.to_dict(), indent=indent)

    def to_yaml(self) -> str:
        """Serialize all registered models to a YAML string.

        Why it exists:
            Formats the versioned registry catalog as clean, human-editable YAML
            preserving key order (`sort_keys=False`).

        What it does:
        1. Encodes `self.to_dict()` via `yaml.safe_dump(..., sort_keys=False)`.

        Returns:
            YAML string representing the full versioned registry.

        Example:
            ```python
            raw_yaml = registry.to_yaml()
            ```
        """
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    def save_file(
        self, path: Union[str, os.PathLike], indent: Optional[int] = 2
    ) -> None:
        """Write all registered models to a YAML or JSON file.

        Why it exists:
            Saves the in-memory catalog back to disk while automatically picking
            JSON or YAML formatting from the target filename extension.

        What it does:
        1. Inspects the lowercase file suffix of `path`.
        2. Writes `self.to_json(indent=indent)` for `.json`, or `self.to_yaml()` for
           `.yaml`/`.yml`, using UTF-8 encoding.
        3. Raises `ValueError` for any other extension.

        Args:
            path: Output file path ending in `.json`, `.yaml`, or `.yml`.
            indent: JSON indentation spaces (used only when writing `.json`).

        Raises:
            ValueError: If `path` does not end in `.json`, `.yaml`, or `.yml`.
            OSError: If writing the file fails.

        Example:
            ```python
            registry.save_file("models.yaml")
            ```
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
