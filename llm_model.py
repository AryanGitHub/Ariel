"""
LLM Model Configuration.

This module defines the `LLMModel` class and `SDKType` enum for storing model
specifications including SDK types, environment variable names for credentials,
token limits, and endpoint configuration.

Typical usage:
    model = LLMModel(
        name="gpt-4o",
        sdk_type=SDKType.OPENAI,
        input_token_max_size=128_000,
        output_token_max_size=4_096,
    )
    api_key = model.get_api_key()
    restored = LLMModel.from_dict(model.to_json())
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union

import yaml


class SDKType(str, Enum):
    """Supported SDK client types for LLM providers.

    Why it exists:
        Prevents typo bugs from raw provider strings and gives `LLMClient` and
        `ModelRegistry` a canonical set of supported backends (plus `CUSTOM` for
        any other LiteLLM `<provider>/<model>` string).
    """
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE_GENAI = "google_genai"
    MISTRAL = "mistralai"
    COHERE = "cohere"
    GROQ = "groq"
    OLLAMA = "ollama"
    AZURE_OPENAI = "azure_openai"
    AWS_BEDROCK = "aws_bedrock"
    CUSTOM = "custom"

    @classmethod
    def from_str(cls, value: Union[str, SDKType]) -> SDKType:
        """Convert a string or `SDKType` to an `SDKType` enum member.

        Why it exists:
            YAML/JSON configs and callers frequently pass provider names as
            strings in lowercase or uppercase enum names (e.g. `"OPENAI"` or
            `"google_genai"`) rather than `SDKType` objects.

        What it does:
        1. Returns `value` unchanged if it is already an `SDKType` member.
        2. Strips and lowercases `str(value)`, then matches against every
           member's `.value` or `.name.lower()`.
        3. Raises `ValueError` with guidance on using `sdk_type="custom"` with
           `"<provider>/<model>"` if no member matches.

        Note:
            This is a `@classmethod` on `SDKType` (`cls` is passed automatically).

        Args:
            value: Provider SDK string (value or enum name) or `SDKType` member.

        Returns:
            Matching `SDKType` enum member.

        Raises:
            ValueError: If `value` does not match any supported `SDKType` member.

        Example:
            ```python
            SDKType.from_str("OPENAI")        # -> SDKType.OPENAI
            SDKType.from_str("google_genai")  # -> SDKType.GOOGLE_GENAI
            ```
        """
        if isinstance(value, SDKType):
            return value
        val_str = str(value).strip().lower()
        for member in cls:
            if member.value == val_str or member.name.lower() == val_str:
                return member
        raise ValueError(
            f"Unsupported sdk_type '{value}'. "
            "Include the provider type in 'name' (e.g. '<provider>/<model>') "
            "and set sdk_type to 'custom'."
        )


LLM_MODEL_DEFAULTS: Dict[str, Any] = {
    "sdk_type": SDKType.OPENAI,
    "input_token_max_size": 128_000,
    "output_token_max_size": 4_096,
    "supports_vision": False,
    "supports_streaming": True,
    "supports_function_calling": True,
    "extra_kwargs": {},
}


@dataclass
class LLMModel:
    """Stores key features and metadata for a Large Language Model.

    Why it exists:
        Keeps each model's identity, provider SDK type, env credential lookup
        names, token limits, capability flags, and provider extra kwargs in one
        serializable specification instead of scattering config dicts across callers.

    Attributes:
        name: The model identifier/name (e.g. 'gpt-4o', 'claude-3-5-sonnet-20241022').
        api_key_env_name: Environment variable name holding the API key (defaults to name + "_API_KEY").
        base_url_env_name: Environment variable name holding the custom base URL (defaults to name + "_BASE_URL").
        sdk_type: The SDK type used to communicate with the model (e.g. SDKType.OPENAI).
        input_token_max_size: Maximum context window / input tokens supported.
        output_token_max_size: Maximum generation / output tokens supported.
        default_base_url: Default base URL if environment variable is not set.
        description: Human-readable description of the model.
        supports_vision: Whether the model supports multimodal image input.
        supports_streaming: Whether the model supports streaming responses.
        supports_function_calling: Whether the model supports tool/function calling.
        extra_kwargs: Additional provider-specific settings or parameters.
    """

    name: str
    api_key_env_name: Optional[str] = None
    base_url_env_name: Optional[str] = None
    sdk_type: Union[SDKType, str] = LLM_MODEL_DEFAULTS["sdk_type"]
    input_token_max_size: int = LLM_MODEL_DEFAULTS["input_token_max_size"]
    output_token_max_size: int = LLM_MODEL_DEFAULTS["output_token_max_size"]
    default_base_url: Optional[str] = None
    description: Optional[str] = None
    supports_vision: bool = LLM_MODEL_DEFAULTS["supports_vision"]
    supports_streaming: bool = LLM_MODEL_DEFAULTS["supports_streaming"]
    supports_function_calling: bool = LLM_MODEL_DEFAULTS["supports_function_calling"]
    extra_kwargs: Dict[str, Any] = field(
        default_factory=lambda: dict(LLM_MODEL_DEFAULTS["extra_kwargs"])
    )

    def __post_init__(self) -> None:
        """Normalize types, assign default env names, and validate values after instantiation.

        Why it exists:
            Automatically populates conventional credential env var names when
            omitted, normalizes string `sdk_type` inputs into `SDKType`, and catches
            empty model names or non-positive token limits as soon as the model is created.

        What it does:
        1. Checks `self.name` is a non-empty, non-whitespace string.
        2. Defaults blank/omitted `api_key_env_name` to `f"{self.name}_API_KEY"` and
           blank/omitted `base_url_env_name` to `f"{self.name}_BASE_URL"`.
        3. Converts non-enum `sdk_type` values via `SDKType.from_str()`.
        4. Validates `input_token_max_size > 0` and `output_token_max_size > 0`.

        Raises:
            ValueError: If `name` is empty/whitespace, `sdk_type` is unsupported,
                or either token limit is `<= 0`.
        """
        if not self.name or not self.name.strip():
            raise ValueError("Model name cannot be empty.")

        # Default api_key_env_name to name + "_API_KEY" if not provided
        if not self.api_key_env_name or not self.api_key_env_name.strip():
            self.api_key_env_name = f"{self.name}_API_KEY"

        # Default base_url_env_name to name + "_BASE_URL" if not provided
        if not self.base_url_env_name or not self.base_url_env_name.strip():
            self.base_url_env_name = f"{self.name}_BASE_URL"

        # Normalize sdk_type to SDKType enum
        if not isinstance(self.sdk_type, SDKType):
            self.sdk_type = SDKType.from_str(self.sdk_type)

        # Validate token constraints
        if self.input_token_max_size <= 0:
            raise ValueError(f"input_token_max_size must be positive, got {self.input_token_max_size}")
        if self.output_token_max_size <= 0:
            raise ValueError(f"output_token_max_size must be positive, got {self.output_token_max_size}")

    # Property aliases for flexibility in naming conventions
    @property
    def api_key_env(self) -> str:
        """Alias for `api_key_env_name`.

        Why it exists:
            Lets callers read the API key env var using shorter property naming.

        Returns:
            Configured `api_key_env_name` string.
        """
        return self.api_key_env_name

    @property
    def base_url_env(self) -> str:
        """Alias for `base_url_env_name`.

        Why it exists:
            Lets callers read the base URL env var using shorter property naming.

        Returns:
            Configured `base_url_env_name` string.
        """
        return self.base_url_env_name

    @property
    def max_input_tokens(self) -> int:
        """Alias for `input_token_max_size`.

        Why it exists:
            Provides a shorter property name for the context window token limit.

        Returns:
            Maximum allowed input token count.
        """
        return self.input_token_max_size

    @property
    def max_output_tokens(self) -> int:
        """Alias for `output_token_max_size`.

        Why it exists:
            Provides a shorter property name for the maximum output token limit.

        Returns:
            Maximum generation output token count.
        """
        return self.output_token_max_size

    # Credential and URL resolution helpers
    def get_api_key(self, default: Optional[str] = None, raise_if_missing: bool = False) -> Optional[str]:
        """Fetch the API key from environment variables.

        Why it exists:
            Models like `"gpt-4o"` auto-generate `"gpt-4o_API_KEY"`, whereas shell
            environments usually define uppercase underscore names like
            `"GPT_4O_API_KEY"`. Checking both exact and sanitized env names (and
            ignoring blank values) keeps secret lookup flexible without storing raw
            keys in config files.

        What it does:
        1. Looks up `self.api_key_env_name` via `os.getenv()` if set.
        2. If not found, falls back to the uppercase sanitized env name with `"-"`
           and `"."` replaced by `"_"`.
        3. Returns the stripped non-empty key string if found.
        4. Otherwise raises `EnvironmentError` when `raise_if_missing=True`, or
           returns `default`.

        Args:
            default: Fallback value if environment variable is unset or blank.
            raise_if_missing: If `True`, raises `EnvironmentError` when key is not found.

        Returns:
            The API key string (whitespace stripped), or `None`/`default` if not found.

        Raises:
            EnvironmentError: If `raise_if_missing` is `True` and the env var is not found
                (or only whitespace).

        Example:
            ```python
            key = model.get_api_key(raise_if_missing=True)
            ```
        """
        val = os.getenv(self.api_key_env_name) if self.api_key_env_name else None
        if val is None and self.api_key_env_name:
            # Fallback to uppercase/sanitized env var (e.g. 'gpt-4o_API_KEY' -> 'GPT_4O_API_KEY')
            normalized_env = self.api_key_env_name.upper().replace("-", "_").replace(".", "_")
            if normalized_env != self.api_key_env_name:
                val = os.getenv(normalized_env)

        if val is not None and val.strip():
            return val.strip()
        if raise_if_missing:
            raise EnvironmentError(
                f"Missing API key for model '{self.name}'. "
                f"Please set environment variable '{self.api_key_env_name}'."
            )
        return default

    def get_base_url(self, default: Optional[str] = None) -> Optional[str]:
        """Fetch the base URL from environment or fall back to `default_base_url`.

        Why it exists:
            Lets deployments override a model endpoint via environment variables at
            runtime (supporting exact and sanitized uppercase names) while still
            falling back cleanly to config defaults.

        What it does:
        1. If `self.base_url_env_name` is set, reads it from `os.getenv()`, falling
           back to uppercase with `"-"` and `"."` replaced by `"_"`.
        2. Returns the stripped env value if non-empty.
        3. Otherwise returns `self.default_base_url or default`.

        Args:
            default: Fallback value if neither the env var nor `default_base_url` is set.

        Returns:
            The resolved base URL string, or `None`.

        Example:
            ```python
            url = model.get_base_url(default="http://localhost:11434")
            ```
        """
        if self.base_url_env_name:
            env_val = os.getenv(self.base_url_env_name)
            if env_val is None:
                normalized_env = self.base_url_env_name.upper().replace("-", "_").replace(".", "_")
                if normalized_env != self.base_url_env_name:
                    env_val = os.getenv(normalized_env)
            if env_val is not None and env_val.strip():
                return env_val.strip()
        return self.default_base_url or default

    # Serialization methods
    def to_dict(self) -> Dict[str, Any]:
        """Serialize model features to a dictionary.

        Why it exists:
            Converts the dataclass and `SDKType` enum into plain JSON/YAML-safe
            primitives for saving inside `ModelRegistry` or exporting configs.

        What it does:
        1. Builds and returns a dict with all 12 model attributes, storing
           `sdk_type` via `self.sdk_type.value`.

        Returns:
            Dictionary containing all serialized `LLMModel` configuration fields.

        Example:
            ```python
            data = model.to_dict()
            ```
        """
        return {
            "name": self.name,
            "api_key_env_name": self.api_key_env_name,
            "base_url_env_name": self.base_url_env_name,
            "sdk_type": self.sdk_type.value,
            "input_token_max_size": self.input_token_max_size,
            "output_token_max_size": self.output_token_max_size,
            "default_base_url": self.default_base_url,
            "description": self.description,
            "supports_vision": self.supports_vision,
            "supports_streaming": self.supports_streaming,
            "supports_function_calling": self.supports_function_calling,
            "extra_kwargs": self.extra_kwargs,
        }

    def to_json(self, indent: Optional[int] = None) -> str:
        """Serialize model features to a JSON string.

        Why it exists:
            Exports a standalone model specification as portable JSON for storage
            or debugging.

        What it does:
        1. Calls `self.to_dict()` and encodes it with `json.dumps(..., indent=indent)`.

        Args:
            indent: Optional indentation level for pretty-printed JSON.

        Returns:
            JSON string representation of the model.

        Example:
            ```python
            raw = model.to_json(indent=2)
            ```
        """
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Union[Dict[str, Any], str]) -> LLMModel:
        """Instantiate an `LLMModel` object from a dictionary, JSON string, or YAML string.

        Why it exists:
            Gives callers one flexible loader that handles raw dicts, JSON strings,
            YAML snippets, and shorter field aliases (`api_key_env`, `base_url_env`,
            `max_input_tokens`, `max_output_tokens`) consistently.

        What it does:
        1. If `data` is a string, checks it is non-empty and tries `json.loads()`,
           falling back to `yaml.safe_load()` (re-raising `JSONDecodeError` if the
           string starts with `{` or `[`).
        2. Verifies the input (or parsed payload) is a `dict`.
        3. Copies the dict and maps supported alias keys (`api_key_env`,
           `base_url_env`, `max_input_tokens`, `max_output_tokens`) onto their
           canonical field names when canonical keys are absent.
        4. Constructs and returns `cls(**data_copy)` (running `__post_init__` checks).

        Note:
            This is a `@classmethod` on `LLMModel` (`cls` is passed automatically).

        Args:
            data: Configuration dictionary, JSON object string, or YAML mapping string.

        Returns:
            Validated `LLMModel` instance.

        Raises:
            TypeError: If `data` is not a `dict` or `str`.
            ValueError: If string input is empty, invalid YAML, does not parse to a
                `dict`, or fails `LLMModel` field validation.
            json.JSONDecodeError: If input starts with `{` or `[` and fails both
                JSON and YAML parsing.

        Example:
            ```python
            model = LLMModel.from_dict({"name": "gpt-4o", "max_input_tokens": 128000})
            ```
        """
        if isinstance(data, str):
            stripped = data.strip()
            if not stripped:
                raise ValueError("Input string cannot be empty.")
            try:
                parsed: Any = json.loads(stripped)
            except json.JSONDecodeError as json_err:
                try:
                    parsed = yaml.safe_load(stripped)
                except yaml.YAMLError as yaml_err:
                    if stripped.startswith(("{", "[")):
                        raise json_err
                    raise ValueError(f"Invalid JSON or YAML input: {yaml_err}") from yaml_err
        elif isinstance(data, dict):
            parsed = data
        else:
            raise TypeError(
                f"Expected dict, JSON string, or YAML string, got {type(data).__name__}"
            )

        if not isinstance(parsed, dict):
            raise ValueError(
                f"Expected a JSON/YAML object or dictionary, got {type(parsed).__name__}"
            )

        # Support aliases in dictionary keys if present
        data_copy = dict(parsed)
        if "api_key_env" in data_copy and "api_key_env_name" not in data_copy:
            data_copy["api_key_env_name"] = data_copy.pop("api_key_env")
        if "base_url_env" in data_copy and "base_url_env_name" not in data_copy:
            data_copy["base_url_env_name"] = data_copy.pop("base_url_env")
        if "max_input_tokens" in data_copy and "input_token_max_size" not in data_copy:
            data_copy["input_token_max_size"] = data_copy.pop("max_input_tokens")
        if "max_output_tokens" in data_copy and "output_token_max_size" not in data_copy:
            data_copy["output_token_max_size"] = data_copy.pop("max_output_tokens")

        return cls(**data_copy)

    @classmethod
    def from_json(cls, json_str: str) -> LLMModel:
        """Instantiate an `LLMModel` directly from a JSON string.

        Why it exists:
            Explicit strict-JSON constructor for callers who want strict JSON
            parsing without falling back to YAML.

        What it does:
        1. Parses `json_str` using `json.loads(json_str)`.
        2. Delegates to `cls.from_dict(data)` for alias handling and validation.

        Note:
            This is a `@classmethod` on `LLMModel` (`cls` is passed automatically).

        Args:
            json_str: A valid JSON string representing the model.

        Returns:
            A reconstructed `LLMModel` instance.

        Raises:
            json.JSONDecodeError: If `json_str` is not valid JSON.
            TypeError: If `json_str` is not `str`, `bytes`, or `bytearray`.
            ValueError: If decoded JSON is not an object dict or fails validation.

        Example:
            ```python
            model = LLMModel.from_json('{"name": "gpt-4o"}')
            ```
        """
        data = json.loads(json_str)
        return cls.from_dict(data)
