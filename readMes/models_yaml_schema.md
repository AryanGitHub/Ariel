# YAML Schema for `ModelRegistry` & `LLMModel`

This document defines the YAML (and JSON) file schema for configuring `LLMModel` entries compatible with [`LLMModel.from_dict`](../llm_model.py) and [`ModelRegistry`](../model_registry.py).

---

## 1. Schema Definition

A models configuration YAML file must start with a top-level mapping containing a string `version` and a `models` list (sequence) of model objects. Bare top-level lists are rejected.

### JSON Schema (applicable to YAML)

```yaml
$schema: "https://json-schema.org/draft/2020-12/schema"
title: LLMModelListConfig
type: object
required:
  - version
  - models
additionalProperties: false
properties:
  version:
    type: string
    enum:
      - "1.0"
    description: Schema version string (must be quoted in YAML, e.g. "1.0").
  models:
    type: array
    minItems: 1
    items:
      $ref: "#/$defs/LLMModel"

$defs:
  LLMModel:
    type: object
    required:
      - name
    additionalProperties: false
    properties:
      name:
        type: string
        minLength: 1
        description: Model identifier (cannot be empty or whitespace-only).
      api_key_env_name:
        type: ["string", "null"]
        description: Env var holding the API key. Defaults to "<name>_API_KEY".
      api_key_env:
        type: ["string", "null"]
        description: Alias for api_key_env_name.
      base_url_env_name:
        type: ["string", "null"]
        description: Env var holding a custom base URL. Defaults to "<name>_BASE_URL".
      base_url_env:
        type: ["string", "null"]
        description: Alias for base_url_env_name.
      sdk_type:
        type: string
        default: "openai"
        enum:
          - openai
          - anthropic
          - google_genai
          - mistralai
          - cohere
          - groq
          - ollama
          - azure_openai
          - aws_bedrock
          - custom
        description: Provider SDK type (unrecognized strings fall back to "custom").
      input_token_max_size:
        type: integer
        minimum: 1
        default: 128000
        description: Maximum context window / input tokens (> 0).
      max_input_tokens:
        type: integer
        minimum: 1
        description: Alias for input_token_max_size.
      output_token_max_size:
        type: integer
        minimum: 1
        default: 4096
        description: Maximum output / generation tokens (> 0).
      max_output_tokens:
        type: integer
        minimum: 1
        description: Alias for output_token_max_size.
      default_base_url:
        type: ["string", "null"]
        default: null
        description: Fallback base URL when base_url_env_name env var is unset.
      description:
        type: ["string", "null"]
        default: null
        description: Human-readable description of the model.
      supports_vision:
        type: boolean
        default: false
        description: Whether the model supports image/multimodal input.
      supports_streaming:
        type: boolean
        default: true
        description: Whether the model supports streaming responses.
      supports_function_calling:
        type: boolean
        default: true
        description: Whether the model supports tool/function calling.
      extra_kwargs:
        type: object
        default: {}
        description: Additional provider-specific key/value settings.
```

---

## 2. Field Reference

### Top-Level Keys

| Field | Type | Required | Constraints / Notes |
| --- | --- | --- | --- |
| `version` | `string` | Yes | Must be a quoted string (currently `"1.0"`) |
| `models` | `list[object]` | Yes | List of `LLMModel` entries |

### Model Item Keys

| Field | Alias | Type | Required | Default | Constraints / Notes |
| --- | --- | --- | --- | --- | --- |
| `name` | — | `string` | Yes | — | Must be non-empty / non-whitespace |
| `api_key_env_name` | `api_key_env` | `string \| null` | No | `"<name>_API_KEY"` | Env var name for API key |
| `base_url_env_name` | `base_url_env` | `string \| null` | No | `"<name>_BASE_URL"` | Env var name for custom endpoint |
| `sdk_type` | — | `string` | No | `"openai"` | One of `SDKType` values (falls back to `"custom"`) |
| `input_token_max_size` | `max_input_tokens` | `integer` | No | `128000` | Must be `> 0` |
| `output_token_max_size` | `max_output_tokens` | `integer` | No | `4096` | Must be `> 0` |
| `default_base_url` | — | `string \| null` | No | `null` | Used if env var is unset |
| `description` | — | `string \| null` | No | `null` | Free-form text |
| `supports_vision` | — | `boolean` | No | `false` | Multimodal image support |
| `supports_streaming` | — | `boolean` | No | `true` | Streaming response support |
| `supports_function_calling` | — | `boolean` | No | `true` | Tool/function calling support |
| `extra_kwargs` | — | `object` | No | `{}` | Arbitrary provider options |

---

## 3. Example YAML File (`models.yaml`)

```yaml
# Example configuration defining a list of LLM models
version: "1.0"
models:
  - name: gpt-4o
    api_key_env_name: OPENAI_API_KEY
    base_url_env_name: OPENAI_BASE_URL
    sdk_type: openai
    input_token_max_size: 128000
    output_token_max_size: 16384
    description: "OpenAI GPT-4 Omni"
    supports_vision: true
    supports_streaming: true
    supports_function_calling: true
    extra_kwargs:
      temperature: 0.2

  - name: claude-3-5-sonnet-20241022
    api_key_env: ANTHROPIC_API_KEY
    sdk_type: anthropic
    max_input_tokens: 200000
    max_output_tokens: 8192
    description: "Anthropic Claude 3.5 Sonnet"
    supports_vision: true

  - name: gemini-2.5-pro
    api_key_env_name: GEMINI_API_KEY
    sdk_type: google_genai
    input_token_max_size: 1000000
    output_token_max_size: 8192
    supports_vision: true

  - name: llama3.2
    sdk_type: ollama
    default_base_url: http://localhost:11434/v1
    input_token_max_size: 128000
    output_token_max_size: 4096
    supports_vision: false
    extra_kwargs:
      keep_alive: "5m"

  # Minimal entry relying on defaults
  - name: deepseek-chat
```

---

## 4. Loading Models from the YAML File in Python

```python
from model_registry import ModelRegistry

registry = ModelRegistry.from_file("models.yaml")
print(f"Loaded schema version: {registry.version}")

for model in registry:
    print(f"{model.name} ({model.sdk_type.value}) -> key env: {model.api_key_env_name}")
```
