"""Examples demonstrating different ways to make LLM API calls using `LLMClient` and `run_llm_call`.

Covers:
1. Basic call with an OpenAI `LLMModel` (`prompt` passed per request).
2. Multi-turn calls with `temperature` and `context_memory` (token count auto-checked).
3. Multi-provider calls combining `SDKType` + `name` (Anthropic, Google Gemini, Ollama).
4. Providers outside `SDKType` using `SDKType.CUSTOM` and `<provider>/<model>` in `name`.
5. Loading models from `ModelRegistry` (YAML/JSON config) and running `run_llm_call`.

By default this script prints the resolved request details without spending API credits.
To execute real calls (requires `pip install litellm` and provider API keys):
    RUN_LIVE_LLM_CALLS=1 python examples/example_llm_client.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

# Ensure project root is importable when executed directly: `python examples/example_llm_client.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_client import LLMClient, resolve_litellm_model_name, run_llm_call
from llm_model import LLMModel, SDKType
from message_history import MessageHistory
from model_registry import ModelRegistry


def execute_or_preview(
    label: str,
    client: LLMClient,
    prompt: str,
) -> None:
    """Print resolved LiteLLM parameters, or run live if RUN_LIVE_LLM_CALLS=1."""
    print(f"\n=== {label} ===")
    print(f"Configured model.name   : {client.model.name}")
    print(f"Configured sdk_type     : {client.model.sdk_type.value}")
    print(f"LiteLLM model string    : {resolve_litellm_model_name(client.model)}")
    print(f"API key env var         : {client.model.api_key_env_name}")
    print(f"Base URL                : {client.model.get_base_url()}")
    print(f"Temperature             : {client.temperature}")
    print(f"Prompt                  : {prompt}")
    print(f"Max input tokens        : {client.model.input_token_max_size:,}")
    print(f"Messages sent           : {len(client.context_memory) + 1}")

    if os.getenv("RUN_LIVE_LLM_CALLS") == "1":
        # `run_llm_call` calculates token count automatically, checks it is
        # < `model.input_token_max_size`, and calls `litellm.completion(...)`.
        try:
            response = run_llm_call(client, prompt=prompt)
            print("Response:", response.choices[0].message.content)
        except Exception as err:
            print(f"Call skipped/failed: {err}")
    else:
        print("(Preview mode — set RUN_LIVE_LLM_CALLS=1 to execute live API call)")


def main() -> None:
    # -------------------------------------------------------------------------
    # Way 1: Basic reusable client with per-request prompt
    # -------------------------------------------------------------------------
    # `LLMClient` stores reusable client state (`model`, optional `temperature`,
    # and `context_memory`). `prompt` is passed per request to `run_llm_call(...)`,
    # and token size is calculated automatically inside `run_llm_call`.
    openai_model = LLMModel(
        name="gpt-4o",
        api_key_env_name="OPENAI_API_KEY",
        sdk_type=SDKType.OPENAI,
    )
    basic_client = LLMClient(model=openai_model)
    execute_or_preview(
        "1. Basic Call (Prompt Passed Per Request)",
        basic_client,
        prompt="Explain Python dataclasses in two sentences.",
    )

    # -------------------------------------------------------------------------
    # Way 2: Reusing one client across requests with temperature & context_memory
    # -------------------------------------------------------------------------
    # `context_memory` uses `MessageHistory` to manage prior turns in validated OpenAI format.
    # `run_llm_call` calculates the total token size automatically and ensures it stays
    # strictly smaller than `model.input_token_max_size`.
    tutor_history = MessageHistory("You are a concise Python tutor.")
    tutor_history.add_user("What is a dataclass?")
    tutor_history.add_assistant(
        content="A decorator that auto-generates __init__ and __repr__."
    )

    chat_client = LLMClient(
        model=openai_model,
        temperature=0.3,
        context_memory=tutor_history,
    )
    execute_or_preview(
        "2a. Follow-up Request with Context Memory",
        chat_client,
        prompt="Now give me a short code example of it.",
    )
    # Same client reused with a new prompt for the next request:
    execute_or_preview(
        "2b. Reusing Same Client for Another Prompt",
        chat_client,
        prompt="How do I make fields immutable?",
    )

    # -------------------------------------------------------------------------
    # Way 3: Different providers using `SDKType` (auto-prefixed for LiteLLM)
    # -------------------------------------------------------------------------
    # `resolve_litellm_model_name` combines `sdk_type` + `name` automatically:
    # - SDKType.ANTHROPIC    -> "anthropic/<name>"
    # - SDKType.GOOGLE_GENAI -> "gemini/<name>"
    # - SDKType.OLLAMA       -> "ollama/<name>" (also forwards `default_base_url` as `api_base`)
    anthropic_model = LLMModel(
        name="claude-3-5-sonnet-20241022",
        api_key_env_name="ANTHROPIC_API_KEY",
        sdk_type=SDKType.ANTHROPIC,
        input_token_max_size=200_000,
        output_token_max_size=8_192,
    )
    execute_or_preview(
        "3a. Anthropic via SDKType.ANTHROPIC",
        LLMClient(model=anthropic_model, temperature=0.5),
        prompt="Hello Claude!",
    )

    gemini_model = LLMModel(
        name="gemini-2.5-pro",
        api_key_env_name="GEMINI_API_KEY",
        sdk_type=SDKType.GOOGLE_GENAI,
        input_token_max_size=1_000_000,
    )
    execute_or_preview(
        "3b. Google Gemini via SDKType.GOOGLE_GENAI",
        LLMClient(model=gemini_model),
        prompt="Hello Gemini!",
    )

    local_ollama_model = LLMModel(
        name="llama3.2",
        sdk_type=SDKType.OLLAMA,
        default_base_url="http://localhost:11434",
        extra_kwargs={"top_p": 0.9},  # Forwarded directly to `litellm.completion`
    )
    execute_or_preview(
        "3c. Local Ollama via SDKType.OLLAMA",
        LLMClient(model=local_ollama_model),
        prompt="Summarize SOLID principles.",
    )

    # -------------------------------------------------------------------------
    # Way 4: Providers outside `SDKType` using `SDKType.CUSTOM`
    # -------------------------------------------------------------------------
    # If a provider is supported by LiteLLM (e.g. DeepSeek, OpenRouter, Together AI)
    # but is not listed in `SDKType`, set `sdk_type=SDKType.CUSTOM` and include
    # LiteLLM's `<provider>/<model>` prefix directly in `name`.
    # Note: Passing an unknown string like `sdk_type="deepseek"` raises ValueError.
    deepseek_model = LLMModel(
        name="deepseek/deepseek-chat",
        api_key_env_name="DEEPSEEK_API_KEY",
        sdk_type=SDKType.CUSTOM,
    )
    execute_or_preview(
        "4. Custom / Other LiteLLM Provider (SDKType.CUSTOM)",
        LLMClient(model=deepseek_model),
        prompt="Write a binary search in Python.",
    )

    # -------------------------------------------------------------------------
    # Way 5: Loading models from a YAML file via `ModelRegistry`
    # -------------------------------------------------------------------------
    # Keep models in a versioned YAML/JSON config file, load them with
    # `ModelRegistry.from_file(...)`, wrap the selected `LLMModel` in `LLMClient`,
    # and call `run_llm_call`.
    yaml_config = """
version: "1.0"
models:
  - name: claude-3-5-sonnet-20241022
    api_key_env_name: ANTHROPIC_API_KEY
    sdk_type: anthropic
    input_token_max_size: 200000
    output_token_max_size: 8192
  - name: deepseek/deepseek-chat
    api_key_env_name: DEEPSEEK_API_KEY
    sdk_type: custom
"""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "models.yaml"
        config_path.write_text(yaml_config, encoding="utf-8")
        registry = ModelRegistry.from_file(config_path)

    selected_model = registry["claude-3-5-sonnet-20241022"]
    execute_or_preview(
        "5. Selecting Model from ModelRegistry (YAML File)",
        LLMClient(model=selected_model),
        prompt="List 3 Python testing best practices.",
    )


if __name__ == "__main__":
    main()
