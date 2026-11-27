"""Unit tests for the LLMModel class."""

import json
import os
import unittest
from llm_model import LLM_MODEL_DEFAULTS, LLMModel, SDKType


class TestLLMModel(unittest.TestCase):

    def test_default_env_names_when_omitted(self):
        # When api_key_env_name and base_url_env_name are not given
        model = LLMModel(name="my-model")

        self.assertEqual(model.name, "my-model")
        self.assertEqual(model.api_key_env_name, "my-model_API_KEY")
        self.assertEqual(model.base_url_env_name, "my-model_BASE_URL")
        self.assertEqual(model.api_key_env, "my-model_API_KEY")
        self.assertEqual(model.base_url_env, "my-model_BASE_URL")

    def test_defaults_dict_fallback(self):
        model_a = LLMModel(name="model-a")
        model_b = LLMModel(name="model-b")

        self.assertEqual(model_a.sdk_type, LLM_MODEL_DEFAULTS["sdk_type"])
        self.assertEqual(
            model_a.input_token_max_size, LLM_MODEL_DEFAULTS["input_token_max_size"]
        )
        self.assertEqual(
            model_a.output_token_max_size, LLM_MODEL_DEFAULTS["output_token_max_size"]
        )
        self.assertIsNone(model_a.default_base_url)
        self.assertIsNone(model_a.description)
        self.assertEqual(model_a.supports_vision, LLM_MODEL_DEFAULTS["supports_vision"])
        self.assertEqual(
            model_a.supports_streaming, LLM_MODEL_DEFAULTS["supports_streaming"]
        )
        self.assertEqual(
            model_a.supports_function_calling,
            LLM_MODEL_DEFAULTS["supports_function_calling"],
        )

        # extra_kwargs copy is isolated per instance
        model_a.extra_kwargs["temperature"] = 0.5
        self.assertEqual(model_b.extra_kwargs, {})

    def test_custom_env_names(self):
        # When explicitly provided
        model = LLMModel(
            name="custom-model",
            api_key_env_name="CUSTOM_API_KEY",
            base_url_env_name="CUSTOM_BASE_URL",
            sdk_type=SDKType.OPENAI,
            input_token_max_size=32000,
            output_token_max_size=4096,
        )

        self.assertEqual(model.name, "custom-model")
        self.assertEqual(model.api_key_env_name, "CUSTOM_API_KEY")
        self.assertEqual(model.base_url_env_name, "CUSTOM_BASE_URL")
        self.assertEqual(model.sdk_type, SDKType.OPENAI)
        self.assertEqual(model.input_token_max_size, 32000)
        self.assertEqual(model.output_token_max_size, 4096)

    def test_sdk_type_string_normalization(self):
        model = LLMModel(
            name="anthropic-model",
            sdk_type="anthropic",
            input_token_max_size=10000,
            output_token_max_size=1000,
        )
        self.assertEqual(model.sdk_type, SDKType.ANTHROPIC)
        self.assertEqual(model.api_key_env_name, "anthropic-model_API_KEY")
        self.assertEqual(model.base_url_env_name, "anthropic-model_BASE_URL")

    def test_validation_errors(self):
        # Empty name should raise ValueError
        with self.assertRaises(ValueError):
            LLMModel(name="")

        with self.assertRaises(ValueError):
            LLMModel(name="   ")

        # Invalid token sizes should raise ValueError
        with self.assertRaises(ValueError):
            LLMModel(name="valid-name", input_token_max_size=-10)

        with self.assertRaises(ValueError):
            LLMModel(name="valid-name", output_token_max_size=0)

        # Unrecognized sdk_type should raise ValueError
        with self.assertRaises(ValueError) as ctx:
            LLMModel(name="deepseek-chat", sdk_type="deepseek")
        self.assertIn("custom", str(ctx.exception))

    def test_get_api_key_and_base_url_with_defaults(self):
        model = LLMModel(name="TEST_MODEL")

        self.assertEqual(model.api_key_env_name, "TEST_MODEL_API_KEY")
        self.assertEqual(model.base_url_env_name, "TEST_MODEL_BASE_URL")

        # Clean environment before test
        for k in ["TEST_MODEL_API_KEY", "TEST_MODEL_BASE_URL"]:
            if k in os.environ:
                del os.environ[k]

        self.assertIsNone(model.get_api_key())
        self.assertEqual(model.get_api_key(default="fallback_key"), "fallback_key")

        with self.assertRaises(EnvironmentError):
            model.get_api_key(raise_if_missing=True)

        # Set env vars and test retrieval
        os.environ["TEST_MODEL_API_KEY"] = "sk-secret-key-12345"
        os.environ["TEST_MODEL_BASE_URL"] = "https://test.api/v1"

        try:
            self.assertEqual(model.get_api_key(), "sk-secret-key-12345")
            self.assertEqual(model.get_base_url(), "https://test.api/v1")
        finally:
            del os.environ["TEST_MODEL_API_KEY"]
            del os.environ["TEST_MODEL_BASE_URL"]

    def test_dict_serialization(self):
        model = LLMModel(
            name="serializable-model",
            sdk_type=SDKType.GOOGLE_GENAI,
            input_token_max_size=100000,
            output_token_max_size=4096,
            supports_vision=True,
        )

        data = model.to_dict()
        self.assertEqual(data["name"], "serializable-model")
        self.assertEqual(data["api_key_env_name"], "serializable-model_API_KEY")
        self.assertEqual(data["base_url_env_name"], "serializable-model_BASE_URL")
        self.assertEqual(data["sdk_type"], "google_genai")
        self.assertTrue(data["supports_vision"])

        reconstructed = LLMModel.from_dict(data)
        self.assertEqual(reconstructed.name, model.name)
        self.assertEqual(reconstructed.api_key_env_name, "serializable-model_API_KEY")
        self.assertEqual(reconstructed.sdk_type, SDKType.GOOGLE_GENAI)
        self.assertEqual(reconstructed.input_token_max_size, 100000)

    def test_json_string_direct_loading(self):
        # 1. Loading from raw JSON string with LLMModel.from_json()
        raw_json = """{
            "name": "gpt-4o",
            "api_key_env_name": "OPENAI_API_KEY",
            "base_url_env_name": "OPENAI_BASE_URL",
            "sdk_type": "openai",
            "input_token_max_size": 128000,
            "output_token_max_size": 16384,
            "supports_vision": true
        }"""
        model = LLMModel.from_json(raw_json)
        self.assertEqual(model.name, "gpt-4o")
        self.assertEqual(model.api_key_env_name, "OPENAI_API_KEY")
        self.assertEqual(model.base_url_env_name, "OPENAI_BASE_URL")
        self.assertEqual(model.sdk_type, SDKType.OPENAI)
        self.assertEqual(model.input_token_max_size, 128000)
        self.assertEqual(model.output_token_max_size, 16384)
        self.assertTrue(model.supports_vision)

        # 2. Minimal JSON string (relying on defaults)
        minimal_json = '{"name": "deepseek-chat"}'
        minimal_model = LLMModel.from_json(minimal_json)
        self.assertEqual(minimal_model.name, "deepseek-chat")
        self.assertEqual(minimal_model.api_key_env_name, "deepseek-chat_API_KEY")
        self.assertEqual(minimal_model.base_url_env_name, "deepseek-chat_BASE_URL")
        self.assertEqual(minimal_model.sdk_type, SDKType.OPENAI)
        self.assertEqual(minimal_model.input_token_max_size, 128_000)

        # 3. Round-trip serialization
        json_output = model.to_json(indent=2)
        self.assertIsInstance(json_output, str)
        reloaded = LLMModel.from_json(json_output)
        self.assertEqual(reloaded.name, model.name)
        self.assertEqual(reloaded.api_key_env_name, model.api_key_env_name)
        self.assertEqual(reloaded.sdk_type, model.sdk_type)
        self.assertEqual(reloaded.input_token_max_size, model.input_token_max_size)

    def test_from_dict_with_raw_json(self):
        raw_json = """{
            "name": "gpt-4o",
            "api_key_env": "OPENAI_API_KEY",
            "base_url_env": "OPENAI_BASE_URL",
            "sdk_type": "openai",
            "max_input_tokens": 128000,
            "max_output_tokens": 16384,
            "supports_vision": true
        }"""

        from_raw = LLMModel.from_dict(raw_json)
        self.assertEqual(from_raw.name, "gpt-4o")
        self.assertEqual(from_raw.api_key_env_name, "OPENAI_API_KEY")
        self.assertEqual(from_raw.base_url_env_name, "OPENAI_BASE_URL")
        self.assertEqual(from_raw.sdk_type, SDKType.OPENAI)
        self.assertEqual(from_raw.input_token_max_size, 128000)
        self.assertEqual(from_raw.output_token_max_size, 16384)
        self.assertTrue(from_raw.supports_vision)

        with self.assertRaises(json.JSONDecodeError):
            LLMModel.from_dict("{invalid json")

        with self.assertRaises(ValueError):
            LLMModel.from_dict('["not", "a", "dict"]')

    def test_from_dict_with_yaml(self):
        raw_yaml = """
# Model configuration in YAML
name: claude-3-5-sonnet
api_key_env: ANTHROPIC_API_KEY
base_url_env: ANTHROPIC_BASE_URL
sdk_type: anthropic
max_input_tokens: 200000
max_output_tokens: 8192
default_base_url: https://api.anthropic.com/v1
description: "Anthropic Claude 3.5 Sonnet"
supports_vision: true
supports_streaming: true
supports_function_calling: true
extra_kwargs:
  temperature: 0.2
  stop_sequences:
    - "END"
    - "STOP"
"""

        model = LLMModel.from_dict(raw_yaml)
        self.assertEqual(model.name, "claude-3-5-sonnet")
        self.assertEqual(model.api_key_env_name, "ANTHROPIC_API_KEY")
        self.assertEqual(model.base_url_env_name, "ANTHROPIC_BASE_URL")
        self.assertEqual(model.sdk_type, SDKType.ANTHROPIC)
        self.assertEqual(model.input_token_max_size, 200000)
        self.assertEqual(model.output_token_max_size, 8192)
        self.assertEqual(model.default_base_url, "https://api.anthropic.com/v1")
        self.assertEqual(model.description, "Anthropic Claude 3.5 Sonnet")
        self.assertTrue(model.supports_vision)
        self.assertEqual(
            model.extra_kwargs,
            {"temperature": 0.2, "stop_sequences": ["END", "STOP"]},
        )

        # Minimal YAML relying on defaults
        minimal_yaml = "---\nname: deepseek-r1\n"
        minimal_model = LLMModel.from_dict(minimal_yaml)
        self.assertEqual(minimal_model.name, "deepseek-r1")
        self.assertEqual(minimal_model.api_key_env_name, "deepseek-r1_API_KEY")
        self.assertEqual(minimal_model.sdk_type, SDKType.OPENAI)

        # Invalid or non-mapping YAML inputs
        with self.assertRaises(ValueError):
            LLMModel.from_dict("- item1\n- item2")

        with self.assertRaises(ValueError):
            LLMModel.from_dict("just a plain string")

        with self.assertRaises(ValueError):
            LLMModel.from_dict("name: gpt-4o\n\tsdk_type: openai")

        with self.assertRaises(ValueError):
            LLMModel.from_dict("   ")

        with self.assertRaises(TypeError):
            LLMModel.from_dict(123)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
