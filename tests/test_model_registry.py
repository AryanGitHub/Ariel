"""Unit tests for the ModelRegistry class."""

import json
from pathlib import Path
import tempfile
import unittest

from llm_model import LLMModel, SDKType
from model_registry import ModelRegistry


class TestModelRegistry(unittest.TestCase):

    def setUp(self):
        self.gpt4o = LLMModel(
            name="gpt-4o",
            api_key_env_name="OPENAI_API_KEY",
            sdk_type=SDKType.OPENAI,
            input_token_max_size=128_000,
            output_token_max_size=16_384,
            supports_vision=True,
        )
        self.claude = LLMModel(
            name="claude-3-5-sonnet",
            api_key_env_name="ANTHROPIC_API_KEY",
            sdk_type=SDKType.ANTHROPIC,
            input_token_max_size=200_000,
            output_token_max_size=8_192,
            supports_vision=True,
        )
        self.llama = LLMModel(
            name="llama3.2",
            sdk_type=SDKType.OLLAMA,
            default_base_url="http://localhost:11434/v1",
            input_token_max_size=32_000,
            output_token_max_size=4_096,
            supports_vision=False,
            supports_function_calling=False,
        )

    def test_init_and_collection_operations(self):
        registry = ModelRegistry([self.gpt4o, self.claude])

        self.assertEqual(registry.version, ModelRegistry.SCHEMA_VERSION)
        self.assertEqual(len(registry), 2)
        self.assertEqual(registry.names(), ["gpt-4o", "claude-3-5-sonnet"])
        self.assertEqual(registry.list_models(), [self.gpt4o, self.claude])
        self.assertIn("gpt-4o", registry)
        self.assertIn(self.gpt4o, registry)
        self.assertNotIn("missing", registry)
        self.assertEqual(registry["gpt-4o"], self.gpt4o)
        self.assertEqual(registry.get("claude-3-5-sonnet"), self.claude)
        self.assertIsNone(registry.get("unknown"))
        self.assertEqual(list(registry), [self.gpt4o, self.claude])

        # Invalid version in constructor
        with self.assertRaises(ValueError):
            ModelRegistry(version="2.0")
        with self.assertRaises(ValueError):
            ModelRegistry(version=1)  # type: ignore[arg-type]

    def test_add_overwrite_remove_and_clear(self):
        registry = ModelRegistry()
        registry.add(self.gpt4o)

        with self.assertRaises(TypeError):
            registry.add({"name": "not-a-model"})  # type: ignore[arg-type]

        # Duplicate name rejected by default
        updated_gpt4o = LLMModel(name="gpt-4o", output_token_max_size=8192)
        with self.assertRaises(ValueError):
            registry.add(updated_gpt4o)

        # Overwrite allowed explicitly
        registry.add(updated_gpt4o, overwrite=True)
        self.assertEqual(registry["gpt-4o"].output_token_max_size, 8192)

        # Remove existing and missing
        removed = registry.remove("gpt-4o")
        self.assertEqual(removed, updated_gpt4o)
        self.assertEqual(len(registry), 0)

        with self.assertRaises(KeyError):
            registry.remove("gpt-4o")

        registry.add_many([self.gpt4o, self.claude])
        self.assertEqual(len(registry), 2)
        registry.clear()
        self.assertEqual(len(registry), 0)

    def test_filter_and_find_by_sdk(self):
        registry = ModelRegistry([self.gpt4o, self.claude, self.llama])

        self.assertEqual(registry.find_by_sdk(SDKType.ANTHROPIC), [self.claude])
        self.assertEqual(registry.find_by_sdk("ollama"), [self.llama])
        self.assertEqual(registry.filter(supports_vision=True), [self.gpt4o, self.claude])
        self.assertEqual(
            registry.filter(supports_function_calling=False), [self.llama]
        )
        self.assertEqual(
            registry.filter(min_input_tokens=150_000), [self.claude]
        )
        self.assertEqual(
            registry.filter(supports_vision=True, min_output_tokens=10_000),
            [self.gpt4o],
        )

    def test_yaml_and_json_file_roundtrip(self):
        yaml_content = """
version: "1.0"
models:
  - name: gpt-4o
    api_key_env: OPENAI_API_KEY
    sdk_type: openai
    max_input_tokens: 128000
    max_output_tokens: 16384
    supports_vision: true
  - name: llama3.2
    sdk_type: ollama
    default_base_url: http://localhost:11434/v1
    extra_kwargs:
      keep_alive: "5m"
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            yaml_path = tmp / "models.yaml"
            yaml_path.write_text(yaml_content, encoding="utf-8")

            reg = ModelRegistry.from_file(yaml_path)
            self.assertEqual(reg.version, "1.0")
            self.assertEqual(reg.names(), ["gpt-4o", "llama3.2"])
            self.assertEqual(reg["gpt-4o"].api_key_env_name, "OPENAI_API_KEY")
            self.assertEqual(reg["llama3.2"].extra_kwargs, {"keep_alive": "5m"})

            # Save to JSON and reload
            json_path = tmp / "models.json"
            reg.save_file(json_path)
            parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(list(parsed_json.keys()), ["version", "models"])
            self.assertEqual(parsed_json["version"], "1.0")

            from_json = ModelRegistry.from_file(json_path)
            self.assertEqual(from_json.list_models(), reg.list_models())

            # Save to .yml and verify version appears at the start
            yml_path = tmp / "exported.yml"
            reg.save_file(yml_path)
            self.assertTrue(yml_path.read_text(encoding="utf-8").startswith("version: "))
            from_yml = ModelRegistry.from_file(yml_path)
            self.assertEqual(from_yml.list_models(), reg.list_models())

            # Unknown extension falls back to JSON/YAML parsing
            conf_path = tmp / "models.conf"
            conf_path.write_text(yaml_content, encoding="utf-8")
            from_conf = ModelRegistry.from_file(conf_path)
            self.assertEqual(from_conf.names(), ["gpt-4o", "llama3.2"])

            # Unsupported extension on save raises ValueError
            with self.assertRaises(ValueError):
                reg.save_file(tmp / "models.txt")

    def test_load_file_merge_and_overwrite(self):
        base_yaml = 'version: "1.0"\nmodels:\n  - name: gpt-4o\n'
        extra_json = json.dumps(
            {
                "version": "1.0",
                "models": [
                    {"name": "gpt-4o", "output_token_max_size": 16384},
                    {"name": "deepseek-chat"},
                ],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            base_path = tmp / "base.yaml"
            extra_path = tmp / "extra.json"
            base_path.write_text(base_yaml, encoding="utf-8")
            extra_path.write_text(extra_json, encoding="utf-8")

            reg = ModelRegistry.from_file(base_path)
            with self.assertRaises(ValueError):
                reg.load_file(extra_path, overwrite=False)

            # Re-create clean registry and merge with overwrite=True
            reg = ModelRegistry.from_file(base_path)
            loaded = reg.load_file(extra_path, overwrite=True)
            self.assertEqual([m.name for m in loaded], ["gpt-4o", "deepseek-chat"])
            self.assertEqual(reg["gpt-4o"].output_token_max_size, 16384)
            self.assertIn("deepseek-chat", reg)

    def test_strict_schema_validation_errors(self):
        invalid_yaml_cases = [
            "",
            "   \n",
            "- name: gpt-4o\n",  # bare top-level list rejected
            '"just a string"\n',  # non-mapping root
            "models:\n  - name: gpt-4o\n",  # missing version
            "version: 1.0\nmodels:\n  - name: gpt-4o\n",  # float version
            "version: 1\nmodels:\n  - name: gpt-4o\n",  # int version
            'version: "   "\nmodels:\n  - name: gpt-4o\n',  # blank version
            'version: "2.0"\nmodels:\n  - name: gpt-4o\n',  # unsupported version
            'version: "1.0"\n',  # missing models key
            'version: "1.0"\nmodels: not-a-list\n',  # non-list models
            'version: "1.0"\nmodels:\n  - "not-a-dict"\n',  # non-dict model item
            "version: [unclosed\n",  # invalid YAML syntax
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_yaml = Path(tmpdir) / "bad.yaml"
            for content in invalid_yaml_cases:
                bad_yaml.write_text(content, encoding="utf-8")
                with self.subTest(content=content):
                    with self.assertRaises(ValueError):
                        ModelRegistry.from_file(bad_yaml)

            # Bare JSON list also rejected strictly
            bad_json = Path(tmpdir) / "bad.json"
            bad_json.write_text('[{"name": "gpt-4o"}]', encoding="utf-8")
            with self.assertRaises(ValueError):
                ModelRegistry.from_file(bad_json)


if __name__ == "__main__":
    unittest.main()
