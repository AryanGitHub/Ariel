"""Example demonstrating how to use the LLMModel class and load directly from JSON."""

import os
from llm_model import LLMModel, SDKType

def main():
    print("=== 1. Instantiating with Default Env Names ===")
    gpt4o = LLMModel(
        name="OPENAI",
        sdk_type=SDKType.OPENAI,
        input_token_max_size=128_000,
        output_token_max_size=16_384,
    )
    print(f"Model Name        : {gpt4o.name}")
    print(f"API Key Env Name  : {gpt4o.api_key_env_name}")
    print(f"Base URL Env Name : {gpt4o.base_url_env_name}")

    print("\n=== 2. Exporting to JSON String ===")
    json_str = gpt4o.to_json(indent=2)
    print("Exported JSON string:")
    print(json_str)

    print("\n=== 3. Directly Loading from a JSON String (Full Config) ===")
    custom_json = """{
        "name": "claude-3-5-sonnet",
        "api_key_env_name": "ANTHROPIC_API_KEY",
        "sdk_type": "anthropic",
        "input_token_max_size": 200000,
        "output_token_max_size": 8192,
        "supports_vision": true
    }"""
    loaded_model = LLMModel.from_json(custom_json)
    print(f"Loaded Name       : {loaded_model.name}")
    print(f"Loaded SDK Type   : {loaded_model.sdk_type.value}")
    print(f"Loaded Input Max  : {loaded_model.input_token_max_size:,}")
    print(f"Loaded API Key Env: {loaded_model.api_key_env_name}")
    print(f"Loaded Base URLEnv: {loaded_model.base_url_env_name}")

    print("\n=== 4. Directly Loading from a Minimal JSON String ===")
    minimal_json = '{"name": "deepseek-r1"}'
    minimal_model = LLMModel.from_json(minimal_json)
    print(f"Loaded Minimal Name       : {minimal_model.name}")
    print(f"Auto-generated API Key Env: {minimal_model.api_key_env_name}")
    print(f"Auto-generated Base URLEnv: {minimal_model.base_url_env_name}")

    print("\n=== 5. Directly Loading from a YAML String ===")
    custom_yaml = """
name: gemini-2.5-pro
api_key_env_name: GEMINI_API_KEY
sdk_type: google_genai
input_token_max_size: 1000000
output_token_max_size: 8192
supports_vision: true
"""
    yaml_model = LLMModel.from_dict(custom_yaml)
    print(f"Loaded YAML Name          : {yaml_model.name}")
    print(f"Loaded YAML SDK Type      : {yaml_model.sdk_type.value}")
    print(f"Loaded YAML Input Max     : {yaml_model.input_token_max_size:,}")
    print(f"Loaded YAML API Key Env   : {yaml_model.api_key_env_name}")
    print(f"Loaded YAML SupportsVision: {yaml_model.supports_vision}")

if __name__ == "__main__":
    main()
