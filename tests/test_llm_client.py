"""Unit tests for LLMClient and run_llm_call."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import llm_client
from llm_client import LLMClient, resolve_litellm_model_name, run_llm_call
from llm_model import LLMModel, SDKType
from message_history import MessageHistory, MessageValidationError


class TestLLMClient(unittest.TestCase):

    def setUp(self):
        self.model = LLMModel(
            name="gpt-4o",
            api_key_env_name="TEST_OPENAI_KEY",
            base_url_env_name="TEST_OPENAI_URL",
            sdk_type=SDKType.OPENAI,
            input_token_max_size=128_000,
            output_token_max_size=4_096,
            extra_kwargs={"top_p": 0.9},
        )

    def test_llm_client_properties(self):
        client = LLMClient(model=self.model)
        self.assertIs(client.model, self.model)
        self.assertIsNone(client.temperature)
        self.assertIsInstance(client.context_memory, MessageHistory)
        self.assertEqual(client.context_memory.to_list(), [])
        self.assertFalse(hasattr(client, "prompt"))
        self.assertFalse(hasattr(client, "context_memory_total_size"))

        custom_history = MessageHistory("Be concise.")
        client_custom = LLMClient(
            model=self.model,
            temperature=0.5,
            context_memory=custom_history,
        )
        self.assertEqual(client_custom.temperature, 0.5)
        self.assertIs(client_custom.context_memory, custom_history)
        self.assertEqual(
            client_custom.context_memory.to_list(),
            [{"role": "system", "content": "Be concise."}],
        )

        # Passing a raw list instead of MessageHistory must be rejected strictly
        with self.assertRaises(TypeError):
            LLMClient(
                model=self.model,
                context_memory=[{"role": "system", "content": "Be concise."}],  # type: ignore[arg-type]
            )

    def test_resolve_litellm_model_name(self):
        self.assertEqual(resolve_litellm_model_name(self.model), "gpt-4o")
        self.assertEqual(
            resolve_litellm_model_name(
                LLMModel(name="claude-3-5-sonnet", sdk_type=SDKType.ANTHROPIC)
            ),
            "anthropic/claude-3-5-sonnet",
        )
        self.assertEqual(
            resolve_litellm_model_name(
                LLMModel(name="gemini-2.5-pro", sdk_type=SDKType.GOOGLE_GENAI)
            ),
            "gemini/gemini-2.5-pro",
        )
        self.assertEqual(
            resolve_litellm_model_name(
                LLMModel(name="llama3.2", sdk_type=SDKType.OLLAMA)
            ),
            "ollama/llama3.2",
        )
        self.assertEqual(
            resolve_litellm_model_name(
                LLMModel(name="deepseek/deepseek-chat", sdk_type=SDKType.CUSTOM)
            ),
            "deepseek/deepseek-chat",
        )
        self.assertEqual(
            resolve_litellm_model_name(
                LLMModel(name="groq/llama3-70b-8192", sdk_type=SDKType.GROQ)
            ),
            "groq/llama3-70b-8192",
        )

    def test_run_llm_call_uses_litellm(self):
        fake_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Hi!"))]
        )
        fake_litellm = MagicMock()
        fake_litellm.token_counter.return_value = 500
        fake_litellm.completion.return_value = fake_response

        os.environ["TEST_OPENAI_KEY"] = "sk-test-123"
        os.environ["TEST_OPENAI_URL"] = "https://custom.endpoint/v1"
        try:
            client = LLMClient(
                model=self.model,
                temperature=0.3,
                context_memory=MessageHistory("Helpful assistant"),
            )
            with patch.object(llm_client, "litellm", fake_litellm):
                resp = run_llm_call(client, prompt="Hello")

            self.assertIs(resp, fake_response)
            fake_litellm.token_counter.assert_called_once_with(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "Helpful assistant"},
                    {"role": "user", "content": "Hello"},
                ],
            )
            fake_litellm.completion.assert_called_once_with(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "Helpful assistant"},
                    {"role": "user", "content": "Hello"},
                ],
                max_tokens=4_096,
                top_p=0.9,
                temperature=0.3,
                api_key="sk-test-123",
                api_base="https://custom.endpoint/v1",
            )
        finally:
            del os.environ["TEST_OPENAI_KEY"]
            del os.environ["TEST_OPENAI_URL"]

    def test_run_llm_call_validation_and_token_limit_check(self):
        client = LLMClient(model=self.model)
        fake_litellm = MagicMock()

        with patch.object(llm_client, "litellm", None):
            with self.assertRaises(ImportError):
                run_llm_call(client, prompt="Hello")

        with patch.object(llm_client, "litellm", fake_litellm):
            with self.assertRaises(ValueError):
                run_llm_call(client, prompt="   ")

            # Auto-counted tokens via litellm.token_counter equal to or larger than limit must raise ValueError
            fake_litellm.token_counter.return_value = 128_000
            with self.assertRaises(ValueError):
                run_llm_call(client, prompt="Hello")

            fake_litellm.token_counter.return_value = 200_000
            with self.assertRaises(ValueError):
                run_llm_call(client, prompt="Hello")
            fake_litellm.completion.assert_not_called()

    def test_run_llm_call_optional_prompt_and_tools(self):
        fake_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Done."))]
        )
        fake_litellm = MagicMock()
        fake_litellm.token_counter.return_value = 100
        fake_litellm.completion.return_value = fake_response

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

        empty_client = LLMClient(model=self.model)
        with patch.object(llm_client, "litellm", fake_litellm):
            with self.assertRaises(ValueError):
                run_llm_call(empty_client)

            history = MessageHistory()
            history.add_user("Run ping")
            history.add_assistant(
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "ping", "arguments": "{}"},
                    }
                ]
            )
            pending_client = LLMClient(model=self.model, context_memory=history)
            with self.assertRaises(MessageValidationError):
                run_llm_call(pending_client, prompt="Next prompt", tools=tools)
            with self.assertRaises(MessageValidationError):
                run_llm_call(pending_client, prompt=None, tools=tools)
            fake_litellm.completion.assert_not_called()

            history.add_tool("call_1", "pong")
            client = LLMClient(model=self.model, context_memory=history)
            resp = run_llm_call(client, prompt=None, tools=tools)

        self.assertIs(resp, fake_response)
        expected_messages = history.to_list()
        fake_litellm.token_counter.assert_called_once_with(
            model="gpt-4o",
            messages=expected_messages,
            tools=tools,
        )
        fake_litellm.completion.assert_called_once_with(
            model="gpt-4o",
            messages=expected_messages,
            max_tokens=4_096,
            top_p=0.9,
            tools=tools,
        )

    def test_run_llm_call_tool_choice_forwarding(self):
        fake_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Done."))]
        )
        fake_litellm = MagicMock()
        fake_litellm.token_counter.return_value = 100
        fake_litellm.completion.return_value = fake_response

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        client = LLMClient(model=self.model)

        with patch.object(llm_client, "litellm", fake_litellm):
            # Blank tool_choice string should raise ValueError
            with self.assertRaises(ValueError):
                run_llm_call(client, prompt="Hi", tools=tools, tool_choice="   ")

            # Without tools (None or empty), tool_choice is NOT forwarded
            run_llm_call(client, prompt="Hi", tool_choice="required")
            fake_litellm.token_counter.assert_called_with(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Hi"}],
            )
            fake_litellm.completion.assert_called_with(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Hi"}],
                max_tokens=4_096,
                top_p=0.9,
            )

            run_llm_call(client, prompt="Hi", tools=[], tool_choice="required")
            fake_litellm.token_counter.assert_called_with(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Hi"}],
            )
            fake_litellm.completion.assert_called_with(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Hi"}],
                max_tokens=4_096,
                top_p=0.9,
            )

            # With non-empty tools, tool_choice (string or dict) IS forwarded
            specific_choice = {"type": "function", "function": {"name": "ping"}}
            run_llm_call(client, prompt="Hi", tools=tools, tool_choice=specific_choice)
            fake_litellm.token_counter.assert_called_with(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Hi"}],
                tools=tools,
                tool_choice=specific_choice,
            )
            fake_litellm.completion.assert_called_with(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Hi"}],
                max_tokens=4_096,
                top_p=0.9,
                tools=tools,
                tool_choice=specific_choice,
            )


if __name__ == "__main__":
    unittest.main()
