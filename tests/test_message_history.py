"""Unit tests for `MessageHistory` invariants, formatting, pruning, and serialization."""

from __future__ import annotations

import json
from typing import Any
import unittest

from message_history import MessageHistory, MessageValidationError


class _DummyToolCallModel:
    """Duck-typed OpenAI tool call object for unit testing."""

    def __init__(self, tc_id: str, name: str, arguments: Any) -> None:
        self.id = tc_id
        self.type = "function"
        self.function = {"name": name, "arguments": arguments}


class _DummySDKMessage:
    """Duck-typed message object without `.model_dump()` for attribute extraction tests."""

    def __init__(
        self,
        *,
        role: str = "assistant",
        content: str | None = None,
        tool_calls: list[Any] | None = None,
        refusal: str | None = None,
        name: str | None = None,
    ) -> None:
        self.role = role
        self.content = content
        self.tool_calls = tool_calls
        self.refusal = refusal
        self.name = name


class _DummyAssistantMessage:
    """Duck-typed OpenAI ChatCompletionMessage / Pydantic model supporting `.model_dump()`."""

    def __init__(
        self,
        *,
        content: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        refusal: str | None = None,
        name: str | None = None,
    ) -> None:
        self._payload: dict[str, Any] = {"role": "assistant"}
        if content is not None:
            self._payload["content"] = content
        if tool_calls is not None:
            self._payload["tool_calls"] = tool_calls
        if refusal is not None:
            self._payload["refusal"] = refusal
        if name is not None:
            self._payload["name"] = name

    def model_dump(self, *, exclude_none: bool = False) -> dict[str, Any]:
        if exclude_none:
            return {k: v for k, v in self._payload.items() if v is not None}
        return dict(self._payload)


class TestMessageHistory(unittest.TestCase):
    """Comprehensive unit tests for `MessageHistory` invariants and helpers."""

    def test_system_and_developer_prefix_immutability(self) -> None:
        hist = MessageHistory(system_prompt="Initial system.", system_role="system")
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist.to_list()[0], {"role": "system", "content": "Initial system."})

        hist.add_user("First user turn")
        hist.add_assistant(content="First reply")

        # Subsequent turns never modify index 0; set_system_prompt updates index 0 in place
        updated = hist.set_system_prompt("Updated developer prompt.", role="developer")
        self.assertEqual(updated, {"role": "developer", "content": "Updated developer prompt."})
        messages = hist.to_list()
        self.assertEqual(len(messages), 3)
        self.assertEqual(messages[0], {"role": "developer", "content": "Updated developer prompt."})
        self.assertEqual(messages[1]["content"], "First user turn")

        # Deep-copy isolation: mutating returned to_list() must not affect internal messages
        messages[0]["content"] = "TAMPERED"
        self.assertEqual(hist.to_list()[0]["content"], "Updated developer prompt.")

        # Inserting a system prompt later when initialized without one preserves subsequent turns
        no_sys = MessageHistory()
        no_sys.add_user("Hi")
        no_sys.set_system_prompt("Late system")
        self.assertEqual(
            no_sys.to_list(),
            [
                {"role": "system", "content": "Late system"},
                {"role": "user", "content": "Hi"},
            ],
        )

        # reset(keep_system=True) clears user turns when no system prompt is present
        no_sys_only = MessageHistory()
        no_sys_only.add_user("Temp")
        no_sys_only.reset(keep_system=True)
        self.assertEqual(len(no_sys_only), 0)

        hist.reset(keep_system=True)
        self.assertEqual(hist.to_list(), [{"role": "developer", "content": "Updated developer prompt."}])
        hist.reset(keep_system=False)
        self.assertEqual(len(hist), 0)

    def test_user_metadata_and_name(self) -> None:
        hist = MessageHistory("System")
        plain = hist.add_user("Run tests", metadata="CWD: /repo\nGit: main", name="alice")
        self.assertEqual(
            plain,
            {
                "role": "user",
                "content": "CWD: /repo\nGit: main\n\nRun tests",
                "name": "alice",
            },
        )

        simple = hist.add_user("Plain text message")
        self.assertEqual(simple, {"role": "user", "content": "Plain text message"})
        self.assertNotIn("name", simple)

        with self.assertRaises(MessageValidationError):
            hist.add_user("   ")
        with self.assertRaises(MessageValidationError):
            hist.add_user(["not", "text"])  # type: ignore[arg-type]

    def test_assistant_normalization_model_dump_and_parallel_tools(self) -> None:
        hist = MessageHistory("You are an assistant.")
        hist.add_user("Check weather and time.")

        sdk_msg = _DummyAssistantMessage(
            tool_calls=[
                {
                    "id": "call_1",
                    "function": {"name": "get_weather", "arguments": {"city": "NYC"}},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "get_time", "arguments": '{"tz": "UTC"}'},
                },
            ]
        )
        added = hist.add_assistant(sdk_msg)
        self.assertEqual(
            added["tool_calls"],
            [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "get_time", "arguments": '{"tz": "UTC"}'},
                },
            ],
        )
        self.assertEqual(hist.pending_tool_call_ids, ["call_1", "call_2"])

        batch_msgs = hist.add_tool_batch({"call_1": "72F sunny", "call_2": "12:00 UTC"})
        self.assertEqual(
            batch_msgs,
            [
                {"role": "tool", "tool_call_id": "call_1", "content": "72F sunny"},
                {"role": "tool", "tool_call_id": "call_2", "content": "12:00 UTC"},
            ],
        )
        self.assertEqual(hist.pending_tool_call_ids, [])

        final_msg = hist.add_assistant(content="It is 72F and 12:00 UTC.")
        self.assertEqual(final_msg, {"role": "assistant", "content": "It is 72F and 12:00 UTC."})

        # Refusal-only assistant message is valid
        hist.add_user("Do something unsafe")
        refusal_msg = hist.add_assistant(refusal="I cannot help with that.")
        self.assertEqual(
            refusal_msg,
            {"role": "assistant", "refusal": "I cannot help with that."},
        )

        # Attribute-based SDK message and list-of-tuples add_tool_batch
        hist.add_user("Ping")
        attr_msg = _DummySDKMessage(
            tool_calls=[_DummyToolCallModel("call_3", "ping", {"verbose": True})]
        )
        added_attr = hist.add_assistant(attr_msg)
        self.assertEqual(
            added_attr["tool_calls"][0]["function"]["arguments"],
            '{"verbose": true}',
        )
        tuple_batch = hist.add_tool_batch([("call_3", "pong")])
        self.assertEqual(
            tuple_batch,
            [{"role": "tool", "tool_call_id": "call_3", "content": "pong"}],
        )

    def test_validation_errors_on_broken_invariants(self) -> None:
        hist = MessageHistory("System")

        # Orphaned tool message with no pending tool calls
        with self.assertRaises(MessageValidationError):
            hist.add_tool("call_1", "orphan")

        # Empty assistant message rejected
        with self.assertRaises(MessageValidationError):
            hist.add_assistant()
        with self.assertRaises(MessageValidationError):
            hist.add_assistant(content="   ")

        hist.add_user("Run parallel tools")
        hist.add_assistant(
            tool_calls=[
                {"id": "c1", "function": {"name": "t1", "arguments": {"x": 1}}},
                {"id": "c2", "function": {"name": "t2", "arguments": {}}},
            ]
        )

        # Premature user or assistant message while tool calls are pending
        with self.assertRaises(MessageValidationError):
            hist.add_user("Interrupting user")
        with self.assertRaises(MessageValidationError):
            hist.add_assistant(content="Interrupting assistant")

        # Mismatched tool_call_id
        with self.assertRaises(MessageValidationError):
            hist.add_tool("wrong_id", "oops")

        # Answer first tool call, then duplicate it
        hist.add_tool("c1", "ok1")
        self.assertEqual(hist.pending_tool_call_ids, ["c2"])
        with self.assertRaises(MessageValidationError):
            hist.add_tool("c1", "duplicate")

        # Atomic batch failure does not partially mutate history
        with self.assertRaises(MessageValidationError):
            hist.add_tool_batch([("c2", "ok2"), ("c2", "dup")])
        self.assertEqual(hist.pending_tool_call_ids, ["c2"])

        hist.add_tool("c2", "ok2")
        self.assertEqual(hist.pending_tool_call_ids, [])

    def test_json_roundtrip_and_deserialization_validation(self) -> None:
        hist = MessageHistory("System", system_role="developer")
        hist.add_user("Inspect", metadata="Dir: /app", name="bob")
        hist.add_assistant(
            tool_calls=[{"id": "c1", "function": {"name": "stat", "arguments": {"path": "/app"}}}]
        )
        hist.add_tool("c1", "ok")
        hist.add_assistant(content="All good.")

        raw = hist.to_json()
        reloaded = MessageHistory.from_json(raw)
        self.assertEqual(reloaded.to_list(), hist.to_list())

        # Non-string user content rejected in text-only mode
        non_text_user = json.dumps(
            [
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            ]
        )
        with self.assertRaises(MessageValidationError):
            MessageHistory.from_json(non_text_user)

        # Invalid sequences in JSON must fail validation on load
        broken_json = json.dumps(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
                },
                {"role": "user", "content": "missing tool output!"},
            ]
        )
        with self.assertRaises(MessageValidationError):
            MessageHistory.from_json(broken_json)

        misplaced_system = json.dumps(
            [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "late sys"},
            ]
        )
        with self.assertRaises(MessageValidationError):
            MessageHistory.from_json(misplaced_system)

    def test_rollback_to_and_validation(self) -> None:
        hist = MessageHistory("System")
        hist.add_user("Turn 1")
        hist.add_assistant(content="Done 1")
        checkpoint = len(hist)

        hist.add_user("Turn 2")
        hist.add_assistant(tool_calls=[{"id": "c1", "function": {"name": "ping", "arguments": {}}}])
        self.assertEqual(hist.pending_tool_call_ids, ["c1"])

        # Rolling back restores Turn 1 cleanly and clears pending tool calls from Turn 2
        hist.rollback_to(checkpoint)
        self.assertEqual(
            hist.to_list(),
            [
                {"role": "system", "content": "System"},
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant", "content": "Done 1"},
            ],
        )
        self.assertEqual(hist.pending_tool_call_ids, [])

        # Rolling back to current length is a no-op; rolling back to 0 clears everything
        hist.rollback_to(len(hist))
        self.assertEqual(len(hist), 3)
        hist.rollback_to(0)
        self.assertEqual(hist.to_list(), [])

        for bad_length in (-1, 1, True, "0"):
            with self.assertRaises(MessageValidationError):
                hist.rollback_to(bad_length)  # type: ignore[arg-type]

    # --- Pruning & compaction tests (commented out while section is disabled) ---

    # def test_pruning_and_boundary_safe_compaction(self) -> None:
    #     hist = MessageHistory("System prompt")
    #
    #     # Turn 1 (with tool call + large output)
    #     hist.add_user("Turn 1 request")
    #     hist.add_assistant(
    #         tool_calls=[{"id": "t1", "function": {"name": "read", "arguments": {"p": "a.py"}}}]
    #     )
    #     hist.add_tool("t1", "X" * 1000)
    #     hist.add_assistant(content="Turn 1 done.")
    #
    #     # Turn 2 (with tool call + large output)
    #     hist.add_user("Turn 2 request")
    #     hist.add_assistant(
    #         tool_calls=[{"id": "t2", "function": {"name": "read", "arguments": {"p": "b.py"}}}]
    #     )
    #     hist.add_tool("t2", "Y" * 1000)
    #     hist.add_assistant(content="Turn 2 done.")
    #
    #     # Turn 3 (recent)
    #     hist.add_user("Turn 3 request")
    #     hist.add_assistant(content="Turn 3 done.")
    #
    #     # Indices: 0=sys, 1=u1, 2=a1(tc), 3=t1, 4=a1, 5=u2, 6=a2(tc), 7=t2, 8=a2, 9=u3, 10=a3
    #     self.assertEqual(hist.get_safe_turn_boundaries(), [1, 5, 9])
    #
    #     # Prune older than last 6 messages (indices 5..10 kept; 1..4 eligible -> index 3 pruned)
    #     pruned = hist.prune_old_tool_outputs(keep_recent_messages=6, max_tool_chars=500)
    #     self.assertEqual(pruned, 1)
    #     msgs = hist.to_list()
    #     self.assertEqual(msgs[3]["content"], "[Truncated tool output: 1000 chars]")
    #     self.assertEqual(msgs[3]["tool_call_id"], "t1")
    #     self.assertEqual(len(msgs[7]["content"]), 1000)
    #     self.assertEqual(msgs[0]["content"], "System prompt")
    #
    #     # Compact only Turn 1 when Turn 2 + Turn 3 fit within budget
    #     partial_hist = MessageHistory("System")
    #     partial_hist.add_user("Turn 1 " + ("A" * 40))
    #     partial_hist.add_assistant(content="Reply 1")
    #     partial_hist.add_user("Turn 2")
    #     partial_hist.add_assistant(content="Reply 2")
    #     partial_hist.add_user("Turn 3")
    #     partial_hist.add_assistant(content="Reply 3")
    #     partial_removed = partial_hist.compact_oldest_turns(max_total_chars=45)
    #     self.assertEqual(partial_removed, 2)
    #     self.assertEqual(
    #         partial_hist.to_list(),
    #         [
    #             {"role": "system", "content": "System"},
    #             {"role": "user", "content": "Turn 2"},
    #             {"role": "assistant", "content": "Reply 2"},
    #             {"role": "user", "content": "Turn 3"},
    #             {"role": "assistant", "content": "Reply 3"},
    #         ],
    #     )
    #
    #     # Compact oldest turns so total chars <= 300; must drop Turn 1 + Turn 2 together,
    #     # never leaving orphaned tool messages, and insert summary at start of compacted range.
    #     removed = hist.compact_oldest_turns(
    #         max_total_chars=300,
    #         summary_text="Summary: read a.py and b.py.",
    #     )
    #     self.assertEqual(removed, 8)
    #     compacted = hist.to_list()
    #     self.assertEqual(
    #         compacted,
    #         [
    #             {"role": "system", "content": "System prompt"},
    #             {"role": "user", "content": "Summary: read a.py and b.py."},
    #             {"role": "user", "content": "Turn 3 request"},
    #             {"role": "assistant", "content": "Turn 3 done."},
    #         ],
    #     )
    #     self.assertLessEqual(hist.char_count(), 300)
    #     self.assertEqual(hist.pending_tool_call_ids, [])


if __name__ == "__main__":
    unittest.main()
