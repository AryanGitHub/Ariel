"""Standalone manager for text-only OpenAI Chat Completions `messages` arrays.

Typical lifecycle:
    history = MessageHistory("You are concise.")
    history.add_user("What's the weather in NYC?")
    history.add_assistant(tool_calls=[{"id": "c1", "function": {"name": "weather", "arguments": {"city": "NYC"}}}])
    history.add_tool("c1", "72F sunny")
    history.add_assistant(content="It is 72F and sunny in NYC.")
    messages = history.to_list()

Resulting `messages` list produced by `history.to_list()`:
    [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "What's the weather in NYC?"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "weather", "arguments": '{"city": "NYC"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "72F sunny"},
        {"role": "assistant", "content": "It is 72F and sunny in NYC."},
    ]
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import json
from typing import Any, Literal


_VALID_SYSTEM_ROLES = ("system", "developer")


class MessageValidationError(ValueError):
    """Raised when a message or state transition violates OpenAI message invariants."""


# ---------------------------------------------------------------------------
# MessageHistory
# ---------------------------------------------------------------------------


class MessageHistory:
    """Manages, validates, and serializes text-only OpenAI `messages`."""

    # --- Initialization & static prefix ---

    def __init__(
        self,
        system_prompt: str | None = None,  # Optional starting instruction kept at index 0
        system_role: Literal["system", "developer"] = "system",  # Role used for that index-0 prompt
    ) -> None:
        """Create a new conversation history with an optional prefix at index 0.

        What it does:
        1. Initializes `self._messages` as an empty list.
        2. Validates `system_role` is `"system"` or `"developer"`.
        3. If `system_prompt` is given, stores it at index `0` via `set_system_prompt()`.

        Args:
            system_prompt: Opening instructions for the model (kept at index `0`),
                or `None` to start empty.
            system_role: Role used for that index-`0` prompt — either `"system"`
                (default) or `"developer"` (for newer OpenAI models).

        Raises:
            MessageValidationError: If `system_role` is not `"system"` or `"developer"`,
                or if `system_prompt` is provided and fails validation.

        Example:
            ```python
            history = MessageHistory("You are concise.")
            # history._messages == [{"role": "system", "content": "You are concise."}]
            ```
        """
        self._messages: list[dict[str, Any]] = []
        if system_role not in _VALID_SYSTEM_ROLES:
            raise MessageValidationError(
                f"Invalid system_role {system_role!r}; expected one of {_VALID_SYSTEM_ROLES}."
            )
        if system_prompt is not None:
            self.set_system_prompt(system_prompt, role=system_role)

    def set_system_prompt(
        self,
        prompt: str,  # Non-empty system/developer instruction text
        role: Literal["system", "developer"] = "system",  # Role stored at index 0
    ) -> dict[str, Any]:
        """Set or replace the static system/developer prompt at index 0.

        Why it exists:
            System instructions tell the AI how to behave and must stay at the very
            start of the chat (index 0). This lets you set or swap those rules
            anytime without erasing the rest of the conversation.

        What it does:
        1. Validates `role` (`"system"` or `"developer"`) and checks `prompt` is non-empty.
        2. If index `0` is already a system/developer message, overwrites it in place.
        3. Otherwise inserts the prompt at index `0` without disturbing later turns.
        4. Returns a deep copy of the stored prefix dict.

        Args:
            prompt: The new non-empty system/developer instruction text.
            role: Role stored at index `0` — either `"system"` (default) or `"developer"`.

        Returns:
            A deep copy of the stored prefix dict.

        Raises:
            MessageValidationError: If `role` is not `"system"` or `"developer"`, or if
                `prompt` is not a non-empty string.

        Example:
            ```python
            history.set_system_prompt("Be brief.", role="developer")
            # Returns: {"role": "developer", "content": "Be brief."}
            ```
        """
        if role not in _VALID_SYSTEM_ROLES:
            raise MessageValidationError(
                f"Invalid system role {role!r}; expected one of {_VALID_SYSTEM_ROLES}."
            )
        if not isinstance(prompt, str) or not prompt.strip():
            raise MessageValidationError("System prompt must be a non-empty string.")

        msg: dict[str, Any] = {"role": role, "content": prompt}
        if self._messages and self._messages[0].get("role") in _VALID_SYSTEM_ROLES:
            self._messages[0] = msg
        else:
            self._messages.insert(0, msg)
        return copy.deepcopy(msg)

    # --- Ordering & pending tool-call state ---

    @property
    def pending_tool_call_ids(self) -> list[str]:
        """List tool call IDs from the latest assistant turn that still need a `tool` reply.

        Why it exists:
            OpenAI rejects a request if a user or assistant message comes after a
            tool request that hasn't been answered yet. Checking this tells us which
            tool calls are still waiting for a result.

        What it does:
        1. Starts at the end of `self._messages` and walks backwards over any `role: "tool"`
           messages, recording their `tool_call_id`s in `answered_ids`.
        2. Stops at the message right before those `tool` messages (`self._messages[idx]`).
        3. If that message is not an `"assistant"` message with a `tool_calls` list, returns `[]`.
        4. Loops through those `tool_calls` and returns every `id` not yet in `answered_ids`.

        Returns:
            Tool call IDs from the latest assistant turn that do not have a matching
            `tool` reply yet (property; takes no arguments and reads `self._messages`
            directly).

        Examples:
            ```python
            # 1. Assistant requested two tools, none answered yet:
            _messages = [
                {"role": "user", "content": "Check weather and time"},
                {"role": "assistant", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "weather", "arguments": "{}"}},
                    {"id": "c2", "type": "function", "function": {"name": "time", "arguments": "{}"}},
                ]},
            ]
            # -> ["c1", "c2"]

            # 2. One tool answered (`c1`), one still waiting (`c2`):
            _messages = [..., assistant(c1, c2), {"role": "tool", "tool_call_id": "c1", "content": "72F"}]
            # -> ["c2"]

            # 3. Both tools answered:
            _messages = [..., assistant(c1, c2), tool(c1), tool(c2)]
            # -> []

            # 4. Latest message is a user prompt or plain text assistant reply (no `tool_calls`):
            _messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
            # -> []
            ```
        """
        if not self._messages:
            return []

        # Step 1: Collect tool_call_ids from all trailing `tool` replies at the end of history.
        answered_ids: set[str] = set()
        idx = len(self._messages) - 1
        while idx >= 0 and self._messages[idx].get("role") == "tool":
            tc_id = self._messages[idx].get("tool_call_id")
            if isinstance(tc_id, str):
                answered_ids.add(tc_id)
            idx -= 1

        # Step 2: After skipping trailing `tool` messages, `idx` should point to the
        # `"assistant"` message that requested them. If history had no non-tool message (`idx < 0`)
        # or the message before them is `user`/`system`, nothing is pending.
        if idx < 0 or self._messages[idx].get("role") != "assistant":
            return []

        # Step 3: Read `tool_calls` safely — a normal text assistant reply has no `"tool_calls"` key,
        # so `.get("tool_calls")` returns `None` instead of raising KeyError.
        tool_calls = self._messages[idx].get("tool_calls")
        if not isinstance(tool_calls, list):
            return []

        # Step 4: Keep only tool call IDs that do not have a matching `tool` reply yet.
        pending: list[str] = []
        for tc in tool_calls:
            if not isinstance(tc, Mapping):
                continue
            tc_id = tc.get("id")
            if isinstance(tc_id, str) and tc_id not in answered_ids:
                pending.append(tc_id)
        return pending

    def _ensure_no_pending_tool_calls(
        self,
        next_role: str,  # Role name we are trying to append (e.g. "user" or "assistant")
    ) -> None:
        """Block adding a `user` or `assistant` message if tool calls are still unanswered.

        Why it exists:
            Catches out-of-order turns right away (before an API call fails) and
            keeps both `add_user()` and `add_assistant()` from repeating the same guard.

        What it does:
        1. Reads `self.pending_tool_call_ids`.
        2. Raises `MessageValidationError` if any tool call ID is still waiting for a `tool` reply.

        Args:
            next_role: Label of the message role being added (e.g. `"user"` or
                `"assistant"`), used only to make the error clear.

        Raises:
            MessageValidationError: If any tool call ID is still waiting for a `tool` reply.

        Example:
            ```python
            # Raises MessageValidationError if assistant requested "c1" and add_user() is called next.
            ```
        """
        pending = self.pending_tool_call_ids
        if pending:
            raise MessageValidationError(
                f"Cannot append '{next_role}' message while tool calls are pending responses: {pending}."
            )

    # --- Role-specific append methods ---

    def add_user(
        self,
        content: str,  # The user's message text (must be non-empty)
        *,  # Arguments below must be passed by keyword name
        metadata: str | None = None,  # Optional dynamic context prepended above `content`
        name: str | None = None,  # Optional speaker name (used in multi-user chats)
    ) -> dict[str, Any]:
        """Append a text `user` message to the conversation.

        What it does:
        1. Verifies no assistant tool calls are waiting for responses.
        2. Checks `content` (and `name`, if given) is a non-empty string.
        3. If non-empty `metadata` is given, prepends it above `content` (`"<metadata>\\n\\n<content>"`).
        4. Appends the message dict (including `"name"` only if given) and returns a copy.

        Args:
            content: Main non-empty text from the user.
            metadata: Optional per-turn runtime info (like CWD or time) kept out of
                the system prompt and prepended above `content`.
            name: Optional user identifier (used in multi-user chats); omitted from the
                stored dict if `None`.

        Returns:
            A deep copy of the appended `user` message dict.

        Raises:
            MessageValidationError: If tool calls are pending responses, `content` is not
                a non-empty string, `metadata` is not a string when provided, or `name` is
                not a non-empty string when provided.

        Example:
            ```python
            history.add_user("Run tests", metadata="CWD: /app")
            # Returns: {"role": "user", "content": "CWD: /app\\n\\nRun tests"}
            ```
        """
        self._ensure_no_pending_tool_calls("user")

        if not isinstance(content, str) or not content.strip():
            raise MessageValidationError("User content must be a non-empty string.")
        if metadata is not None and not isinstance(metadata, str):
            raise MessageValidationError(f"Metadata must be a string, got {type(metadata).__name__}.")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise MessageValidationError("User 'name' must be a non-empty string when provided.")

        text = content
        if metadata and metadata.strip():
            text = f"{metadata}\n\n{content}"

        msg: dict[str, Any] = {"role": "user", "content": text}
        if name is not None:
            msg["name"] = name

        self._messages.append(msg)
        return copy.deepcopy(msg)

    def add_assistant(
        self,
        message: Any = None,  # Full LLM message object/dict (e.g. resp.choices[0].message)
        *,  # Keyword-only separator for the manual fields below
        content: str | None = None,  # Plain assistant text reply (alternative to `message`)
        tool_calls: list[dict[str, Any]] | None = None,  # Tools the assistant wants called next
        refusal: str | None = None,  # Safety/policy refusal text if the model declined
        name: str | None = None,  # Optional speaker name (used in multi-agent chats)
    ) -> dict[str, Any]:
        """Append an `assistant` reply from an LLM response or explicit keyword arguments.

        Why it exists:
            Model replies can arrive in different shapes (a full SDK response, a dict,
            or manual fields) and may carry text, tool requests, or a refusal. This
            gives callers one safe way to turn any of those into a valid OpenAI message.

        What it does:
        1. Verifies no prior tool calls are still unanswered.
        2. Reads fields from either `message` (dict, `.model_dump()`, or object attributes)
           or explicit kwargs (`content`, `tool_calls`, `refusal`, `name`) — never both.
        3. Normalizes every tool call via `_normalize_tool_calls` and rejects duplicate IDs.
        4. Requires at least one of `content`, `tool_calls`, or `refusal` to be non-empty.
        5. Appends the cleaned dict and returns a deep copy.

        Note:
            Supports two mutually exclusive calling styles:
            - Style 1 (`message`): Pass a full assistant message from an API response
              (dict, object with `.model_dump()`, or object with attributes like
              `.content`/`.tool_calls`).
            - Style 2 (`content` / `tool_calls` / `refusal` / `name`): Pass individual
              fields by keyword when constructing a message manually. Cannot be combined
              with `message`.

        Args:
            message: Full assistant message object or dict (e.g. `resp.choices[0].message`)
                used in Style 1.
            content: Plain assistant text reply (Style 2 alternative to `message`).
            tool_calls: Tools the assistant wants called next.
            refusal: Safety/policy refusal text if the model declined.
            name: Optional speaker name (used in multi-agent chats).

        Returns:
            A deep copy of the cleaned `assistant` message dict.

        Raises:
            MessageValidationError: If prior tool calls are pending responses, both
                `message` and keyword fields are passed, any field fails type or
                tool-call validation, or all of `content`, `tool_calls`, and `refusal`
                are empty.

        Example:
            ```python
            history.add_assistant(content="Done.")
            history.add_assistant(resp.choices[0].message)
            history.add_assistant(tool_calls=[{"id": "c1", "function": {"name": "ls", "arguments": {}}}])
            ```
        """
        self._ensure_no_pending_tool_calls("assistant")

        if message is not None:
            if any(arg is not None for arg in (content, tool_calls, refusal, name)):
                raise MessageValidationError(
                    "Pass either 'message' or explicit keyword arguments, not both."
                )
            content, tool_calls, refusal, name = _extract_assistant_fields(message)

        if content is not None and not isinstance(content, str):
            raise MessageValidationError(
                f"Assistant content must be a string or None, got {type(content).__name__}."
            )
        if refusal is not None and not isinstance(refusal, str):
            raise MessageValidationError(
                f"Assistant refusal must be a string or None, got {type(refusal).__name__}."
            )
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise MessageValidationError("Assistant 'name' must be a non-empty string when provided.")

        normalized_tool_calls = _normalize_tool_calls(tool_calls) if tool_calls is not None else []
        has_content = isinstance(content, str) and bool(content.strip())
        has_tool_calls = len(normalized_tool_calls) > 0
        has_refusal = isinstance(refusal, str) and bool(refusal.strip())

        if not (has_content or has_tool_calls or has_refusal):
            raise MessageValidationError(
                "Assistant message must have non-empty 'content', 'tool_calls', or 'refusal'."
            )

        msg: dict[str, Any] = {"role": "assistant"}
        if content is not None and (has_content or not (has_tool_calls or has_refusal)):
            msg["content"] = content
        if normalized_tool_calls:
            msg["tool_calls"] = normalized_tool_calls
        if refusal is not None and has_refusal:
            msg["refusal"] = refusal
        if name is not None:
            msg["name"] = name

        self._messages.append(msg)
        return copy.deepcopy(msg)

    def add_tool(
        self,
        tool_call_id: str,  # ID of the assistant tool call being answered (e.g. "call_1")
        content: str,  # Output text returned by running that tool
    ) -> dict[str, Any]:
        """Append one `tool` output message matching a pending tool call ID.

        Why it exists:
            When the AI asks to run a tool, you must send the result back linked to
            that request's ID. This adds the tool's output and makes sure the ID
            actually matches an unanswered tool call.

        What it does:
        1. Checks `tool_call_id` is a non-empty string.
        2. Verifies `tool_call_id` is currently in `self.pending_tool_call_ids`
           (rejects orphaned or duplicate tool replies).
        3. Appends `{"role": "tool", "tool_call_id": ..., "content": str(content)}` and returns a copy.

        Args:
            tool_call_id: ID of the assistant tool call being answered (e.g. `"call_1"`);
                must match one ID in `self.pending_tool_call_ids`.
            content: Tool result to send back to the LLM (converted via `str(content)`).

        Returns:
            A deep copy of the appended `tool` message dict.

        Raises:
            MessageValidationError: If `tool_call_id` is empty/non-string, no tool calls
                are pending, or `tool_call_id` does not match any pending tool call.

        Example:
            ```python
            history.add_tool("call_1", "72F sunny")
            # Returns: {"role": "tool", "tool_call_id": "call_1", "content": "72F sunny"}
            ```
        """
        if not isinstance(tool_call_id, str) or not tool_call_id.strip():
            raise MessageValidationError("tool_call_id must be a non-empty string.")

        pending = self.pending_tool_call_ids
        if not pending:
            raise MessageValidationError("Cannot add tool message when no tool calls are pending.")
        if tool_call_id not in pending:
            raise MessageValidationError(
                f"Tool call ID '{tool_call_id}' does not match any pending tool call: {pending}."
            )

        msg: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": str(content),
        }
        self._messages.append(msg)
        return copy.deepcopy(msg)

    def add_tool_batch(
        self,
        results: Sequence[tuple[str, str]] | dict[str, str],  # Multiple (tool_call_id, output) answers
    ) -> list[dict[str, Any]]:
        """Append multiple `tool` outputs together atomically (all succeed or none are added).

        Why it exists:
            The AI can ask to run several tools at once. If you added their answers one
            by one and the second one failed, history would be left half-updated — this
            adds all of them together or rolls everything back on error.

        What it does:
        1. Accepts either a `dict` (`{id: output}`) or a sequence of `(id, output)` pairs.
        2. Appends each entry via `add_tool()`.
        3. If any entry fails validation, rolls back the whole batch so state stays clean.

        Args:
            results: Either a mapping `{"call_1": "res1", ...}` or a list/tuple of
                `("call_1", "res1")` pairs for answering parallel tool calls together.

        Returns:
            List of deep-copied `tool` message dicts appended in order.

        Raises:
            MessageValidationError: If `results` is not a valid mapping or sequence of
                2-item `(tool_call_id, content)` pairs, or if any entry fails `add_tool()`.

        Example:
            ```python
            history.add_tool_batch({"call_1": "72F", "call_2": "12:00 UTC"})
            history.add_tool_batch([("call_1", "72F"), ("call_2", "12:00 UTC")])
            ```
        """
        if isinstance(results, Mapping):
            pairs = list(results.items())
        elif isinstance(results, Sequence) and not isinstance(results, (str, bytes)):
            pairs = []
            for item in results:
                if (
                    isinstance(item, (str, bytes))
                    or not isinstance(item, Sequence)
                    or len(item) != 2
                ):
                    raise MessageValidationError(
                        "Each item in 'results' sequence must be a (tool_call_id, content) pair."
                    )
                pairs.append((item[0], item[1]))
        else:
            raise MessageValidationError(
                "'results' must be a dict/mapping or a sequence of (tool_call_id, content) tuples."
            )

        snapshot_len = len(self._messages)
        added: list[dict[str, Any]] = []
        try:
            for tc_id, result_content in pairs:
                added.append(self.add_tool(tc_id, result_content))
        except Exception:
            del self._messages[snapshot_len:]
            raise
        return added

    # --- Inspection & serialization ---

    def to_list(self) -> list[dict[str, Any]]:
        """Export the conversation as a deep-copied list of OpenAI message dicts.

        Why it exists:
            The LLM API expects a plain Python list of dicts, not a `MessageHistory`
            object. Returning a deep copy lets callers use or inspect the list without
            accidentally changing what `MessageHistory` stores inside.

        What it does:
        1. Deep-copies `self._messages` so caller edits cannot corrupt internal state.
        2. Returns a list ready for `client.chat.completions.create(messages=...)`.

        Returns:
            A deep copy of `self._messages` ready for OpenAI Chat Completions (takes
            no arguments).

        Example:
            ```python
            payload = history.to_list()
            # [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
            ```
        """
        return copy.deepcopy(self._messages)

    def __len__(self) -> int:
        """Return the number of stored messages (including index 0 if present).

        Returns:
            Count of messages currently stored in `self._messages` (invoked
            automatically by Python's `len(history)`; takes no arguments).

        Example:
            ```python
            len(history)  # -> 3
            ```
        """
        return len(self._messages)

    def reset(
        self,
        *,  # Arguments below must be passed by keyword name
        keep_system: bool = True,  # Keep index 0 system/developer prompt if present
    ) -> None:
        """Clear conversation turns while optionally keeping the static prefix at index 0.

        What it does:
        1. If `keep_system=True` and index `0` is `"system"` or `"developer"`, keeps only index `0`.
        2. Otherwise clears every message from `self._messages`.

        Args:
            keep_system: `True` clears only conversation turns (preserving the
                system/developer prompt at index `0` if present); `False` wipes
                everything to `[]`.

        Example:
            ```python
            history.reset(keep_system=True)   # keeps [system_msg]
            history.reset(keep_system=False)  # clears to []
            ```
        """
        if keep_system and self._messages and self._messages[0].get("role") in _VALID_SYSTEM_ROLES:
            self._messages = [self._messages[0]]
        else:
            self._messages.clear()

    def rollback_to(
        self,
        length: int,  # Prior `len(history)` checkpoint to truncate back to
    ) -> None:
        """Trim any messages added after `length`, restoring an earlier state.

        Why it exists:
            Agent loops record `len(history)` before starting a multi-step turn so
            that if a tool call or follow-up LLM request fails halfway through, only
            the incomplete turn is erased while earlier history stays intact.

        What it does:
        1. Checks `length` is a non-negative integer within `0..len(self._messages)`.
        2. Deletes everything from `length` onwards (`del self._messages[length:]`),
           keeping all earlier messages and valid prefix invariants intact.

        Args:
            length: Target message count to roll back to (must be between `0` and
                `len(self)` inclusive).

        Raises:
            MessageValidationError: If `length` is not an integer (or is a `bool`)
                or falls outside `0..len(self)`.

        Example:
            ```python
            checkpoint = len(history)
            history.add_user("Try this")
            history.rollback_to(checkpoint)  # removes "Try this", keeps prior turns
            ```
        """
        if isinstance(length, bool) or not isinstance(length, int):
            raise MessageValidationError(
                f"Rollback length must be an integer, got {type(length).__name__}."
            )
        if length < 0 or length > len(self._messages):
            raise MessageValidationError(
                f"Rollback length {length} is out of bounds for history of length {len(self._messages)}."
            )
        del self._messages[length:]

    def to_json(
        self,
        *,  # Arguments below must be passed by keyword name
        indent: int | None = 2,  # Indentation spaces (`None` for compact single-line JSON)
    ) -> str:
        """Serialize the stored messages list to a JSON string.

        What it does:
        1. Encodes `self._messages` with `json.dumps(..., indent=indent)`.
        2. Returns the JSON array string for saving to disk, DB, or logs.

        Args:
            indent: Number of spaces to pretty-print JSON (`2` by default, or `None`
                for compact single-line JSON).

        Returns:
            JSON array string representing all stored messages.

        Example:
            ```python
            raw = history.to_json(indent=2)
            ```
        """
        return json.dumps(self._messages, indent=indent)

    @classmethod
    def from_json(
        cls,
        raw: str,  # JSON string containing a serialized list of OpenAI message objects
    ) -> MessageHistory:
        """Rebuild a `MessageHistory` from JSON while validating every message invariant.

        Why it exists:
            Loads a saved conversation back from JSON. Instead of trusting the raw
            file blindly, it replays every message through the normal validation checks
            so a broken or hand-edited file fails right away.

        What it does:
        1. Parses `raw` and checks that it is a JSON array (`list`) of message objects (`dict`).
        2. Replays each message in order through `set_system_prompt()`, `add_user()`,
           `add_assistant()`, or `add_tool()`.
        3. Raises `MessageValidationError` if JSON is invalid, a system message appears after
           index `0`, or any tool-call ordering invariant is broken.

        Note:
            This is a `@classmethod` on `MessageHistory` (`cls` is passed automatically).

        Args:
            raw: Non-empty JSON array string containing a serialized list of OpenAI
                message objects (typically produced earlier by `to_json()`).

        Returns:
            A validated `MessageHistory` instance restored from `raw`.

        Raises:
            MessageValidationError: If `raw` is empty/non-string, invalid JSON, not
                a list of dicts, places a system message after index `0`, has invalid
                tool fields/content, uses an unsupported role, or violates message
                ordering invariants.

        Example:
            ```python
            raw = history.to_json()
            restored = MessageHistory.from_json(raw)
            ```
        """
        if not isinstance(raw, str) or not raw.strip():
            raise MessageValidationError("JSON input must be a non-empty string.")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as err:
            raise MessageValidationError(f"Invalid JSON for MessageHistory: {err}") from err

        if not isinstance(parsed, list):
            raise MessageValidationError(
                f"Expected a JSON array of messages, got {type(parsed).__name__}."
            )

        history = cls()
        for idx, item in enumerate(parsed):
            if not isinstance(item, dict):
                raise MessageValidationError(
                    f"Message at index {idx} must be a JSON object, got {type(item).__name__}."
                )

            role = item.get("role")
            if role in _VALID_SYSTEM_ROLES:
                if idx != 0:
                    raise MessageValidationError(
                        f"Role '{role}' is only allowed at index 0, found at index {idx}."
                    )
                history.set_system_prompt(item.get("content"), role=role)
            elif role == "user":
                history.add_user(item.get("content"), name=item.get("name"))
            elif role == "assistant":
                history.add_assistant(item)
            elif role == "tool":
                if "tool_call_id" not in item or "content" not in item:
                    raise MessageValidationError(
                        f"Tool message at index {idx} must include 'tool_call_id' and 'content'."
                    )
                if not isinstance(item["content"], str):
                    raise MessageValidationError(
                        f"Tool message content at index {idx} must be a string."
                    )
                history.add_tool(item["tool_call_id"], item["content"])
            else:
                raise MessageValidationError(f"Unsupported role {role!r} at index {idx}.")

        return history


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _read_attr_or_key(
    obj: Any,  # Input object or dictionary to read a field from
    key: str,  # Field/attribute name to look up
    default: Any = None,  # Fallback value returned if `key` is missing
) -> Any:
    """Read `key` from `obj` regardless of whether `obj` is a dict or an object.

    Why it exists:
        Different AI libraries return tool calls either as dicts (`tc["id"]`) or as
        objects (`tc.id`). This helper lets the rest of the code read fields without
        repeating `isinstance(..., dict)` checks everywhere.

    What it does:
    1. If `obj` is a mapping (`dict`), returns `obj.get(key, default)`.
    2. Otherwise reads the attribute via `getattr(obj, key, default)`.

    Used in:
        `_normalize_tool_call()` — reads `id`, `type`, `function`, `name`, and `arguments`.

    Args:
        obj: Any dict (`Mapping`) or Python object (e.g. an OpenAI SDK model).
        key: Name of the key or attribute you want to read.
        default: Fallback value returned when `key` does not exist on `obj`.

    Returns:
        The value found for `key` on `obj`, or `default` if missing.

    Example:
        ```python
        _read_attr_or_key({"id": "c1"}, "id")              # -> "c1"
        _read_attr_or_key(SimpleNamespace(id="c1"), "id")  # -> "c1"
        ```
    """
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _normalize_tool_call(
    raw_tool_call: Any,  # One tool call object or dict returned by the LLM (or caller)
) -> dict[str, Any]:
    """Validate and convert one LLM tool call into a standard OpenAI dict.

    Why it exists:
        Tool calls from SDKs or callers arrive in slightly different formats (missing
        `"type"`, an object instead of a dict, or a dict for `arguments`). OpenAI
        requires one strict dict shape with string JSON `arguments`, so this cleans one entry.

    What it does:
    Checks and normalizes each field point by point:
    1. Input shape: Accepts either an SDK object (`.id`, `.function`) or a `dict`.
    2. `id`: Must be a non-empty string (used later to match `role: "tool"` replies).
    3. `type`: Defaults `None`/missing to `"function"`; rejects any other value.
    4. `function.name`: Must be a non-empty string.
    5. `function.arguments`: Always stored as a JSON string:
       - `None` -> `"{}"`
       - `dict` -> serialized via `json.dumps(...)`
       - `str`  -> kept as-is (even if malformed JSON, so the turn can still be recorded)

    Used in:
        `_normalize_tool_calls()` — normalizes each entry inside the `tool_calls` loop.

    Args:
        raw_tool_call: A single tool call entry from an assistant message — either a
            `dict` or an SDK object with `.id`, `.type`, and `.function` (`.name`,
            `.arguments`).

    Returns:
        Normalized OpenAI tool call dict with `"id"`, `"type": "function"`, and
        `"function": {"name": ..., "arguments": ...}`.

    Raises:
        MessageValidationError: If the entry is `None`, missing a non-empty `id`,
            uses an unsupported `type`, misses `function` or `function.name`, or has
            invalid/non-JSON-serializable `arguments`.

    Example:
        ```python
        # Input:  {"id": "call_1", "function": {"name": "get_weather", "arguments": {"city": "NYC"}}}
        # Output: {
        #     "id": "call_1",
        #     "type": "function",
        #     "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
        # }
        ```
    """
    if raw_tool_call is None:
        raise MessageValidationError("Tool call entry cannot be None.")

    # Every tool call needs a unique string ID so later `role: "tool"` replies can match it.
    tc_id = _read_attr_or_key(raw_tool_call, "id")
    if not isinstance(tc_id, str) or not tc_id.strip():
        raise MessageValidationError("Each tool call must have a non-empty string 'id'.")

    # Default omitted `type` to "function" and reject unsupported tool call types.
    tc_type = _read_attr_or_key(raw_tool_call, "type")
    if tc_type is None:
        tc_type = "function"
    elif tc_type != "function":
        raise MessageValidationError(f"Unsupported tool call type {tc_type!r}; expected 'function'.")

    # Validate the nested `function` object/dict and its tool name.
    fn = _read_attr_or_key(raw_tool_call, "function")
    if fn is None:
        raise MessageValidationError(f"Tool call '{tc_id}' is missing 'function'.")

    fn_name = _read_attr_or_key(fn, "name")
    if not isinstance(fn_name, str) or not fn_name.strip():
        raise MessageValidationError(f"Tool call '{tc_id}' must have a non-empty function 'name'.")

    # OpenAI expects `function.arguments` to be a JSON string, not a Python dict or None.
    raw_args = _read_attr_or_key(fn, "arguments")
    if raw_args is None:
        args_str = "{}"
    elif isinstance(raw_args, dict):
        try:
            args_str = json.dumps(raw_args)
        except (TypeError, ValueError) as err:
            raise MessageValidationError(
                f"Tool call '{tc_id}' arguments dictionary is not JSON-serializable: {err}"
            ) from err
    elif isinstance(raw_args, str):
        # Keep raw string arguments as-is (even if malformed JSON) so history can still record them.
        args_str = raw_args
    else:
        raise MessageValidationError(
            f"Tool call '{tc_id}' arguments must be a JSON string or dict, got {type(raw_args).__name__}."
        )

    return {
        "id": tc_id,
        "type": "function",
        "function": {
            "name": fn_name,
            "arguments": args_str,
        },
    }


def _extract_assistant_fields(
    message: Any,  # Full assistant message (dict, `.model_dump()` object, or attribute object)
) -> tuple[Any, Any, Any, Any]:
    """Read `(content, tool_calls, refusal, name)` from an assistant message object or dict.

    Why it exists:
        Callers can pass `add_assistant()` a plain dict, a Pydantic object with
        `.model_dump()`, or an object with attributes. Moving that unpacking logic
        here keeps `add_assistant()` shorter and easier to read.

    What it does:
    1. Converts `message` to a mapping via `dict`, `.model_dump(exclude_none=True)`, or attributes.
    2. Verifies `"role"` (if present) equals `"assistant"`.
    3. Returns `(content, tool_calls, refusal, name)`.

    Used in:
        `MessageHistory.add_assistant()` — runs when `message` is passed instead of keyword args.

    Args:
        message: Raw assistant message from an API response or serialized history
            (dict, `.model_dump()` object, or attribute object).

    Returns:
        4-tuple `(content, tool_calls, refusal, name)` extracted from `message`.

    Raises:
        MessageValidationError: If `message.model_dump()` does not return a mapping,
            or if `"role"` is present and does not equal `"assistant"`.

    Example:
        ```python
        _extract_assistant_fields({"role": "assistant", "content": "Hi"})
        # -> ("Hi", None, None, None)
        ```
    """
    if isinstance(message, Mapping):
        data: Mapping[str, Any] = message
    elif callable(getattr(message, "model_dump", None)):
        dumped = message.model_dump(exclude_none=True)
        if not isinstance(dumped, Mapping):
            raise MessageValidationError("message.model_dump() must return a mapping.")
        data = dumped
    else:
        data = {
            "role": getattr(message, "role", None),
            "content": getattr(message, "content", None),
            "tool_calls": getattr(message, "tool_calls", None),
            "refusal": getattr(message, "refusal", None),
            "name": getattr(message, "name", None),
        }

    raw_role = data.get("role")
    if raw_role is not None and raw_role != "assistant":
        raise MessageValidationError(
            f"Expected assistant role in 'message', got {raw_role!r}."
        )

    return (
        data.get("content"),
        data.get("tool_calls"),
        data.get("refusal"),
        data.get("name"),
    )


def _normalize_tool_calls(
    tool_calls: Any,  # Sequence of raw tool calls from an assistant message
) -> list[dict[str, Any]]:
    """Validate and normalize a sequence of tool calls while rejecting duplicate IDs.

    Why it exists:
        Keeps list-level tool checks (making sure it is a real list, cleaning each
        item, and blocking duplicate call IDs) in one place so `add_assistant()`
        stays focused on building the message.

    What it does:
    1. Verifies `tool_calls` is a sequence (and not a `str` or `bytes`).
    2. Normalizes each entry via `_normalize_tool_call()`.
    3. Raises `MessageValidationError` if two tool calls share the same `"id"`.

    Used in:
        `MessageHistory.add_assistant()` — runs when `tool_calls` is not `None`.

    Args:
        tool_calls: List/sequence of raw tool call dicts or SDK objects from an
            assistant message.

    Returns:
        List of normalized OpenAI tool call dicts.

    Raises:
        MessageValidationError: If `tool_calls` is not a sequence (or is `str`/`bytes`),
            any entry fails `_normalize_tool_call()`, or two tool calls share the
            same `"id"`.

    Example:
        ```python
        _normalize_tool_calls([{"id": "c1", "function": {"name": "ping", "arguments": {}}}])
        # -> [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}]
        ```
    """
    if isinstance(tool_calls, (str, bytes)) or not isinstance(tool_calls, Sequence):
        raise MessageValidationError("'tool_calls' must be a sequence of tool call items.")

    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for raw_tc in tool_calls:
        normalized_tc = _normalize_tool_call(raw_tc)
        tc_id = normalized_tc["id"]
        if tc_id in seen_ids:
            raise MessageValidationError(
                f"Duplicate tool call ID '{tc_id}' in assistant message."
            )
        seen_ids.add(tc_id)
        normalized.append(normalized_tc)
    return normalized


# ---------------------------------------------------------------------------
# Commented-out code (pruning, compaction & char counting — not currently required)
# ---------------------------------------------------------------------------

# --- MessageHistory methods (move back inside `MessageHistory` if re-enabled) ---

#     def char_count(self) -> int:
#         """Compute total character count across all stored messages.
#
#         What it does:
#         1. Runs `_message_char_count(msg)` on every message in `self._messages`.
#         2. Sums and returns the total character count.
#         """
#         # Arguments:
#         #   - None (sums text characters across all stored messages).
#         #
#         # Example:
#         #   total = history.char_count()  # -> e.g. 142
#         return sum(_message_char_count(msg) for msg in self._messages)
#
#     def prune_old_tool_outputs(
#         self,
#         *,  # Arguments below must be passed by keyword name
#         keep_recent_messages: int = 6,  # Number of newest messages at the end to leave untouched
#         max_tool_chars: int = 500,  # Older tool outputs longer than this get replaced
#         placeholder_template: str = "[Truncated tool output: {original_len} chars]",  # Replacement text
#     ) -> int:
#         """Shorten oversized `tool` outputs in older messages without removing any message slots.
#
#         What it does:
#         1. Validates `keep_recent_messages >= 0` and `max_tool_chars >= 0`.
#         2. Leaves index `0` and the last `keep_recent_messages` messages untouched.
#         3. For any older `role: "tool"` message longer than `max_tool_chars`, replaces its
#            `"content"` with `placeholder_template` (keeping `role` and `tool_call_id` intact).
#         4. Returns the number of truncated tool messages.
#         """
#         # Arguments:
#         #   - keep_recent_messages: How many messages at the tail of history are protected.
#         #   - max_tool_chars: Max character length allowed for older tool outputs before truncation.
#         #   - placeholder_template: Text inserted in place of truncated output; supports `{original_len}`.
#         #
#         # Example:
#         #   # Replace old tool outputs > 500 chars while keeping the last 6 messages untouched:
#         #   pruned = history.prune_old_tool_outputs(keep_recent_messages=6, max_tool_chars=500)
#         #   # Old tool content becomes: "[Truncated tool output: 1200 chars]"
#         if isinstance(keep_recent_messages, bool) or not isinstance(keep_recent_messages, int) or keep_recent_messages < 0:
#             raise MessageValidationError("keep_recent_messages must be a non-negative integer.")
#         if isinstance(max_tool_chars, bool) or not isinstance(max_tool_chars, int) or max_tool_chars < 0:
#             raise MessageValidationError("max_tool_chars must be a non-negative integer.")
#
#         cutoff = (
#             len(self._messages)
#             if keep_recent_messages == 0
#             else max(1, len(self._messages) - keep_recent_messages)
#         )
#
#         pruned = 0
#         for idx in range(1, cutoff):
#             msg = self._messages[idx]
#             if msg.get("role") != "tool":
#                 continue
#             content = msg.get("content")
#             if isinstance(content, str) and len(content) > max_tool_chars:
#                 msg["content"] = placeholder_template.format(original_len=len(content))
#                 pruned += 1
#         return pruned
#
#     def get_safe_turn_boundaries(self) -> list[int]:
#         """Find all indices where a new `user` turn begins (excluding index 0).
#
#         Why this exists:
#         1. Cutting history at a `user` index guarantees you never separate an `assistant`
#            `tool_calls` message from its following `tool` responses.
#         2. Index `0` is excluded so the static system/developer prefix is never dropped.
#         """
#         # Arguments:
#         #   - None (reads `self._messages` directly).
#         #
#         # Example:
#         #   # Messages: [system, user1, assistant1, tool1, user2, assistant2]
#         #   history.get_safe_turn_boundaries()  # -> [1, 4]
#         return [
#             idx
#             for idx, msg in enumerate(self._messages)
#             if idx > 0 and msg.get("role") == "user"
#         ]
#
#     def compact_oldest_turns(
#         self,
#         *,  # Arguments below must be passed by keyword name
#         max_total_chars: int,  # Target max total `char_count()` after dropping old turns
#         summary_text: str | None = None,  # Optional recap text inserted in place of dropped turns
#     ) -> int:
#         """Drop the oldest whole user turns when `char_count()` exceeds `max_total_chars`.
#
#         What it does:
#         1. If `self.char_count() <= max_total_chars`, does nothing and returns `0`.
#         2. Finds safe `user` split points via `get_safe_turn_boundaries()`; if fewer than
#            2 boundaries exist, keeps everything untouched and returns `0`.
#         3. Removes the smallest prefix of whole turns starting at `boundaries[0]` needed
#            to fit under `max_total_chars` (always keeping index `0` and the newest user turn).
#         4. If `summary_text` is provided, inserts one `{"role": "user", "content": summary_text}`
#            message at the start of the removed slice.
#         5. Returns how many original messages were removed.
#         """
#         # Arguments:
#         #   - max_total_chars: Character budget (`>= 0`) that triggers dropping old turns when exceeded.
#         #   - summary_text: Optional short summary inserted as a `user` message where old turns were cut.
#         #
#         # Example:
#         #   removed = history.compact_oldest_turns(
#         #       max_total_chars=2000,
#         #       summary_text="Earlier turns: inspected config.py.",
#         #   )
#         if isinstance(max_total_chars, bool) or not isinstance(max_total_chars, int) or max_total_chars < 0:
#             raise MessageValidationError("max_total_chars must be a non-negative integer.")
#         if summary_text is not None and (not isinstance(summary_text, str) or not summary_text.strip()):
#             raise MessageValidationError("summary_text must be a non-empty string when provided.")
#
#         if self.char_count() <= max_total_chars:
#             return 0
#
#         boundaries = self.get_safe_turn_boundaries()
#         if len(boundaries) < 2:
#             return 0
#
#         start_idx = boundaries[0]
#         summary_msgs = [{"role": "user", "content": summary_text}] if summary_text is not None else []
#
#         selected_end = boundaries[-1]
#         for end_idx in boundaries[1:]:
#             candidate = self._messages[:start_idx] + summary_msgs + self._messages[end_idx:]
#             if sum(_message_char_count(m) for m in candidate) <= max_total_chars:
#                 selected_end = end_idx
#                 break
#
#         removed_count = selected_end - start_idx
#         self._messages = self._messages[:start_idx] + summary_msgs + self._messages[selected_end:]
#         return removed_count


# --- Internal char-count helper ---

# def _message_char_count(
#     message: Mapping[str, Any],  # One OpenAI-style message dict (e.g. {"role": "user", "content": "Hi"})
# ) -> int:
#     """Count the text characters inside a single OpenAI message dict.
#
#     What it counts (payload text only):
#     1. `message["content"]` — if it is a string (`system`, `user`, `assistant`, or `tool` text).
#     2. `message["refusal"]` — if the assistant returned a refusal string.
#     3. `tool_calls[i]["function"]["name"]` and `["arguments"]` — for every tool call requested.
#
#     What it ignores:
#     - JSON syntax/key names (`"role"`, `"content"`, braces, quotes) and metadata (`"role"`,
#       `"name"`, `"tool_call_id"`, tool call `"id"`, `"type"`).
#     """
#     # Arguments:
#     #   - message: A single stored message dictionary whose text characters should be counted.
#     #
#     # Examples:
#     #   1. Plain user message (only `content` counts; `"role"` is ignored):
#     #      {"role": "user", "content": "Hello"}
#     #      -> 5  (len("Hello"))
#     #
#     #   2. Assistant requesting a tool call (`name` + `arguments` count):
#     #      {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
#     #        "function": {"name": "add", "arguments": '{"a": 1}'}}]}
#     #      -> 11  (len("add")=3 + len('{"a": 1}')=8)
#     #
#     #   3. Assistant with BOTH text `content` and `tool_calls`:
#     #      {"role": "assistant", "content": "Hi", "tool_calls": [
#     #        {"function": {"name": "ping", "arguments": "{}"}}]}
#     #      -> 8  (len("Hi")=2 + len("ping")=4 + len("{}")=2)
#     #
#     #   4. Assistant refusal message:
#     #      {"role": "assistant", "refusal": "Cannot help."}
#     #      -> 12  (len("Cannot help."))
#     #
#     #   5. Tool result message (`tool_call_id` is ignored; only `content` counts):
#     #      {"role": "tool", "tool_call_id": "c1", "content": "42"}
#     #      -> 2  (len("42"))
#     total = 0
#
#     # Step 1: Count direct text fields (`content` and `refusal`) when present.
#     for field in ("content", "refusal"):
#         value = message.get(field)
#         if isinstance(value, str):
#             total += len(value)
#
#     # Step 2: Count tool call function names and serialized JSON argument strings.
#     tool_calls = message.get("tool_calls")
#     if isinstance(tool_calls, list):
#         for tc in tool_calls:
#             fn = tc.get("function") if isinstance(tc, Mapping) else None
#             if isinstance(fn, Mapping):
#                 for key in ("name", "arguments"):
#                     val = fn.get(key)
#                     if isinstance(val, str):
#                         total += len(val)
#
#     return total
