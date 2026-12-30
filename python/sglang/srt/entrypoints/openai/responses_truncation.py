# SPDX-License-Identifier: Apache-2.0
"""Item-level prompt fitting for /v1/responses truncation."""

from __future__ import annotations

from typing import Any, Optional

PROTECTED_ROLES = frozenset({"system", "developer"})


class ResponsesContextLengthError(ValueError):
    """Oversized Responses input that the requested truncation strategy cannot admit."""


def truncation_strategy(value: Optional[str]) -> str:
    return "auto" if value == "auto" else "disabled"


def prompt_token_budget(
    *,
    max_req_len: Optional[int],
    max_req_input_len: Optional[int],
    max_output_tokens: Optional[int],
    num_reserved_tokens: int = 0,
) -> Optional[int]:
    if max_req_input_len is None:
        return None
    budget = max_req_input_len
    if max_output_tokens is not None and max_req_len is not None:
        budget = min(budget, max_req_len - num_reserved_tokens - max_output_tokens)
    return max(budget, 0)


def prompt_token_count(
    engine_prompt: Any,
    *,
    processed_prompt_ids: Any = None,
    processed_prompt: Any = None,
    tokenizer: Any = None,
) -> int:
    if isinstance(engine_prompt, list):
        return len(engine_prompt)
    if isinstance(processed_prompt_ids, list) and processed_prompt_ids:
        return len(processed_prompt_ids)
    text = engine_prompt if isinstance(engine_prompt, str) else processed_prompt
    if isinstance(text, str) and text and tokenizer is not None:
        return len(tokenizer.encode(text))
    return 0


def _chat_role(message: Any) -> Optional[str]:
    if isinstance(message, dict):
        role = message.get("role")
        return role if isinstance(role, str) else None
    return None


def first_droppable_chat_index(messages: list) -> Optional[int]:
    if len(messages) <= 1:
        return None
    last = len(messages) - 1
    for index, message in enumerate(messages):
        if index == last:
            return None
        if _chat_role(message) not in PROTECTED_ROLES:
            return index
    return None


def drop_oldest_chat_item(messages: list) -> bool:
    index = first_droppable_chat_index(messages)
    if index is None:
        return False
    del messages[index]
    while True:
        next_index = first_droppable_chat_index(messages)
        if next_index is None:
            break
        role = _chat_role(messages[next_index])
        if role != "tool":
            break
        del messages[next_index]
    return True


def _harmony_role(message: Any) -> Optional[str]:
    return message.author.role.value


def first_droppable_harmony_index(messages: list) -> Optional[int]:
    if len(messages) <= 1:
        return None
    last = len(messages) - 1
    for index, message in enumerate(messages):
        if index == last:
            return None
        if _harmony_role(message) not in PROTECTED_ROLES:
            return index
    return None


def drop_oldest_harmony_item(messages: list) -> bool:
    index = first_droppable_harmony_index(messages)
    if index is None:
        return False
    del messages[index]
    while True:
        next_index = first_droppable_harmony_index(messages)
        if next_index is None:
            break
        if _harmony_role(messages[next_index]) != "tool":
            break
        del messages[next_index]
    return True


def _input_item_role(item: Any) -> Optional[str]:
    if not isinstance(item, dict):
        return None
    item_type = item.get("type")
    if item_type not in (None, "message"):
        return None
    role = item.get("role")
    return role if isinstance(role, str) else None


def _is_tool_output_item(item: Any) -> bool:
    return isinstance(item, dict) and item.get("type") in (
        "function_call_output",
        "custom_tool_call_output",
    )


def first_droppable_input_index(items: list) -> Optional[int]:
    if len(items) <= 1:
        return None
    last = len(items) - 1
    for index, item in enumerate(items):
        if index == last:
            return None
        if _input_item_role(item) not in PROTECTED_ROLES:
            return index
    return None


def drop_oldest_input_item(items: list) -> bool:
    index = first_droppable_input_index(items)
    if index is None:
        return False
    del items[index]
    while True:
        next_index = first_droppable_input_index(items)
        if next_index is None:
            break
        if not _is_tool_output_item(items[next_index]):
            break
        del items[next_index]
    return True


def context_length_error(
    *,
    prompt_tokens: int,
    budget: int,
    max_req_len: Optional[int],
    strategy: str,
    dropped: bool,
) -> ResponsesContextLengthError:
    limit = max_req_len if max_req_len is not None else budget
    if strategy == "auto" and dropped:
        message = (
            f"Input length ({prompt_tokens} tokens) exceeds the model's maximum "
            f"context length ({limit} tokens) even after dropping older "
            "conversation items. Shorten the instructions or the latest input."
        )
    elif strategy == "auto":
        message = (
            f"Input length ({prompt_tokens} tokens) exceeds the model's maximum "
            f"context length ({limit} tokens). The instructions and latest input "
            "alone do not fit; shorten them or raise the server context limit."
        )
    else:
        message = (
            f"Input length ({prompt_tokens} tokens) exceeds the model's maximum "
            f'context length ({limit} tokens). truncation="disabled" rejects '
            'oversized input; shorten the conversation or set truncation="auto".'
        )
    return ResponsesContextLengthError(message)
