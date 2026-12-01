
import json

from memory_chatbot.chatbot import memory_extractor


class FakeResponse:
    def __init__(self, content):
        self.content = content


def test_extract_valid_memories(monkeypatch):
    """Valid JSON should produce structured memories."""

    response = {
        "memories": [
            {
                "memory": "User is learning Python",
                "category": "learning",
            }
        ]
    }

    monkeypatch.setattr(
        memory_extractor,
        "invoke_with_fallback",
        lambda messages: FakeResponse(json.dumps(response)),
    )

    result = memory_extractor.extract_memories("I am learning Python.")

    assert len(result) == 1
    assert result[0]["memory"] == "User is learning Python"
    assert result[0]["category"] == "learning"


def test_extract_json_inside_markdown_code_block(monkeypatch):
    """JSON wrapped in Markdown code fences should still work."""

    content = """```json
    {"memories": [
        {"memory": "User prefers Python", "category": "preference"}
    ]}
    ```"""

    monkeypatch.setattr(
        memory_extractor,
        "invoke_with_fallback",
        lambda messages: FakeResponse(content),
    )

    result = memory_extractor.extract_memories("I prefer Python.")

    assert len(result) == 1
    assert result[0]["category"] == "preference"


def test_invalid_category_defaults_to_general(monkeypatch):
    """Unknown categories should be converted to general."""

    response = {
        "memories": [
            {
                "memory": "User likes coding",
                "category": "unknown_category",
            }
        ]
    }

    monkeypatch.setattr(
        memory_extractor,
        "invoke_with_fallback",
        lambda messages: FakeResponse(json.dumps(response)),
    )

    result = memory_extractor.extract_memories("I like coding.")

    assert result[0]["category"] == "general"


def test_invalid_json_returns_empty_list(monkeypatch):
    """Malformed model output should not crash memory extraction."""

    monkeypatch.setattr(
        memory_extractor,
        "invoke_with_fallback",
        lambda messages: FakeResponse("This is not valid JSON"),
    )

    result = memory_extractor.extract_memories("I am learning Python.")

    assert result == []


def test_empty_message_skips_model_call(monkeypatch):
    """Empty input should not invoke the LLM."""

    def unexpected_call(messages):
        raise AssertionError("LLM should not be called")

    monkeypatch.setattr(
        memory_extractor,
        "invoke_with_fallback",
        unexpected_call,
    )

    assert memory_extractor.extract_memories("") == []
    assert memory_extractor.extract_memories("   ") == []


def test_model_failure_returns_empty_list(monkeypatch):
    """LLM failure should not interrupt the chatbot."""

    def failing_call(messages):
        raise RuntimeError("Model unavailable")

    monkeypatch.setattr(
        memory_extractor,
        "invoke_with_fallback",
        failing_call,
    )

    result = memory_extractor.extract_memories("I am learning Python.")

    assert result == []
