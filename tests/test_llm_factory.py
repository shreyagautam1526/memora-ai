
import pytest

from memory_chatbot.chatbot.llm_factory import invoke_with_fallback


class FakeModel:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.called = False

    def invoke(self, messages):
        self.called = True

        if self.error:
            raise self.error

        return self.response


def test_primary_model_success():
    """Gemini succeeds, so Groq should not be called."""

    gemini = FakeModel(response="Gemini response")
    groq = FakeModel(response="Groq response")

    result = invoke_with_fallback(
        messages=[],
        primary_model=gemini,
        backup_model=groq,
    )

    assert result == "Gemini response"
    assert gemini.called is True
    assert groq.called is False


def test_fallback_when_primary_fails():
    """If Gemini fails, Groq should provide the response."""

    gemini = FakeModel(error=Exception("Gemini quota exceeded"))
    groq = FakeModel(response="Groq backup response")

    result = invoke_with_fallback(
        messages=[],
        primary_model=gemini,
        backup_model=groq,
    )

    assert result == "Groq backup response"
    assert gemini.called is True
    assert groq.called is True


def test_error_when_both_models_fail():
    """If both providers fail, a RuntimeError should be raised."""

    gemini = FakeModel(error=Exception("Gemini failed"))
    groq = FakeModel(error=Exception("Groq failed"))

    with pytest.raises(RuntimeError, match="Both Gemini and Groq failed"):
        invoke_with_fallback(
            messages=[],
            primary_model=gemini,
            backup_model=groq,
        )

    assert gemini.called is True
    assert groq.called is True
