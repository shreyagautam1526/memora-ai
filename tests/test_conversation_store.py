
from unittest.mock import MagicMock

import pytest

from memory_chatbot.chatbot import conversation_store


@pytest.fixture
def mock_connection(monkeypatch):
    connection = MagicMock()
    cursor = MagicMock()

    connection.__enter__.return_value = connection
    connection.execute.return_value = cursor

    monkeypatch.setattr(
        conversation_store,
        "get_connection",
        lambda: connection,
    )

    return connection, cursor


def test_create_conversation(mock_connection):
    connection, _ = mock_connection

    conversation_store.create_conversation(
        thread_id="thread-123",
        user_id="user-A",
        title="Python Chat",
    )

    query, params = connection.execute.call_args.args

    assert "INSERT INTO conversation_registry" in query
    assert params[0] == "thread-123"
    assert params[1] == "Python Chat"
    assert params[3] == "user-A"


def test_get_all_conversations_filters_by_user(mock_connection):
    connection, cursor = mock_connection

    cursor.fetchall.return_value = [
        {"thread_id": "thread-123", "title": "Python Chat"}
    ]

    result = conversation_store.get_all_conversations("user-A")

    assert len(result) == 1

    query, params = connection.execute.call_args.args

    assert "WHERE user_id = %s" in query
    assert params == ("user-A",)


def test_get_conversation_checks_thread_and_user(mock_connection):
    connection, cursor = mock_connection

    expected = {
        "thread_id": "thread-123",
        "title": "Python Chat",
    }
    cursor.fetchone.return_value = expected

    result = conversation_store.get_conversation(
        "thread-123",
        "user-A",
    )

    assert result == expected

    query, params = connection.execute.call_args.args

    assert "thread_id = %s AND user_id = %s" in query
    assert params == ("thread-123", "user-A")


def test_get_conversation_returns_none_for_unowned_thread(mock_connection):
    connection, cursor = mock_connection

    cursor.fetchone.return_value = None

    result = conversation_store.get_conversation(
        "thread-123",
        "user-B",
    )

    assert result is None

    _, params = connection.execute.call_args.args

    assert params == ("thread-123", "user-B")


def test_update_title_checks_user_ownership(mock_connection):
    connection, _ = mock_connection

    conversation_store.update_conversation_title(
        thread_id="thread-123",
        user_id="user-A",
        title="Updated Chat",
    )

    query, params = connection.execute.call_args.args

    assert "UPDATE conversation_registry" in query
    assert "thread_id = %s AND user_id = %s" in query
    assert params == ("Updated Chat", "thread-123", "user-A")
