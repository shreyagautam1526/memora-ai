
from unittest.mock import MagicMock

import pytest

from memory_chatbot.chatbot import memory_store


@pytest.fixture
def mock_connection(monkeypatch):
    """Create a fake database connection."""

    connection = MagicMock()
    cursor = MagicMock()

    connection.__enter__.return_value = connection
    connection.execute.return_value = cursor

    monkeypatch.setattr(
        memory_store,
        "get_connection",
        lambda: connection,
    )

    return connection, cursor


def test_save_memory_success(mock_connection):
    connection, cursor = mock_connection

    expected_memory = {
        "id": "memory-1",
        "user_id": "user-123",
        "memory": "Learning Python",
        "category": "learning",
    }

    cursor.fetchone.return_value = expected_memory

    result = memory_store.save_memory(
        user_id="user-123",
        memory="  Learning Python  ",
        category="learning",
    )

    assert result == expected_memory

    query, params = connection.execute.call_args.args

    assert "INSERT INTO user_memories" in query
    assert params == ("user-123", "Learning Python", "learning")


def test_save_memory_rejects_empty_user_id():
    with pytest.raises(ValueError, match="user_id cannot be empty"):
        memory_store.save_memory("", "Learning Python")


def test_save_memory_rejects_empty_memory():
    with pytest.raises(ValueError, match="memory cannot be empty"):
        memory_store.save_memory("user-123", "   ")


def test_get_memories_filters_by_user_id(mock_connection):
    connection, cursor = mock_connection

    expected_memories = [
        {"memory": "Learning Python", "category": "learning"}
    ]

    cursor.fetchall.return_value = expected_memories

    result = memory_store.get_memories("user-123")

    assert result == expected_memories

    query, params = connection.execute.call_args.args

    assert "WHERE user_id = %s" in query
    assert params == ("user-123", 20)


def test_get_memories_clamps_limit(mock_connection):
    connection, cursor = mock_connection

    cursor.fetchall.return_value = []

    memory_store.get_memories("user-123", limit=500)

    _, params = connection.execute.call_args.args

    assert params == ("user-123", 100)


def test_get_memories_rejects_empty_user_id():
    with pytest.raises(ValueError, match="user_id cannot be empty"):
        memory_store.get_memories("")


def test_get_memories_clamps_minimum_limit(mock_connection):
    connection, cursor = mock_connection

    cursor.fetchall.return_value = []

    memory_store.get_memories("user-123", limit=0)

    _, params = connection.execute.call_args.args

    assert params == ("user-123", 1)
