
from memory_chatbot.chatbot.conversation_store import get_connection


def save_memory(user_id: str, memory: str, category: str = "general"):
    """
    Save one long-term memory for a user.
    """

    if not user_id or not user_id.strip():
        raise ValueError("user_id cannot be empty.")

    if not memory or not memory.strip():
        raise ValueError("memory cannot be empty.")

    with get_connection() as connection:
        result = connection.execute(
            """
            INSERT INTO user_memories
            (user_id, memory, category)
            VALUES (%s, %s, %s)
            RETURNING id, user_id, memory, category, created_at, updated_at
            """,
            (user_id, memory.strip(), category.strip())
        )

        return result.fetchone()


def get_memories(user_id: str, limit: int = 20):
    """
    Retrieve recent long-term memories for a specific user.
    """

    if not user_id or not user_id.strip():
        raise ValueError("user_id cannot be empty.")

    limit = max(1, min(limit, 100))

    with get_connection() as connection:
        result = connection.execute(
            """
            SELECT id, memory, category, created_at, updated_at
            FROM user_memories
            WHERE user_id = %s
            ORDER BY updated_at DESC
            LIMIT %s
            """,
            (user_id, limit)
        )

        return result.fetchall()
