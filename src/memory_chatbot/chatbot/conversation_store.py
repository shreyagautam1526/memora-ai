
import os
from pathlib import Path
from datetime import datetime, timezone

import psycopg
import streamlit as st

from psycopg.rows import dict_row
from dotenv import load_dotenv


# Load environment variables
load_dotenv(Path.cwd() / ".env")


def get_database_url():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        try:
            database_url = st.secrets.get("DATABASE_URL")
        except Exception:
            database_url = None

    if not database_url:
        raise ValueError("DATABASE_URL is missing!")

    return database_url


def get_connection():
    return psycopg.connect(
        get_database_url(),
        row_factory=dict_row,
        connect_timeout=10,
        prepare_threshold=0
    )


def create_conversation_table():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversation_registry (
                thread_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL,
                user_id TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversation_user
            ON conversation_registry(user_id, created_at DESC)
        """)


def create_conversation(thread_id, user_id, title="New Chat"):

    created_at = datetime.now(timezone.utc)

    with get_connection() as connection:

        connection.execute(
            """
            INSERT INTO conversation_registry
            (thread_id, title, created_at, user_id)
            VALUES (%s, %s, %s, %s)
            """,
            (thread_id, title, created_at, user_id)
        )


def get_all_conversations(user_id):

    with get_connection() as connection:

        cursor = connection.execute(
            """
            SELECT thread_id, title, created_at
            FROM conversation_registry
            WHERE user_id = %s
            ORDER BY created_at DESC
            """,
            (user_id,)
        )

        return cursor.fetchall()


def get_conversation(thread_id, user_id):

    with get_connection() as connection:

        cursor = connection.execute(
            """
            SELECT thread_id, title, created_at
            FROM conversation_registry
            WHERE thread_id = %s AND user_id = %s
            """,
            (thread_id, user_id)
        )

        return cursor.fetchone()


def update_conversation_title(thread_id, user_id, title):

    with get_connection() as connection:

        connection.execute(
            """
            UPDATE conversation_registry
            SET title = %s
            WHERE thread_id = %s AND user_id = %s
            """,
            (title, thread_id, user_id)
        )
