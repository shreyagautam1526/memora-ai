
import os
from pathlib import Path

import streamlit as st

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq


load_dotenv(Path.cwd() / ".env")


def get_secret(key: str):
    value = os.getenv(key)

    if value:
        return value

    try:
        return st.secrets.get(key)
    except Exception:
        return None


google_api_key = get_secret("GOOGLE_API_KEY")
groq_api_key = get_secret("GROQ_API_KEY")

if not google_api_key:
    raise ValueError("GOOGLE_API_KEY is missing!")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY is missing!")


gemini_model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    google_api_key=google_api_key,
    temperature=0,
)

groq_model = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=groq_api_key,
    temperature=0,
    max_retries=1,
)


def invoke_with_fallback(
    messages,
    primary_model=None,
    backup_model=None
):
    """
    Try primary model first.
    If it fails, try backup model.
    """

    primary_model = primary_model or gemini_model
    backup_model = backup_model or groq_model

    try:
        print("\n[LLM] Trying Gemini...")

        response = primary_model.invoke(messages)

        print("[LLM] Gemini response successful.")

        return response

    except Exception as primary_error:

        print("\n[LLM] Gemini failed.")
        print(
            "[LLM] Error type:",
            type(primary_error).__name__
        )

        print("[LLM] Switching to Groq...")

        try:
            response = backup_model.invoke(messages)

            print("[LLM] Groq fallback successful.")

            return response

        except Exception as backup_error:

            print("[LLM] Groq fallback also failed.")

            raise RuntimeError(
                "Both Gemini and Groq failed."
            ) from backup_error
