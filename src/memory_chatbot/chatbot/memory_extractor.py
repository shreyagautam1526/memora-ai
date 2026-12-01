
import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from memory_chatbot.chatbot.llm_factory import invoke_with_fallback


MEMORY_EXTRACTION_PROMPT = """
You are a long-term memory extraction system.

Identify useful, stable facts about the user from their latest message.

Save information such as:
- Learning interests
- Career goals
- Long-term preferences
- Skills being developed
- Important personal preferences

Do NOT save:
- General questions
- Temporary requests
- Random facts that are not about the user
- Assumptions or guesses

Return ONLY valid JSON in this exact format:

{
    "memories": [
        {
            "memory": "User is learning Python",
            "category": "learning"
        }
    ]
}

If no useful memory is found, return:
{
    "memories": []
}

Allowed categories:
learning, career_goal, preference, skill, general
"""


ALLOWED_CATEGORIES = {
    "learning",
    "career_goal",
    "preference",
    "skill",
    "general",
}


def extract_response_text(content) -> str:
    """Convert model response content into plain text."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for block in content:
            if isinstance(block, dict):
                text = block.get("text", "")
                if text:
                    parts.append(text)

        return "".join(parts)

    return ""


def extract_memories(user_message: str) -> list[dict]:
    """
    Extract stable user facts using Gemini with Groq fallback.

    Returns an empty list if extraction fails.
    """

    if not user_message or not user_message.strip():
        return []

    try:
        response = invoke_with_fallback(
            [
                SystemMessage(content=MEMORY_EXTRACTION_PROMPT),
                HumanMessage(content=user_message.strip()),
            ]
        )

        response_text = extract_response_text(response.content)

        if not response_text:
            return []

        # Remove optional Markdown JSON code fences.
        response_text = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response_text.strip(),
            flags=re.IGNORECASE,
        )

        # Extract JSON object if the model adds extra text.
        start = response_text.find("{")
        end = response_text.rfind("}")

        if start == -1 or end == -1 or end < start:
            return []

        result = json.loads(response_text[start:end + 1])

        if not isinstance(result, dict):
            return []

        memories = result.get("memories", [])

        if not isinstance(memories, list):
            return []

        valid_memories = []

        for item in memories:
            if not isinstance(item, dict):
                continue

            memory = item.get("memory")
            category = item.get("category", "general")

            if not isinstance(memory, str) or not memory.strip():
                continue

            if not isinstance(category, str):
                category = "general"

            category = category.strip().lower()

            if category not in ALLOWED_CATEGORIES:
                category = "general"

            valid_memories.append({
                "memory": memory.strip(),
                "category": category,
            })

        return valid_memories

    except Exception as error:
        # Memory extraction must never break the normal chat.
        print(
            "[MEMORY] Extraction failed:",
            type(error).__name__,
        )
        return []
