## Live Demo

Try Memora AI: https://memora-ai-chatbot.streamlit.app/

[GitHub Repository](https://github.com/shreyagautam1526/memora-ai)

# Memora AI — Personal AI Assistant with Long-Term Memory

Memora AI is a personalized AI chatbot built with Streamlit and LangGraph. It maintains conversation history and stores useful user-specific memories across different conversations, allowing the assistant to provide more contextual and personalized responses over time.

## Features

- **Google Authentication:** Secure sign-in using Google OAuth.
- **Persistent Conversations:** Create, switch between, and revisit conversations.
- **Long-Term Memory:** Extracts useful user facts, preferences, learning interests, and career goals from conversations.
- **Cross-Conversation Memory:** Retrieves previously saved memories when responding in new conversations.
- **Real-Time Streaming:** Streams AI responses token by token.
- **LLM Fallback:** Uses Gemini as the primary model and Groq as a backup when the primary model fails before streaming begins.
- **PostgreSQL Persistence:** Stores conversation checkpoints and user data in PostgreSQL.
- **User-Level Data Isolation:** Conversation and memory queries are filtered using the authenticated user's ID.

## Architecture

```text
                 User
                  |
                  v
           Streamlit UI
                  |
                  v
           Google OAuth
                  |
                  v
          User Identification
                  |
                  v
            LangGraph
                  |
          +-------+-------+
          |               |
          v               v
   Retrieve Memories   Conversation
          |               History
          +-------+-------+
                  |
                  v
             LLM Layer
                  |
          +-------+-------+
          |               |
          v               v
        Gemini           Groq
       (Primary)       (Backup)
          |
          v
      Token Streaming
          |
          v
       Chat Response
          |
          v
    Memory Extraction
          |
          v
     PostgreSQL Storage
```

## Tech Stack

| Category | Technology |
|---|---|
| Frontend | Streamlit |
| Authentication | Google OAuth |
| LLM Orchestration | LangChain |
| Workflow | LangGraph |
| Primary LLM | Google Gemini |
| Backup LLM | Groq |
| Database | PostgreSQL (Supabase) |
| Conversation Checkpointing | LangGraph PostgresSaver |
| Language | Python 3.12 |
| Package Management | uv |
| Testing | pytest |

## Project Structure

```text
memory-chatbot/
│
├── app.py
├── requirements.txt
├── pyproject.toml
├── uv.lock
├── README.md
├── .gitignore
│
├── src/
│   └── memory_chatbot/
│       ├── __init__.py
│       └── chatbot/
│           ├── __init__.py
│           ├── state.py
│           ├── graph.py
│           ├── llm_factory.py
│           ├── conversation_store.py
│           ├── memory_store.py
│           └── memory_extractor.py
│
└── tests/
    ├── test_conversation_store.py
    ├── test_llm_factory.py
    ├── test_memory_extractor.py
    └── test_memory_store.py
```

## How Long-Term Memory Works

1. The user sends a message.
2. Memora AI retrieves the user's previously saved memories from PostgreSQL.
3. LangGraph combines the conversation history, saved memories, and system prompt.
4. Gemini generates and streams the response. Groq is used as a fallback when appropriate.
5. After a successful response, a separate extraction step identifies useful information from the latest user message.
6. New memories are validated, checked for exact-text duplicates, and saved against the authenticated user ID.
7. These memories can be retrieved in future conversations.

Memory extraction failures do not interrupt the normal chat response.

## Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/shreyagautam1526/memora-ai.git
cd memora-ai
```

### 2. Install dependencies

Install uv if it is not already installed, then run:

```bash
uv sync
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
DATABASE_URL=your_postgresql_connection_string
```

Never commit `.env` or database credentials.

### 4. Configure Google OAuth

Configure Streamlit authentication using `.streamlit/secrets.toml`.

Add the required Google OAuth credentials and authentication configuration. Never commit this file.

### 5. Run the application

```bash
uv run streamlit run app.py
```

## Running Tests

Run the automated test suite:

```bash
uv run pytest -v
```

The current test suite contains 21 passing tests covering:

- Conversation creation and user ownership checks
- Primary LLM success and backup fallback
- Memory extraction and JSON validation
- Memory storage, retrieval, and input validation

The unit tests use mocks where appropriate, avoiding unnecessary external API calls.

## Deployment

The application is intended for deployment using Streamlit Community Cloud.

Deployment requires:

- A GitHub repository
- A Streamlit Community Cloud application
- PostgreSQL database credentials
- Google OAuth configuration with the deployed callback URL
- Gemini and Groq API credentials configured through Streamlit secrets

## Security Considerations

- API keys and database credentials are kept outside source control.
- Conversation access is checked against the authenticated user's ID.
- Memory retrieval and storage use user-specific database filters.
- Database access uses a backend connection.

**Note:** User-level filtering is implemented in the application layer. Database-level Row Level Security policies should be configured separately before claiming database-enforced RLS protection.

## Project Goal

The goal of Memora AI is to explore how persistent memory, conversational context, LLM orchestration, and reliable data storage can work together to build a more personalized AI assistant.
