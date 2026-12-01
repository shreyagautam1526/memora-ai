
import streamlit as st
import uuid

from langchain_core.messages import HumanMessage

from memory_chatbot.chatbot.graph import chatbot

from memory_chatbot.chatbot.conversation_store import (
    create_conversation_table,
    create_conversation,
    get_all_conversations,
    get_conversation,
    update_conversation_title
)


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Memora AI",
    page_icon="🤖",
    layout="wide"
)


# -----------------------------------
# GOOGLE AUTHENTICATION
# -----------------------------------

if not st.user.is_logged_in:

    st.title("🤖 Welcome to Memora AI")

    st.write(
        "Your personal AI assistant with persistent memory."
    )

    st.button(
        "Continue with Google",
        on_click=st.login,
        use_container_width=True
    )

    st.stop()


user_id = st.user.get("sub")

if not user_id:
    st.error("Unable to identify your Google account.")
    st.stop()


# -----------------------------------
# DATABASE INITIALIZATION
# -----------------------------------

create_conversation_table()


# -----------------------------------
# PAGE HEADER
# -----------------------------------

st.title("🤖 Memora AI")
st.caption("Your personal assistant with long-term memory")


with st.sidebar:

    st.write(f"Welcome, {st.user.get('name', 'User')}")
    st.caption(st.user.get("email", ""))

    if st.button("Log out", use_container_width=True):
        st.logout()


# -----------------------------------
# HELPER FUNCTIONS
# -----------------------------------

def get_config(thread_id, user_id):

    return {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id
        }
    }


def generate_chat_title(message):

    title = " ".join(message.strip().split())

    if len(title) > 30:
        title = title[:30].rsplit(" ", 1)[0] + "..."

    return title


def load_conversation_messages(thread_id, user_id):

    conversation = get_conversation(thread_id, user_id)

    if not conversation:
        return []

    snapshot = chatbot.get_state(
        get_config(thread_id, user_id)
    )

    if not snapshot or not snapshot.values:
        return []

    messages = []

    for message in snapshot.values.get("messages", []):

        if message.type == "human":
            role = "user"

        elif message.type == "ai":
            role = "assistant"

        else:
            continue

        messages.append({
            "role": role,
            "content": message.content
        })

    return messages


def stream_response(user_input, thread_id, user_id):

    conversation = get_conversation(thread_id, user_id)

    if not conversation:
        raise PermissionError("Conversation access denied.")

    config = get_config(thread_id, user_id)

    for event in chatbot.stream(
        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        },
        config=config,
        stream_mode="custom"
    ):

        if not isinstance(event, dict):
            continue

        token = event.get("token", "")

        if token:
            yield token


# -----------------------------------
# SESSION STATE INITIALIZATION
# -----------------------------------

if "active_user_id" not in st.session_state:
    st.session_state.active_user_id = user_id


if st.session_state.active_user_id != user_id:

    for key in [
        "conversations",
        "thread_id",
        "messages"
    ]:
        st.session_state.pop(key, None)

    st.session_state.active_user_id = user_id


if "conversations" not in st.session_state:

    conversations = get_all_conversations(user_id)

    if not conversations:

        thread_id = str(uuid.uuid4())

        create_conversation(
            thread_id=thread_id,
            user_id=user_id
        )

        conversations = get_all_conversations(user_id)

    st.session_state.conversations = conversations


if "thread_id" not in st.session_state:

    st.session_state.thread_id = (
        st.session_state.conversations[0]["thread_id"]
    )


if "messages" not in st.session_state:

    st.session_state.messages = load_conversation_messages(
        st.session_state.thread_id,
        user_id
    )


# -----------------------------------
# SIDEBAR: CONVERSATIONS
# -----------------------------------

st.sidebar.divider()
st.sidebar.subheader("💬 Your Conversations")


if st.sidebar.button(
    "➕ New Chat",
    use_container_width=True
):

    new_thread_id = str(uuid.uuid4())

    create_conversation(
        thread_id=new_thread_id,
        user_id=user_id
    )

    st.session_state.conversations = get_all_conversations(user_id)
    st.session_state.thread_id = new_thread_id
    st.session_state.messages = []

    st.rerun()


for conversation in st.session_state.conversations:

    thread_id = conversation["thread_id"]
    title = conversation["title"]

    if st.sidebar.button(
        title,
        key=f"chat_{thread_id}",
        use_container_width=True
    ):

        st.session_state.thread_id = thread_id

        st.session_state.messages = load_conversation_messages(
            thread_id,
            user_id
        )

        st.rerun()


# -----------------------------------
# DISPLAY CHAT HISTORY
# -----------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# -----------------------------------
# CHAT INPUT
# -----------------------------------

user_input = st.chat_input("Ask me anything...")


if user_input:

    thread_id = st.session_state.thread_id

    conversation = get_conversation(thread_id, user_id)

    if not conversation:
        st.error("Conversation access denied.")
        st.stop()

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    if conversation["title"] == "New Chat":

        new_title = generate_chat_title(user_input)

        update_conversation_title(
            thread_id,
            user_id,
            new_title
        )

        st.session_state.conversations = get_all_conversations(user_id)

    with st.chat_message("user"):
        st.write(user_input)

    try:

        with st.chat_message("assistant"):

            assistant_response = st.write_stream(
                stream_response(
                    user_input,
                    thread_id,
                    user_id
                )
            )

        st.session_state.messages.append({
            "role": "assistant",
            "content": assistant_response
        })

    except Exception as error:

        print(
            f"Chat Error: {type(error).__name__}: {error}"
        )

        st.error(
            "Memora AI is temporarily unavailable. "
            "Please try again in a moment. "
            "Your existing conversations are safe."
        )

    st.rerun()
