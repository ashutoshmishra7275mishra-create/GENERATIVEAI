import streamlit as st
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()


# -------------------- MODEL --------------------

@st.cache_resource
def get_model():
    return ChatMistralAI(
        model="mistral-small-2506",
        temperature=0
    )


# -------------------- INITIAL MESSAGES --------------------

SYSTEM_PROMPT = """
You are a helpful chatbot.

Rules:
1. Keep replies short.
2. Do not use emojis.
3. Do not add unnecessary explanations.
4. Answer only what the user asks.
5. Remember previous conversation.
"""


if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(content=SYSTEM_PROMPT)
    ]


# -------------------- PAGE CONFIG --------------------

st.set_page_config(
    page_title="Mistral AI Chatbot",
    page_icon="🤖",
    layout="wide"
)


# -------------------- SIDEBAR --------------------

with st.sidebar:

    st.title("🤖 AI Chatbot")

    st.write("Powered by Mistral AI")

    st.divider()

    if st.button("🗑️ Clear Chat"):

        st.session_state.messages = [
            SystemMessage(content=SYSTEM_PROMPT)
        ]

        st.rerun()

    st.divider()

    st.markdown("### Model")
    st.write("Mistral Small 2506")

    st.markdown("### Memory")
    st.write("Conversation Enabled")



# -------------------- HEADER --------------------

st.title("🤖 AI Chatbot")

st.caption("Chat with Mistral AI")


# -------------------- DISPLAY OLD CHATS --------------------

for message in st.session_state.messages:

    if isinstance(message, SystemMessage):
        continue

    if isinstance(message, HumanMessage):

        with st.chat_message("user"):

            st.write(message.content)

    elif isinstance(message, AIMessage):

        with st.chat_message("assistant"):

            st.write(message.content)



# -------------------- USER INPUT --------------------

prompt = st.chat_input("Type your message...")


if prompt:

    if prompt == "0":

        st.stop()

    st.session_state.messages.append(
        HumanMessage(content=prompt)
    )

    with st.chat_message("user"):

        st.write(prompt)

    with st.spinner("Thinking..."):

        response = get_model().invoke(
            st.session_state.messages
        )

    st.session_state.messages.append(
        AIMessage(content=response.content)
    )

    with st.chat_message("assistant"):

        st.write(response.content)