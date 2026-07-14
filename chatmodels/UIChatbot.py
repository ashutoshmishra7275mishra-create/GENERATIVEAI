import os

import requests
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_mistralai import ChatMistralAI

load_dotenv()

SYSTEM_PROMPT = """
You are a helpful chatbot.

Rules:
1. Keep replies short.
2. Do not use emojis.
3. Do not add unnecessary explanations.
4. Answer only what the user asks.
5. Remember previous conversation.
"""

UPLOAD_KEYWORDS = [
    "upload",
    "upload image",
    "upload photo",
    "upload pdf",
    "upload file",
    "upload resume",
    "attach file",
    "attach image",
    "attach pdf",
    "send file",
    "send image",
]


@st.cache_resource
def load_model():
    return ChatMistralAI(model="mistral-small-2506", temperature=0)


def fetch_image_from_pexels(query):
    """Fetch image URL from Pexels - Completely free, no upgrade needed"""
    try:
        pexels_key = os.getenv("PEXELS_API_KEY")
        if not pexels_key:
            return None
            
        url = "https://api.pexels.com/v1/search"
        headers = {
            "Authorization": pexels_key
        }
        params = {
            "query": query,
            "per_page": 80,
            "page": 1
        }
        
        response = requests.get(url, params=params, headers=headers, timeout=5)
        response.raise_for_status()
        data = response.json()
        
        if data.get("photos") and len(data["photos"]) > 0:
            return data["photos"][0]["src"]["large"]
    except Exception:
        pass
    
    return None


def fetch_image(query):
    """Fetch image - always returns something"""
    # Try exact query
    img = fetch_image_from_pexels(query)
    if img:
        return img
    
    # Try first word
    words = query.split()
    if words:
        img = fetch_image_from_pexels(words[0])
        if img:
            return img
    
    # Try generic fallback
    img = fetch_image_from_pexels("portrait person")
    if img:
        return img
    
    # Last resort - any image
    img = fetch_image_from_pexels("image")
    return img


def extract_search_query(prompt):
    """Extract image search query from upload prompt"""
    keywords = [
        "upload image",
        "upload photo",
        "upload picture",
        "send image",
        "send photo",
        "send picture",
        "upload",
    ]

    lowered = prompt.lower().strip()

    for keyword in keywords:
        if keyword in lowered:
            query = lowered.replace(keyword, "").strip()
            return query if query else "image"

    return prompt.lower().strip()


def initialize_session():
    if "messages" not in st.session_state:
        st.session_state.messages = [SystemMessage(content=SYSTEM_PROMPT)]


def clear_chat():
    st.session_state.messages = [SystemMessage(content=SYSTEM_PROMPT)]
    st.rerun()


def is_upload_request(prompt):
    if not prompt:
        return False

    lowered = prompt.lower().strip()
    return any(keyword in lowered for keyword in UPLOAD_KEYWORDS)


def is_upload_message(message):
    if not isinstance(message, HumanMessage):
        return False

    content = message.content
    if not isinstance(content, str):
        return False

    return content.startswith("[UPLOAD_EVENT]") or content.startswith("[UPLOAD_PROMPT]")


def get_display_text(message):
    if isinstance(message, HumanMessage) and isinstance(message.content, str):
        content = message.content
        if content.startswith("[UPLOAD_EVENT]"):
            return content.replace("[UPLOAD_EVENT]", "Uploaded file(s):", 1)
        if content.startswith("[UPLOAD_PROMPT]"):
            return content.replace("[UPLOAD_PROMPT]", "Upload request:", 1)
        return content

    return message.content


def get_model_messages():
    model_messages = []

    for message in st.session_state.messages:
        if isinstance(message, SystemMessage):
            model_messages.append(message)
        elif isinstance(message, AIMessage):
            model_messages.append(message)
        elif isinstance(message, HumanMessage) and not is_upload_message(message):
            model_messages.append(message)

    return model_messages


def render_chat_history():
    for message in st.session_state.messages:
        if isinstance(message, SystemMessage):
            continue

        role = "user" if isinstance(message, HumanMessage) else "assistant"

        with st.chat_message(role):
            st.markdown(get_display_text(message))


def handle_file_uploads(uploaded_files):
    if not uploaded_files:
        return False

    with st.chat_message("user"):
        file_names = ", ".join(file.name for file in uploaded_files)
        st.success(f"Uploaded: {file_names}")

        for file in uploaded_files:
            st.write(f"**Name:** {file.name}")
            st.write(f"**Type:** {file.type or 'unknown'}")
            st.write(f"**Size:** {round(file.size / 1024, 2)} KB")

            if file.type and file.type.startswith("image"):
                st.image(file, caption=file.name, use_container_width=True)

    st.session_state.messages.append(
        HumanMessage(content=f"[UPLOAD_EVENT] {', '.join(file.name for file in uploaded_files)}")
    )

    reply = "I received your file(s). Send a normal text prompt if you want me to help further."
    st.session_state.messages.append(AIMessage(content=reply))

    with st.chat_message("assistant"):
        st.markdown(reply)

    return True


def main():
    st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="centered")

    initialize_session()

    if not os.getenv("MISTRAL_API_KEY"):
        st.error("Please add MISTRAL_API_KEY to your .env file before running the chatbot.")
        st.stop()

    with st.sidebar:
        st.title("🤖 AI Chatbot")
        st.caption("Powered by Mistral AI")
        st.divider()

        if st.button("🗑️ Clear Chat"):
            clear_chat()

        st.divider()
        st.markdown("### Model")
        st.write("Mistral Small 2506")
        st.markdown("### Memory")
        st.write("Conversation Enabled")

    st.title("🤖 AI Chatbot")
    st.caption("Chat with Mistral AI")

    render_chat_history()

    col1, col2 = st.columns([4, 1])

    with col1:
        prompt = st.chat_input("Type your message...")

    with col2:
        uploaded_files = st.file_uploader(
            "Upload",
            type=["pdf", "txt", "docx", "csv", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

    if uploaded_files:
        handle_file_uploads(uploaded_files)
        return

    if not prompt:
        return

    if prompt.strip() == "0":
        st.stop()

    if is_upload_request(prompt):
        search_query = extract_search_query(prompt)
        image_url = fetch_image(search_query)

        st.session_state.messages.append(HumanMessage(content=f"[UPLOAD_PROMPT] {prompt}"))

        with st.chat_message("user"):
            st.markdown(prompt)

        if image_url:
            with st.chat_message("assistant"):
                st.image(image_url, caption=search_query, use_container_width=True)
                st.markdown(f"✓ Found: {search_query.capitalize()}")

            st.session_state.messages.append(
                AIMessage(content=f"[IMAGE] {search_query}: [Image displayed]")
            )
        else:
            reply = f"Image not found for '{search_query}'. Try uploading manually or a different search term."
            st.session_state.messages.append(AIMessage(content=reply))

            with st.chat_message("assistant"):
                st.markdown(reply)

        return

    st.session_state.messages.append(HumanMessage(content=prompt))

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.spinner("Thinking..."):
        response = load_model().invoke(get_model_messages())

    reply = response.content
    st.session_state.messages.append(AIMessage(content=reply))

    with st.chat_message("assistant"):
        st.markdown(reply)


if __name__ == "__main__":
    main()