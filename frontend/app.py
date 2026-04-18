import streamlit as st
import requests

# Initialize session state
if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "model" not in st.session_state:
    st.session_state.model = "openai/gpt-4.1-mini"

if "temperature" not in st.session_state:
    st.session_state.temperature = 0.7

if "max_tokens" not in st.session_state:
    st.session_state.max_tokens = None

# Sidebar for settings
st.sidebar.title("Optional Settings")
st.sidebar.markdown("Configure your chat assistant.")

model = st.sidebar.text_input("Model", value=st.session_state.model, placeholder="e.g., openai/gpt-4")
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=st.session_state.temperature, step=0.1)
max_tokens = st.sidebar.number_input("Max Tokens", min_value=1, value=st.session_state.max_tokens or 1000, step=1, placeholder="Default: 1000")

# Update session state
st.session_state.model = model
st.session_state.temperature = temperature
st.session_state.max_tokens = max_tokens

# Clear chat button
if st.sidebar.button("Start New Conversation"):
    st.session_state.session_id = None
    st.rerun()

# Main chat interface
st.title("Chat Assistant")

# Initialize backend session if needed
if st.session_state.session_id is None:
    try:
        response = requests.post("http://localhost:8000/chat/start", timeout=5)
        if response.status_code == 200:
            st.session_state.session_id = response.json()["session_id"]
        else:
            st.error("Failed to start chat session.")
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to connect to backend: {str(e)}")

# Display chat messages from backend
if st.session_state.session_id:
    try:
        history_response = requests.get(
            f"http://localhost:8000/chat/history/{st.session_state.session_id}",
            timeout=5
        )
        if history_response.status_code == 200:
            messages = history_response.json()["history"]
            for message in messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to fetch chat history: {str(e)}")

# Chat input
if prompt := st.chat_input("Type your message..."):
    # Prepare API call
    params = {
        "prompt": prompt,
        "session_id": st.session_state.session_id,
        "model": st.session_state.model.strip(),
        "temperature": str(st.session_state.temperature),
        "max_tokens": str(st.session_state.max_tokens),
    }

    try:
        # Call backend with memory management
        response = requests.get("http://localhost:8000/chat", params=params, timeout=30)
        if response.status_code == 200:
            data = response.json()
            st.rerun()  # Refresh to fetch updated history
        else:
            st.error(f"Error: {response.status_code} - {response.text}")
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to connect: {str(e)}")