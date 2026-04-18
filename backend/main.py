
from fastapi import FastAPI
import os
from dotenv import load_dotenv
from typing import Optional
from uuid import uuid4
from langchain_core.messages import HumanMessage, AIMessage
from .utils.openrouter import OpenRouterClient, ChatOpenRouter
from backend.utils.memory import MemoryManager

load_dotenv(override=True)
openrouter_api_key = os.getenv('OPENROUTER_API_KEY')

app = FastAPI()

# In-memory storage for conversation sessions
# Dictionary mapping session_id to MemoryManager instances
conversation_memory: dict[str, MemoryManager] = {}

memory_config = {
    "memory_type": "summary",
    "window_size": 8,
    "summary_threshold": 20,
}

@app.get("/")
def read_root():
    return {"message": "Hello World"}


@app.post("/chat/start")
def start_chat_session():
    """Start a new chat session and return a session ID."""
    session_id = str(uuid4())
    conversation_memory[session_id] = MemoryManager(**memory_config)
    return {"session_id": session_id}


@app.get("/chat")
def chat(prompt: str, session_id: Optional[str] = None, model: Optional[str] = None, temperature: float = 0.7, max_tokens: Optional[int] = None):
    """Chat endpoint that manages conversation memory."""
    
    # If no session ID provided, create a temporary one
    if not session_id:
        session_id = str(uuid4())
        conversation_memory[session_id] = MemoryManager(**memory_config)
    
    # Retrieve or create memory for this session
    if session_id not in conversation_memory:
        conversation_memory[session_id] = MemoryManager(**memory_config)
    
    memory = conversation_memory[session_id]
    
    # Build the full message history for context using MemoryManager
    memory.add_message(str(prompt), role="user")  # Add current user message to memory before sending to LLM
    context_messages = memory.get_context()
    
    # Create the LLM
    client = OpenRouterClient()
    llm = ChatOpenRouter(client=client, model=model, temperature=temperature, max_tokens=max_tokens)
    
    # Get response from LLM with full conversation context
    response = llm.invoke(context_messages)
    
    # Save to memory using MemoryManager
    # User message already added before context retrieval
    memory.add_message(str(response.content), role="assistant")
    
    # Return response with session ID for future requests
    return {
        "response": response.content,
        "session_id": session_id
    }


@app.get("/chat/history/{session_id}")
def get_chat_history(session_id: str):
    """Retrieve the conversation history for a session."""
    if session_id not in conversation_memory:
        return {"history": [], "error": "Session not found"}
    
    memory = conversation_memory[session_id]
    messages = memory.get_context()
    

    # Since get_context returns list of dicts with "role" and "content", return directly
    return {"history": messages, "session_id": session_id}
