import os
import requests
from typing import List, Dict, Optional, Any
from pydantic import Field

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, BaseMessage
from langchain_core.outputs import ChatResult, ChatGeneration

class OpenRouterClient:
    BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: str = "openai/gpt-4o-mini",
        timeout: int = 30,
    ):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OpenRouter API key is required")

        self.default_model = default_model
        self.timeout = timeout

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _build_payload(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> Dict:
        payload = {
            "model": model or self.default_model,
            "messages": messages,
            "temperature": temperature,
        }

        if max_tokens:
            payload["max_tokens"] = max_tokens

        return payload

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        raw: bool = False,
    ):
        payload = self._build_payload(messages, model, temperature, max_tokens)

        response = requests.post(
            self.BASE_URL,
            headers=self._headers(),
            json=payload,
            timeout=self.timeout,
        )

        response.raise_for_status()
        data = response.json()

        if raw:
            return data

        return data["choices"][0]["message"]["content"]

    def simple_chat(self, prompt: str, **kwargs) -> str:
        """
        Convenience wrapper for single prompt use cases
        """
        messages = [{"role": "user", "content": prompt}]
        return self.chat(messages, **kwargs)
    
class ChatOpenRouter(BaseChatModel):
    client: Any = None
    model: Optional[str] = None
    temperature: float = 0.7
    max_tokens: Optional[int] = None

    def __init__(
        self,
        client,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ):
        super().__init__()
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _convert_messages(self, messages: List[BaseMessage]) -> List[Dict[str, str]]:
        """
        Convert LangChain messages → OpenRouter format
        """
        converted = []

        for msg in messages:
            if msg.type == "human":
                role = "user"
            elif msg.type == "ai":
                role = "assistant"
            elif msg.type == "system":
                role = "system"
            else:
                raise ValueError(f"Unsupported message type: {type(msg)}")

            converted.append({
                "role": role,
                "content": msg.content
            })

        return converted

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ):
        """
        Core method LangChain calls internally
        """
        payload_messages = self._convert_messages(messages)

        response = self.client.chat(
            messages=payload_messages,
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        return self._create_chat_result(response)

    def _create_chat_result(self, content: str):
        """
        Wrap response into LangChain format
        """
        message = AIMessage(content=content)
        generation = ChatGeneration(message=message)

        return ChatResult(generations=[generation])

    @property
    def _llm_type(self) -> str:
        return "openrouter-chat-model"
    