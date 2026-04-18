from __future__ import annotations

from typing import Callable, List, Optional

Message = dict[str, str]

class MemoryManager:
    """Manage chat session memory with configurable behavior.

    This class supports a few common memory strategies:
    - buffer: keep the entire session history
    - rolling: keep only the last `window_size` turns
    - summary: keep a rolling summary of older turns plus recent turns
    """

    def __init__(
        self,
        memory_type: str = "buffer",
        window_size: int = 8,
        summary_threshold: int = 20,
    ):
        self.memory_type = memory_type
        self.window_size = window_size
        self.summary_threshold = summary_threshold
        self.history: List[Message] = []
        self.summary: Optional[str] = None

        if memory_type not in {"buffer", "rolling", "summary"}:
            raise ValueError("memory_type must be one of: buffer, rolling, summary")

    def add_message(self, text: str, role: str = "user") -> None:
        self.history.append({"role": role, "content": text})
        self._trim_history_if_needed()

    def get_context(self) -> List[Message]:
        """Return the conversation history."""
        return self.history

    def reset(self) -> None:
        self.history = []
        self.summary = None

    def to_dict(self) -> dict:
        return {
            "memory_type": self.memory_type,
            "window_size": self.window_size,
            "summary": self.summary,
            "history": self.history,
        }

    def _trim_history_if_needed(self) -> None:
        if self.memory_type == "rolling":            
            self.history = self._get_last_turns(self.window_size)

        if self.memory_type == "summary" and len(self.history) >= self.summary_threshold:
            self._rollup_summary()

    def _get_last_turns(self, num_turns: int) -> List[Message]:
        # A turn is two messages: user + assistant. Keep the last `num_turns` pairs.
        if num_turns <= 0:
            return []
        system_msgs = [msg for msg in self.history if msg["role"] == "system"]
        non_system_history = [msg for msg in self.history if msg["role"] != "system"]
        # Include the last `num_turns * 2` messages, but preserve partial turns.
        return system_msgs + non_system_history[-num_turns * 2 :]

    def _rollup_summary(self) -> None:
        from backend.utils.prompt import summarization_prompt_template
        from backend.utils.openrouter import ChatOpenRouter, OpenRouterClient
        
        if not self.history:
            return

        system_msgs = [msg for msg in self.history if msg["role"] == "system"]
        non_system_history = [msg for msg in self.history if msg["role"] != "system"]

        # Summarize the oldest half of the non-system history and keep the freshest messages.
        split_index = max(1, len(non_system_history) - self.window_size * 2)
        old_messages = non_system_history[:split_index]
        new_messages = non_system_history[split_index:]

        lines = []
        for msg in old_messages:
            prefix = msg["role"].capitalize()
            lines.append(f"{prefix}: {msg['content']}")

        old_message_history = "\n".join(lines)
        prompt = summarization_prompt_template.format(
            existing_summary=self.summary or "",
            history_text=old_message_history
        )

        client = OpenRouterClient()
        llm = ChatOpenRouter(client=client, model="google/gemini-2.5-flash", temperature=0.1)
    
        # Get response from LLM with full conversation context

        response = llm.invoke(prompt)

        self.summary = response.content  # type: ignore
        # Append summary to the content of the single system message if exists
        if system_msgs:
            system_msgs[0]["content"] = f"\n\n[Summary of earlier conversation: {self.summary}]"
        else:
            system_msgs.append({"role": "system", "content": f"[Summary of earlier conversation: {self.summary}]"})

        self.history = system_msgs + new_messages
