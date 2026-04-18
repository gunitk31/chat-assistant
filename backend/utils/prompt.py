from langchain_core.prompts import PromptTemplate

# Define the prompt template here, moving the hardcoded prompt from memory.py
# Example prompt template based on the summarization_prompt in memory.py's default_summary_fn

summarization_prompt_template = PromptTemplate(
    input_variables=["existing_summary", "history_text"],
    template=(
        "Summarize the following conversation history between a User and an Assistant. "
        "Your goal is to create a concise \"Memory State\" that preserves: "
        "1. Key facts or data points shared by the user. "
        "2. The current status of any ongoing tasks or requests. "
        "3. Relevant preferences or tone established by the user. "
        "Keep the summary professional and third-person. "
        "If a summary already exists (provided below), incorporate the new messages into it to create a single updated summary. "
        "Existing Summary: {existing_summary} "
        "New Messages to incorporate: {history_text} "
        "Updated Summary:"
    ),
)