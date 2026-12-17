"""One place to create the chat model (Groq), as in the course labs."""
from app.config import settings


class LLMConfigurationError(RuntimeError):
    """Raised when the chat model key is missing."""


def get_chat_model(temperature: float = 0.0):
    if not settings.groq_api_key:
        raise LLMConfigurationError(
            "GROQ_API_KEY is missing. Add it to the project .env file."
        )
    # Imported here so tests that never call the model do not need the package.
    from langchain_groq import ChatGroq

    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=temperature,
        timeout=60,
        max_retries=1,
    )
