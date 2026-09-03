import json
import logging
import re

import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3:latest"

logger = logging.getLogger(__name__)


def _extract_user_message(prompt: str) -> str:
    match = re.search(r'User message:\s*"(.+?)"', prompt, flags=re.DOTALL)
    if not match:
        return ""
    return " ".join(match.group(1).strip().split())


def _extract_emotion(prompt: str) -> str:
    match = re.search(r"user might be feeling ([a-zA-Z_ -]+)", prompt, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip().lower()
    if "does not show strong emotion" in prompt.lower():
        return "neutral"
    return "neutral"


def _offline_empathy_response(prompt: str) -> str:
    """Small deterministic fallback when Ollama is unavailable."""
    user_message = _extract_user_message(prompt).lower()
    emotion = _extract_emotion(prompt)

    if any(word in user_message for word in [
        "not okay",
        "uneasy",
        "not feeling good",
        "bad",
        "worried",
        "anxious",
        "scared",
    ]):
        return (
            "I am sorry you are feeling this uneasy right now. "
            "You do not have to force yourself to be okay; take a slow breath and let this moment be small. "
            "I am here with you."
        )

    if emotion in {"sadness", "fear", "anger"}:
        return (
            "That sounds heavy, and it makes sense that you would feel affected by it. "
            "Try to be gentle with yourself for a moment. "
            "I am here, and we can take it one step at a time."
        )

    if emotion == "joy":
        return "That sounds really good. I am glad there is something lighter in your day."

    return (
        "I hear you. "
        "Tell me what is on your mind, and I will stay with you without judging or rushing you."
    )


def _stream_text(text: str):
    for token in text.split(" "):
        yield token + " "


def generate_clean_response_stream(prompt: str):
    """
    Sends an emotion-conditioned prompt to Ollama and streams text back.
    Falls back to a local empathy response if Ollama is unavailable.
    """
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": 0.7,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "num_predict": 120,
        },
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, stream=True, timeout=120)
        response.raise_for_status()
        for line in response.iter_lines():
            if line:
                data = json.loads(line)
                chunk = data.get("response", "")
                if chunk:
                    yield chunk
    except requests.exceptions.RequestException as exc:
        logger.warning("Ollama generation failed; using local fallback: %s", exc)
        yield from _stream_text(_offline_empathy_response(prompt))


def generate_clean_response(prompt: str) -> str:
    """
    Sends an emotion-conditioned prompt to Ollama and returns generated text.
    Falls back to a local empathy response if Ollama is unavailable.
    """
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.7,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "num_predict": 120,
        },
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        return data.get("response", "").strip()
    except requests.exceptions.RequestException as exc:
        logger.warning("Ollama generation failed; using local fallback: %s", exc)
        return _offline_empathy_response(prompt)
