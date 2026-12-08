import re

from config import Settings

EXIT_KEYWORDS = {"stop", "exit", "quit", "goodbye", "sleep"}

FOLLOWUP_CHAT_PHRASES = (
    "which side",
    "repeat",
    "what did you say",
    "tell me more",
    "explain",
)

NAVIGATION_KEYWORDS = {
    "walk",
    "move",
    "forward",
    "step",
    "safe",
    "clear",
    "obstacle",
    "obstacles",
    "hazard",
    "hazards",
    "stairs",
    "blocked",
    "path",
    "cross",
    "crossing",
    "navigate",
    "navigation",
    "curb",
    "curbs",
    "ahead",
}

SCENE_KEYWORDS = {
    "front",
    "infront",
    "surroundings",
    "around",
    "see",
    "look",
    "looking",
    "describe",
    "scene",
    "read",
    "reading",
    "text",
    "sign",
    "label",
    "menu",
    "color",
    "holding",
    "camera",
    "object",
    "objects",
    "room",
    "door",
    "window",
}

_VALID_LLM_TASKS = {"navigation_check", "scene_description", "chat"}


def _matches_any(text_lower: str, phrases) -> bool:
    return any(re.search(rf"\b{re.escape(p)}\b", text_lower) for p in phrases)


def _classify_with_llm(user_input: str, settings: Settings) -> tuple[str, float] | None:
    try:
        import openai

        client = openai.OpenAI(
            base_url=settings.nvidia_base_url,
            api_key=settings.nvidia_api_key,
        )
        resp = client.chat.completions.create(
            model="nvidia/nemotron-3.5-lightning-30b-a3b",
            temperature=0,
            max_tokens=16,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Classify the user's request for a blind-assistance wearable into "
                        "exactly one label: navigation_check, scene_description, or chat. "
                        "Reply with only the label name."
                    ),
                },
                {"role": "user", "content": user_input},
            ],
        )
        raw = (resp.choices[0].message.content or "").strip().lower()
        for label in ("navigation_check", "scene_description", "chat"):
            if label in raw:
                return label, 0.8
    except Exception:
        return None
    return None


def detect_task(user_input: str, use_llm: bool = True) -> tuple[str, float]:
    """Classify user input into an assistant task and confidence score."""
    if not user_input or not user_input.strip():
        return "chat", 0.0

    text_lower = user_input.strip().lower()

    if _matches_any(text_lower, EXIT_KEYWORDS):
        return "exit", 1.0

    if _matches_any(text_lower, FOLLOWUP_CHAT_PHRASES):
        return "chat", 0.9

    if _matches_any(text_lower, NAVIGATION_KEYWORDS):
        return "navigation_check", 0.85

    if _matches_any(text_lower, SCENE_KEYWORDS):
        return "scene_description", 0.85

    if use_llm:
        settings = Settings()
        if settings.nvidia_api_key:
            llm_result = _classify_with_llm(user_input, settings)
            if llm_result is not None and llm_result[0] in _VALID_LLM_TASKS:
                return llm_result

    return "chat", 0.5


def get_intent(user_input: str, use_llm: bool = True) -> str:
    """Map detected task to a high-level route: 'exit', 'vision', or 'chat'."""
    task, _score = detect_task(user_input, use_llm=use_llm)
    if task == "exit":
        return "exit"
    if task in ("navigation_check", "scene_description"):
        return "vision"
    return "chat"
