import os
from dataclasses import dataclass, field
from functools import lru_cache

from config import Settings


@dataclass
class SessionMemory:
    last_scene_summary: str | None = None
    history: list[tuple[str, str]] = field(default_factory=list)

    def add_turn(self, user_msg: str, assistant_msg: str):
        self.history.append((user_msg, assistant_msg))
        if len(self.history) > 5:
            self.history = self.history[-5:]

    def update_scene(self, summary: str):
        self.last_scene_summary = summary


@lru_cache(maxsize=2)
def _load_chat_pipeline(device: str = "auto"):
    import torch
    from transformers import pipeline

    if device == "cuda" or (device == "auto" and torch.cuda.is_available()):
        dev = 0
    else:
        dev = -1
    return pipeline("text2text-generation", model="google/flan-t5-base", device=dev)


def chat_response(
    text: str,
    memory: SessionMemory | None = None,
    backend: str = "auto",
    api_key: str | None = None,
) -> str:
    if not text or not text.strip():
        return "I'm here. How can I help you navigate or chat?"

    user_text = text.strip()

    if backend == "auto":
        settings = Settings()
        backend = settings.backend

    # Build context from memory
    context_parts = ["You are an assistive AI companion for a blind person."]
    if memory:
        if memory.last_scene_summary:
            context_parts.append(f"Last seen scene summary: {memory.last_scene_summary}")
        if memory.history:
            history_str = "\n".join([f"User: {u}\nAssistant: {a}" for u, a in memory.history])
            context_parts.append(f"Recent conversation:\n{history_str}")

    context_parts.append(f"User: {user_text}")
    prompt_text = "\n\n".join(context_parts)

    response_text = ""

    if backend == "gemini":
        resolved_key = api_key or os.getenv("GEMINI_API_KEY", "")
        try:
            from google import genai

            client = genai.Client(api_key=resolved_key if resolved_key else None)
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=[prompt_text])
            response_text = resp.text
        except Exception as e:
            try:
                import google.generativeai as gai

                if resolved_key:
                    gai.configure(api_key=resolved_key)
                gmodel = gai.GenerativeModel("gemini-1.5-flash")
                resp = gmodel.generate_content(prompt_text)
                response_text = resp.text
            except Exception:
                response_text = f"I am here to help you. (Gemini error: {e})"

    elif backend == "nvidia":
        settings = Settings()
        resolved_key = api_key or settings.nvidia_api_key
        try:
            import openai

            client = openai.OpenAI(
                base_url=settings.nvidia_base_url,
                api_key=resolved_key if resolved_key else None,
            )
            resp = client.chat.completions.create(
                model=settings.nvidia_chat_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistive AI companion for a blind person.",
                    },
                    {"role": "user", "content": prompt_text},
                ],
            )
            response_text = resp.choices[0].message.content
        except Exception as e:
            response_text = f"I am here to help you. (NVIDIA error: {e})"

    elif backend == "openai":
        resolved_key = api_key or os.getenv("OPENAI_API_KEY", "")
        try:
            import openai

            client = openai.OpenAI(api_key=resolved_key if resolved_key else None)
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistive AI companion for a blind person.",
                    },
                    {"role": "user", "content": prompt_text},
                ],
            )
            response_text = resp.choices[0].message.content
        except Exception as e:
            response_text = f"I am here to help you. (OpenAI error: {e})"

    else:  # local (flan-t5)
        try:
            pipe = _load_chat_pipeline()
            res = pipe(prompt_text, max_length=128)
            if isinstance(res, list) and len(res) > 0 and "generated_text" in res[0]:
                response_text = res[0]["generated_text"]
            else:
                response_text = str(res)
        except Exception as e:
            response_text = f"I am here and listening. (Local model error: {e})"

    if not response_text or not response_text.strip():
        response_text = "I understand. How can I assist you further?"

    if memory:
        memory.add_turn(user_text, response_text)

    return response_text.strip()
