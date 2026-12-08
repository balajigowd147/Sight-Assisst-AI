import inspect
import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache

from config import Settings
from image_loader import assess_frame_quality

LOOK_AT_CAMERA_TOOL = {
    "type": "function",
    "function": {
        "name": "look_at_camera",
        "description": (
            "Capture a live camera frame and inspect the user's surroundings for obstacles, "
            "hazards, signs, text, or visual questions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The visual question or navigation check to evaluate from the camera frame.",
                }
            },
            "required": ["question"],
        },
    },
}

_EXIT_KEYWORDS = {"stop", "exit", "quit", "goodbye", "sleep"}

_FOLLOWUP_PHRASES = (
    "which side",
    "repeat",
    "what did you say",
    "tell me more",
    "explain",
)

_VISION_KEYWORDS = {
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


def _matches_any(text_lower: str, phrases) -> bool:
    return any(re.search(rf"\b{re.escape(p)}\b", text_lower) for p in phrases)


def _call_analyze_fn(analyze_fn, frame, question: str, backend: str):
    sig = inspect.signature(analyze_fn)
    params = sig.parameters
    if "backend" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        return analyze_fn(frame, user_question=question, backend=backend)
    return analyze_fn(frame, user_question=question)


def _extract_tool_question(tool_call, fallback: str) -> str:
    raw_args = getattr(getattr(tool_call, "function", None), "arguments", None)
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict) and parsed.get("question"):
                return str(parsed["question"])
        except json.JSONDecodeError:
            pass
    elif isinstance(raw_args, dict) and raw_args.get("question"):
        return str(raw_args["question"])
    return fallback


def _execute_vision_tool(
    question: str,
    user_text: str,
    memory: SessionMemory | None,
    capture_fn,
    analyze_fn,
    backend: str,
    settings: Settings,
) -> tuple[str, str]:
    frame = capture_fn()
    if frame is None:
        return "vision", "Camera error. Cannot capture image."

    ok, quality_msg = assess_frame_quality(
        frame,
        min_brightness=settings.min_brightness,
        min_blur_variance=settings.min_blur_variance,
    )
    if not ok:
        return "vision", quality_msg

    nav_resp = _call_analyze_fn(analyze_fn, frame, question, backend)
    if memory is not None:
        memory.update_scene(nav_resp.guidance)
        memory.add_turn(user_text, nav_resp.guidance)

    return "vision", nav_resp.format_for_speech()


def _build_agent_messages(user_text: str, memory: SessionMemory | None) -> list[dict[str, str]]:
    system_parts = [
        "You are Sight Assist, an assistive AI companion for a blind person. "
        "Keep answers concise and suitable for spoken audio. "
        "Only call look_at_camera when fresh visual information from the camera is needed; "
        "if the question can be answered from the last seen scene summary or conversation history, "
        "answer directly without calling look_at_camera."
    ]
    if memory and memory.last_scene_summary:
        system_parts.append(f"Last seen scene summary: {memory.last_scene_summary}")

    messages: list[dict[str, str]] = [{"role": "system", "content": "\n\n".join(system_parts)}]
    if memory and memory.history:
        for prev_user, prev_assistant in memory.history:
            messages.append({"role": "user", "content": prev_user})
            messages.append({"role": "assistant", "content": prev_assistant})
    messages.append({"role": "user", "content": user_text})
    return messages


def run_agent_turn(
    user_text: str,
    memory: SessionMemory,
    capture_fn,
    analyze_fn,
    backend: str = "auto",
    settings: Settings | None = None,
) -> tuple[str, str]:
    """Route a user turn using tool calling (nvidia/openai) or local keyword fallback."""
    cleaned_text = user_text.strip() if user_text else ""
    if not cleaned_text:
        return "chat", "I'm here. How can I help you navigate or chat?"

    if _matches_any(cleaned_text.lower(), _EXIT_KEYWORDS):
        return "exit", "Stopping assistant. Goodbye."

    if settings is None:
        settings = Settings()

    resolved_backend = settings.backend if backend == "auto" else backend

    if resolved_backend in ("nvidia", "openai"):
        messages = _build_agent_messages(cleaned_text, memory)
        try:
            import openai

            if resolved_backend == "nvidia":
                resolved_key = settings.nvidia_api_key or os.getenv("NVIDIA_API_KEY", "")
                client = openai.OpenAI(
                    base_url=settings.nvidia_base_url,
                    api_key=resolved_key if resolved_key else None,
                )
                model_name = settings.nvidia_chat_model
            else:
                resolved_key = settings.openai_api_key or os.getenv("OPENAI_API_KEY", "")
                client = openai.OpenAI(api_key=resolved_key if resolved_key else None)
                model_name = "gpt-4o-mini"

            resp = client.chat.completions.create(
                model=model_name,
                messages=messages,
                tools=[LOOK_AT_CAMERA_TOOL],
                tool_choice="auto",
            )
            message = resp.choices[0].message
            tool_calls = getattr(message, "tool_calls", None) or []
            look_call = next(
                (
                    tc
                    for tc in tool_calls
                    if getattr(getattr(tc, "function", None), "name", None) == "look_at_camera"
                ),
                None,
            )
            if look_call is not None:
                question = _extract_tool_question(look_call, cleaned_text)
                return _execute_vision_tool(
                    question,
                    cleaned_text,
                    memory,
                    capture_fn,
                    analyze_fn,
                    resolved_backend,
                    settings,
                )

            reply_text = (getattr(message, "content", None) or "").strip()
            if not reply_text:
                reply_text = "I understand. How can I assist you further?"
            if memory is not None:
                memory.add_turn(cleaned_text, reply_text)
            return "chat", reply_text
        except Exception as e:
            err_reply = f"I am here to help you. ({resolved_backend.upper()} error: {e})"
            if memory is not None:
                memory.add_turn(cleaned_text, err_reply)
            return "chat", err_reply

    # Offline / non-tool-calling fallback (local, gemini)
    text_lower = cleaned_text.lower()
    if not _matches_any(text_lower, _FOLLOWUP_PHRASES) and _matches_any(
        text_lower, _VISION_KEYWORDS
    ):
        return _execute_vision_tool(
            cleaned_text,
            cleaned_text,
            memory,
            capture_fn,
            analyze_fn,
            resolved_backend,
            settings,
        )

    reply = chat_response(cleaned_text, memory=memory, backend=resolved_backend)
    return "chat", reply
