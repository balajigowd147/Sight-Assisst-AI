import os
from dataclasses import dataclass, field
from typing import Literal

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


@dataclass
class Settings:
    backend: Literal["gemini", "openai", "local"] = field(
        default_factory=lambda: os.getenv(
            "SIGHT_ASSIST_BACKEND",
            "gemini"
            if os.getenv("GEMINI_API_KEY")
            else ("openai" if os.getenv("OPENAI_API_KEY") else "local"),
        )
    )
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    tts_mode: Literal["edge", "pyttsx3", "none"] = field(
        default_factory=lambda: os.getenv("SIGHT_ASSIST_TTS", "edge")
    )
    min_brightness: float = field(
        default_factory=lambda: float(os.getenv("SIGHT_ASSIST_MIN_BRIGHTNESS", "20.0"))
    )
    min_blur_variance: float = field(
        default_factory=lambda: float(os.getenv("SIGHT_ASSIST_MIN_BLUR", "25.0"))
    )
