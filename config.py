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
    backend: Literal["nvidia", "openai", "gemini", "local"] = field(
        default_factory=lambda: os.getenv(
            "SIGHT_ASSIST_BACKEND",
            "nvidia"
            if os.getenv("NVIDIA_API_KEY")
            else (
                "openai"
                if os.getenv("OPENAI_API_KEY")
                else ("gemini" if os.getenv("GEMINI_API_KEY") else "local")
            ),
        )
    )
    nvidia_api_key: str | None = field(default_factory=lambda: os.getenv("NVIDIA_API_KEY"))
    nvidia_base_url: str = field(
        default_factory=lambda: os.getenv(
            "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"
        )
    )
    nvidia_vision_model: str = field(
        default_factory=lambda: os.getenv(
            "NVIDIA_VISION_MODEL", "meta/llama-3.2-11b-vision-instruct"
        )
    )
    nvidia_chat_model: str = field(
        default_factory=lambda: os.getenv(
            "NVIDIA_CHAT_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"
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
