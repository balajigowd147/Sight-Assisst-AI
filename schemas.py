import json
from dataclasses import dataclass, field
from typing import Literal, List

@dataclass
class NavigationResponse:
    hazard_level: Literal["safe", "caution", "danger"] = "caution"
    guidance: str = "Please proceed with caution."
    obstacles: List[str] = field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"

    @classmethod
    def from_json(cls, raw: str) -> "NavigationResponse":
        if not raw or not isinstance(raw, str):
            return cls(
                hazard_level="caution",
                guidance="Please proceed with caution.",
                obstacles=[],
                confidence="low"
            )
        
        clean_raw = raw.strip()
        if clean_raw.startswith("```"):
            lines = clean_raw.splitlines()
            if lines:
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            clean_raw = "\n".join(lines).strip()

        try:
            data = json.loads(clean_raw)
            if not isinstance(data, dict):
                raise ValueError("JSON root is not an object")
            
            hazard_level = data.get("hazard_level", "caution")
            if hazard_level not in ("safe", "caution", "danger"):
                hazard_level = "caution"

            guidance = data.get("guidance", "Please proceed with caution.")
            if not isinstance(guidance, str):
                guidance = str(guidance)

            obstacles = data.get("obstacles", [])
            if not isinstance(obstacles, list):
                obstacles = [str(obstacles)] if obstacles else []
            else:
                obstacles = [str(o) for o in obstacles]

            confidence = data.get("confidence", "medium")
            if confidence not in ("high", "medium", "low"):
                confidence = "medium"

            return cls(
                hazard_level=hazard_level,
                guidance=guidance,
                obstacles=obstacles,
                confidence=confidence
            )
        except Exception:
            return cls(
                hazard_level="caution",
                guidance=raw.strip() if raw.strip() else "Please proceed with caution.",
                obstacles=[],
                confidence="low"
            )

    def format_for_speech(self) -> str:
        text = self.guidance.strip()
        if self.hazard_level == "danger":
            if not text.lower().startswith("stop"):
                return f"Stop. {text}"
            return text
        elif self.hazard_level == "caution":
            if not text.lower().startswith("caution"):
                return f"Caution. {text}"
            return text
        else:
            return text
