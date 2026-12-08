from config import Settings
from schemas import NavigationResponse


def test_settings_backend_auto_detection(monkeypatch):
    monkeypatch.setenv("SIGHT_ASSIST_BACKEND", "openai")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = Settings()
    assert settings.backend == "openai"

    monkeypatch.delenv("SIGHT_ASSIST_BACKEND", raising=False)
    monkeypatch.setenv("NVIDIA_API_KEY", "fake-nvidia-key")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = Settings()
    assert settings.backend == "nvidia"

    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    settings = Settings()
    assert settings.backend == "openai"

    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    settings = Settings()
    assert settings.backend == "gemini"

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = Settings()
    assert settings.backend == "local"


def test_navigation_response_from_json_valid():
    valid_json = '{"hazard_level": "danger", "guidance": "Obstacle directly ahead", "obstacles": ["chair"], "confidence": "high"}'
    resp = NavigationResponse.from_json(valid_json)
    assert resp.hazard_level == "danger"
    assert resp.guidance == "Obstacle directly ahead"
    assert resp.obstacles == ["chair"]
    assert resp.confidence == "high"


def test_navigation_response_from_json_markdown_wrapped():
    wrapped_json = '```json\n{"hazard_level": "safe", "guidance": "Path clear", "obstacles": [], "confidence": "high"}\n```'
    resp = NavigationResponse.from_json(wrapped_json)
    assert resp.hazard_level == "safe"
    assert resp.guidance == "Path clear"
    assert resp.obstacles == []
    assert resp.confidence == "high"


def test_navigation_response_from_json_malformed():
    malformed = "This is not json at all."
    resp = NavigationResponse.from_json(malformed)
    assert resp.hazard_level == "caution"
    assert resp.guidance == malformed
    assert resp.obstacles == []
    assert resp.confidence == "low"


def test_format_for_speech():
    resp_danger = NavigationResponse(hazard_level="danger", guidance="Step back immediately")
    assert resp_danger.format_for_speech() == "Stop. Step back immediately"

    resp_danger_prefixed = NavigationResponse(hazard_level="danger", guidance="Stop. Step back")
    assert resp_danger_prefixed.format_for_speech() == "Stop. Step back"

    resp_danger_caution_prefixed = NavigationResponse(
        hazard_level="danger", guidance="Caution, obstacle ahead"
    )
    assert resp_danger_caution_prefixed.format_for_speech() == "Caution, obstacle ahead"

    resp_caution = NavigationResponse(hazard_level="caution", guidance="Uneven pavement")
    assert resp_caution.format_for_speech() == "Caution. Uneven pavement"

    resp_caution_prefixed = NavigationResponse(
        hazard_level="caution", guidance="Caution: wet floor"
    )
    assert resp_caution_prefixed.format_for_speech() == "Caution: wet floor"

    resp_caution_stop_prefixed = NavigationResponse(
        hazard_level="caution", guidance="Stop! Low ceiling"
    )
    assert resp_caution_stop_prefixed.format_for_speech() == "Stop! Low ceiling"

    resp_safe = NavigationResponse(hazard_level="safe", guidance="Path is clear")
    assert resp_safe.format_for_speech() == "Path is clear"
