import sys
from unittest.mock import MagicMock, patch

from PIL import Image

from schemas import NavigationResponse
from Text_Generation.Text_Generation import analyze_scene, image_description


def test_analyze_scene_gemini_backend(monkeypatch):
    json_response_str = '{"hazard_level": "danger", "guidance": "Step back, vehicle approaching.", "obstacles": ["car"], "confidence": "high"}'

    class MockGeminiResponse:
        text = json_response_str

    class MockModels:
        def generate_content(self, model, contents):
            return MockGeminiResponse()

    class MockClient:
        def __init__(self, api_key=None):
            self.models = MockModels()

    mock_genai = MagicMock(Client=MockClient)
    monkeypatch.setitem(sys.modules, "google", MagicMock(genai=mock_genai))

    img = Image.new("RGB", (50, 50), color="red")
    resp = analyze_scene(img, user_question="Can I cross?", backend="gemini", api_key="test-key")
    assert resp.hazard_level == "danger"
    assert resp.guidance == "Step back, vehicle approaching."
    assert resp.obstacles == ["car"]
    assert resp.confidence == "high"


def test_analyze_scene_openai_backend(monkeypatch):
    json_response_str = '{"hazard_level": "caution", "guidance": "Doorway ahead to your left.", "obstacles": ["door"], "confidence": "medium"}'

    mock_message = MagicMock()
    mock_message.content = json_response_str
    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    class MockCompletions:
        def create(self, **kwargs):
            return mock_response

    class MockChat:
        completions = MockCompletions()

    class MockOpenAIClient:
        def __init__(self, api_key=None):
            self.chat = MockChat()

    monkeypatch.setitem(sys.modules, "openai", MagicMock(OpenAI=MockOpenAIClient))

    img = Image.new("RGB", (50, 50), color="blue")
    resp = analyze_scene(img, backend="openai", api_key="test-key")
    assert resp.hazard_level == "caution"
    assert resp.guidance == "Doorway ahead to your left."
    assert resp.obstacles == ["door"]
    assert resp.confidence == "medium"


def test_analyze_scene_nvidia_mock(monkeypatch):
    monkeypatch.delenv("NVIDIA_VISION_MODEL", raising=False)
    monkeypatch.delenv("NVIDIA_BASE_URL", raising=False)
    mock_message = MagicMock()
    mock_message.content = (
        '{"hazard_level": "danger", "guidance": "Stairs directly ahead.", '
        '"obstacles": ["stairs"], "confidence": "high"}'
    )
    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    class MockCompletions:
        def create(self, **kwargs):
            assert kwargs["model"] == "meta/llama-3.2-11b-vision-instruct"
            return mock_response

    class MockChat:
        completions = MockCompletions()

    class MockOpenAIClient:
        def __init__(self, base_url=None, api_key=None):
            assert base_url == "https://integrate.api.nvidia.com/v1"
            self.chat = MockChat()

    monkeypatch.setitem(sys.modules, "openai", MagicMock(OpenAI=MockOpenAIClient))

    img = Image.new("RGB", (50, 50), color="blue")
    resp = analyze_scene(img, backend="nvidia", api_key="test-nv-key")
    assert resp.hazard_level == "danger"
    assert resp.guidance == "Stairs directly ahead."
    assert resp.obstacles == ["stairs"]
    assert resp.confidence == "high"


def test_image_description_formatting(monkeypatch):
    mock_nav = NavigationResponse(hazard_level="danger", guidance="Obstacle in center.")

    with patch(
        "Text_Generation.Text_Generation.analyze_scene", return_value=mock_nav
    ) as mock_analyze:
        img = Image.new("RGB", (50, 50), color="green")
        speech_text = image_description(img, user_question="Any hazard?")
        mock_analyze.assert_called_once_with(img, user_question="Any hazard?", backend="auto")
        assert speech_text == "Stop. Obstacle in center."
