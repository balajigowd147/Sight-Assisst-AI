import sys
from unittest.mock import MagicMock, patch

from chat_model import SessionMemory, chat_response


def test_session_memory_bounds():
    mem = SessionMemory()
    for i in range(10):
        mem.add_turn(f"user {i}", f"assistant {i}")

    assert len(mem.history) == 5
    assert mem.history[0] == ("user 5", "assistant 5")
    assert mem.history[-1] == ("user 9", "assistant 9")


def test_chat_response_empty_input():
    mem = SessionMemory()
    resp = chat_response("", memory=mem)
    assert "I'm here" in resp

    resp_spaces = "   "
    resp2 = chat_response(resp_spaces, memory=mem)
    assert "I'm here" in resp2


def test_scene_context_injection_in_prompt(monkeypatch):
    captured_contents = []

    class MockGeminiResponse:
        text = "Yes, number 42."

    class MockModels:
        def generate_content(self, model, contents):
            captured_contents.extend(contents)
            return MockGeminiResponse()

    class MockClient:
        def __init__(self, api_key=None):
            self.models = MockModels()

    mock_genai = MagicMock(Client=MockClient)
    monkeypatch.setitem(sys.modules, "google", MagicMock(genai=mock_genai))

    mem = SessionMemory()
    mem.update_scene("Crosswalk ahead with red bus.")
    mem.add_turn("Is the bus stopping?", "Yes, it is.")

    reply = chat_response(
        "what number was on that bus?", memory=mem, backend="gemini", api_key="test-key"
    )
    assert reply == "Yes, number 42."
    assert len(captured_contents) == 1
    prompt = captured_contents[0]
    assert "Last seen scene summary: Crosswalk ahead with red bus." in prompt
    assert "Recent conversation:" in prompt
    assert "User: Is the bus stopping?" in prompt
    assert "Assistant: Yes, it is." in prompt
    assert "User: what number was on that bus?" in prompt


def test_chat_response_openai_mock(monkeypatch):
    mock_message = MagicMock()
    mock_message.content = "It is sunny and 22 degrees."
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

    mem = SessionMemory()
    reply = chat_response(
        "How's the weather outside?", memory=mem, backend="openai", api_key="test-key"
    )
    assert reply == "It is sunny and 22 degrees."
    assert len(mem.history) == 1
    assert mem.history[0] == ("How's the weather outside?", "It is sunny and 22 degrees.")


def test_chat_response_nvidia_mock(monkeypatch):
    mock_message = MagicMock()
    mock_message.content = "There is a crosswalk 10 meters ahead."
    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    class MockCompletions:
        def create(self, **kwargs):
            assert kwargs["model"] == "nvidia/nemotron-3.5-lightning-30b-a3b"
            return mock_response

    class MockChat:
        completions = MockCompletions()

    class MockOpenAIClient:
        def __init__(self, base_url=None, api_key=None):
            assert base_url == "https://integrate.api.nvidia.com/v1"
            self.chat = MockChat()

    monkeypatch.setitem(sys.modules, "openai", MagicMock(OpenAI=MockOpenAIClient))

    mem = SessionMemory()
    reply = chat_response("Where is the crosswalk?", memory=mem, backend="nvidia", api_key="test-nv")
    assert reply == "There is a crosswalk 10 meters ahead."
    assert len(mem.history) == 1


def test_chat_response_local_mock(monkeypatch):
    mock_pipe = MagicMock()
    mock_pipe.return_value = [{"generated_text": "I am your local assistant."}]

    with patch("chat_model._load_chat_pipeline", return_value=mock_pipe):
        mem = SessionMemory()
        reply = chat_response("Hello local model", memory=mem, backend="local")
        assert reply == "I am your local assistant."
