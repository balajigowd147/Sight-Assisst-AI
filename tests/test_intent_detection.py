import sys
from unittest.mock import MagicMock

from intent_detection import detect_task, get_intent


def test_exit_keywords():
    for phrase in ("stop", "exit", "quit", "goodbye", "sleep", "go to sleep", "stop assistant"):
        task, score = detect_task(phrase, use_llm=False)
        assert task == "exit"
        assert score == 1.0
        assert get_intent(phrase, use_llm=False) == "exit"


def test_exit_word_boundary_does_not_match_substring():
    task, _ = detect_task("what is on my desktop?", use_llm=False)
    assert task != "exit"


def test_navigation_check_keywords():
    for phrase in (
        "can i walk now",
        "is it safe to move forward",
        "any obstacle ahead",
        "are there stairs in my path",
    ):
        task, score = detect_task(phrase, use_llm=False)
        assert task == "navigation_check"
        assert score >= 0.8
        assert get_intent(phrase, use_llm=False) == "vision"


def test_scene_description_keywords():
    for phrase in (
        "what is in front of me",
        "describe surroundings",
        "read this sign",
        "what do you see around me",
    ):
        task, score = detect_task(phrase, use_llm=False)
        assert task == "scene_description"
        assert score >= 0.8
        assert get_intent(phrase, use_llm=False) == "vision"


def test_followup_chat_phrases():
    for phrase in (
        "which side is it on?",
        "repeat that",
        "what did you say",
        "tell me more",
        "explain what you meant",
    ):
        task, score = detect_task(phrase, use_llm=False)
        assert task == "chat"
        assert score >= 0.8
        assert get_intent(phrase, use_llm=False) == "chat"


def test_ambiguous_query_without_llm_or_key(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    assert detect_task("is this okay?", use_llm=False) == ("chat", 0.5)
    assert detect_task("is this okay?", use_llm=True) == ("chat", 0.5)
    assert get_intent("is this okay?", use_llm=True) == "chat"


def test_ambiguous_query_with_mocked_nvidia_llm(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nvidia-key")
    monkeypatch.delenv("NVIDIA_BASE_URL", raising=False)

    captured = {}

    def make_mock_openai(label_to_return: str):
        mock_message = MagicMock()
        mock_message.content = label_to_return
        mock_choice = MagicMock()
        mock_choice.message = mock_message
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]

        class MockCompletions:
            def create(self, **kwargs):
                captured["model"] = kwargs["model"]
                return mock_response

        class MockChat:
            completions = MockCompletions()

        class MockOpenAIClient:
            def __init__(self, base_url=None, api_key=None):
                captured["base_url"] = base_url
                captured["api_key"] = api_key
                self.chat = MockChat()

        return MagicMock(OpenAI=MockOpenAIClient)

    monkeypatch.setitem(sys.modules, "openai", make_mock_openai("navigation_check"))
    task, score = detect_task("can i get through here?", use_llm=True)
    assert task == "navigation_check"
    assert score > 0.5
    assert captured["base_url"] == "https://integrate.api.nvidia.com/v1"
    assert captured["api_key"] == "test-nvidia-key"
    assert captured["model"] == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert get_intent("can i get through here?", use_llm=True) == "vision"

    monkeypatch.setitem(sys.modules, "openai", make_mock_openai("scene_description"))
    assert detect_task("what is happening?", use_llm=True)[0] == "scene_description"
    assert get_intent("what is happening?", use_llm=True) == "vision"

    monkeypatch.setitem(sys.modules, "openai", make_mock_openai("chat"))
    assert detect_task("how is the weather?", use_llm=True)[0] == "chat"
    assert get_intent("how is the weather?", use_llm=True) == "chat"


def test_ambiguous_query_llm_error_falls_back_to_chat(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nvidia-key")

    class FailingClient:
        def __init__(self, base_url=None, api_key=None):
            raise RuntimeError("network error")

    monkeypatch.setitem(sys.modules, "openai", MagicMock(OpenAI=FailingClient))
    assert detect_task("something ambiguous", use_llm=True) == ("chat", 0.5)
    assert get_intent("something ambiguous", use_llm=True) == "chat"
