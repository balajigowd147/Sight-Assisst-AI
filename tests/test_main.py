from unittest.mock import patch

import numpy as np

from chat_model import SessionMemory
from main import handle_user_turn, parse_args
from schemas import NavigationResponse


def test_parse_args_defaults():
    args = parse_args([])
    assert args.image is None
    assert args.prompt is None
    assert args.backend == "auto"
    assert args.tts == "edge"
    assert args.no_tts is False


def test_parse_args_custom():
    args = parse_args(
        ["--image", "test.jpg", "--prompt", "What is ahead?", "--backend", "gemini", "--no-tts"]
    )
    assert args.image == "test.jpg"
    assert args.prompt == "What is ahead?"
    assert args.backend == "gemini"
    assert args.no_tts is True


@patch("main.speak")
def test_handle_user_turn_exit(mock_speak):
    intent, reply = handle_user_turn("stop assistant", tts_enabled=False, tts_mode="none")
    assert intent == "exit"
    assert "Goodbye" in reply
    mock_speak.assert_called_once()


@patch("main.speak")
@patch("main.analyze_scene")
@patch("main.assess_frame_quality", return_value=(True, "Image quality is acceptable."))
@patch("main.get_intent", return_value="vision")
def test_handle_user_turn_vision(mock_intent, mock_quality, mock_analyze, mock_speak):
    mock_analyze.return_value = NavigationResponse(
        hazard_level="danger",
        guidance="Stairs ahead.",
        obstacles=["stairs"],
        confidence="high",
    )
    memory = SessionMemory()
    img = np.zeros((64, 64, 3), dtype=np.uint8)

    intent, reply = handle_user_turn(
        "What is in front of me?",
        img=img,
        memory=memory,
        tts_enabled=False,
        tts_mode="none",
        backend="local",
    )

    assert intent == "vision"
    assert reply == "Stop. Stairs ahead."
    mock_analyze.assert_called_once_with(
        img, user_question="What is in front of me?", backend="local"
    )
    assert memory.last_scene_summary == "Stairs ahead."
    assert len(memory.history) == 1
    mock_speak.assert_called_once_with("Stop. Stairs ahead.", enabled=False, tts_mode="none")


@patch("main.speak")
@patch("main.chat_response", return_value="I am doing well, thank you!")
@patch("main.get_intent", return_value="chat")
def test_handle_user_turn_chat(mock_intent, mock_chat, mock_speak):
    memory = SessionMemory()
    intent, reply = handle_user_turn(
        "How are you?",
        memory=memory,
        tts_enabled=False,
        tts_mode="none",
        backend="local",
    )
    assert intent == "chat"
    assert reply == "I am doing well, thank you!"
    mock_chat.assert_called_once_with("How are you?", memory=memory, backend="local")
    mock_speak.assert_called_once_with(
        "I am doing well, thank you!", enabled=False, tts_mode="none"
    )
