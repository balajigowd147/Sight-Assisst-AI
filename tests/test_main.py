from unittest.mock import patch

import numpy as np

from chat_model import SessionMemory
from main import handle_user_turn, parse_args, run_voice_loop
from schemas import NavigationResponse


def test_parse_args_defaults():
    args = parse_args([])
    assert args.image is None
    assert args.prompt is None
    assert args.backend == "auto"
    assert args.tts == "edge"
    assert args.no_tts is False
    assert args.watch is False
    assert args.watch_interval == 2.5


def test_parse_args_custom():
    args = parse_args(
        [
            "--image",
            "test.jpg",
            "--prompt",
            "What is ahead?",
            "--backend",
            "gemini",
            "--no-tts",
            "--watch",
            "--watch-interval",
            "1.5",
        ]
    )
    assert args.image == "test.jpg"
    assert args.prompt == "What is ahead?"
    assert args.backend == "gemini"
    assert args.no_tts is True
    assert args.watch is True
    assert args.watch_interval == 1.5


@patch("main.speak")
def test_handle_user_turn_exit(mock_speak):
    intent, reply = handle_user_turn("stop assistant", tts_enabled=False, tts_mode="none")
    assert intent == "exit"
    assert reply == "Stopping assistant. Goodbye."
    mock_speak.assert_called_once_with(
        "Stopping assistant. Goodbye.", enabled=False, tts_mode="none"
    )


@patch("main.speak")
@patch("main.analyze_scene")
@patch("chat_model.assess_frame_quality", return_value=(True, "Image quality is acceptable."))
def test_handle_user_turn_vision(mock_quality, mock_analyze, mock_speak):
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
@patch("chat_model.chat_response", return_value="I am doing well, thank you!")
def test_handle_user_turn_chat(mock_chat, mock_speak):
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


@patch("main.speak")
@patch("chat_model.chat_response")
@patch("main.analyze_scene")
@patch("chat_model.assess_frame_quality", return_value=(True, "Image quality is acceptable."))
@patch("main.capture_image")
@patch("main.listen_command")
@patch("main.listen_wake_up")
def test_run_voice_loop_multiturn_shared_memory_and_exit(
    mock_wake,
    mock_cmd,
    mock_capture,
    mock_quality,
    mock_analyze,
    mock_chat,
    mock_speak,
):
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    mock_capture.return_value = img
    mock_analyze.return_value = NavigationResponse(
        hazard_level="caution",
        guidance="Chair on your left.",
        obstacles=["chair"],
        confidence="high",
    )
    mock_chat.return_value = "The chair is on your left."
    mock_wake.side_effect = [False, True]
    mock_cmd.side_effect = ["What is in front of me?", "which side is it on?", "sleep"]

    memory = SessionMemory()
    run_voice_loop(
        memory=memory,
        tts_enabled=False,
        tts_mode="none",
        backend="local",
        max_wake_cycles=2,
    )

    mock_speak.assert_any_call("Yes, I'm listening.", enabled=False, tts_mode="none")
    mock_capture.assert_called_once()
    mock_analyze.assert_called_once_with(
        img, user_question="What is in front of me?", backend="local"
    )
    assert mock_chat.call_count == 1
    assert mock_chat.call_args.kwargs["memory"] is memory
    assert memory.last_scene_summary == "Chair on your left."
    mock_speak.assert_any_call("Stopping assistant. Goodbye.", enabled=False, tts_mode="none")


@patch("main.speak")
@patch("chat_model.chat_response", return_value="I'm doing great.")
@patch("main.listen_command")
@patch("main.listen_wake_up", return_value=True)
def test_run_voice_loop_exits_after_three_empty_timeouts(
    mock_wake, mock_cmd, mock_chat, mock_speak
):
    # Two empty timeouts, a valid turn (resets counter), then three consecutive empty timeouts.
    mock_cmd.side_effect = ["", "", "tell me more", "", "", ""]

    memory = SessionMemory()
    run_voice_loop(
        memory=memory,
        tts_enabled=False,
        tts_mode="none",
        backend="local",
        max_wake_cycles=1,
    )

    mock_speak.assert_any_call("Yes, I'm listening.", enabled=False, tts_mode="none")
    assert mock_cmd.call_count == 6
    mock_chat.assert_called_once_with("tell me more", memory=memory, backend="local")


def test_parse_args_no_wake():
    args = parse_args(["--no-wake"])
    assert args.no_wake is True


@patch("main.speak")
@patch("chat_model.chat_response", return_value="Goodbye.")
@patch("main.listen_command", return_value="exit")
@patch("main.listen_wake_up")
def test_run_voice_loop_clean_exit_on_exit(mock_wake, mock_cmd, mock_chat, mock_speak):
    memory = SessionMemory()
    run_voice_loop(
        memory=memory,
        tts_enabled=False,
        tts_mode="none",
        backend="local",
        no_wake=True,
    )
    mock_wake.assert_not_called()
    mock_cmd.assert_called_once()
    mock_speak.assert_any_call("Stopping assistant. Goodbye.", enabled=False, tts_mode="none")


def test_speech_speak_prints_when_enabled(capsys):
    from Vocals_Generation.speech import speak
    with patch("Vocals_Generation.speech._speak_edge", return_value=True):
        speak("Testing TTS print", enabled=True, tts_mode="edge")
    captured = capsys.readouterr()
    assert "[Assistant]: Testing TTS print" in captured.out

