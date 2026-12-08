import sys
from unittest.mock import MagicMock, patch

import numpy as np

from chat_model import LOOK_AT_CAMERA_TOOL, SessionMemory, run_agent_turn
from config import Settings
from image_loader import frames_differ
from main import main, run_watch_loop
from schemas import NavigationResponse


def _make_sharp_frame(base_value: int) -> np.ndarray:
    frame = np.full((120, 120, 3), base_value, dtype=np.uint8)
    frame[::2, ::2] = min(255, base_value + 60)
    frame[1::2, 1::2] = max(0, base_value - 60)
    return frame


def test_frames_differ_identical_vs_changed():
    frame_a = np.full((100, 100, 3), 40, dtype=np.uint8)
    frame_a_copy = frame_a.copy()
    frame_b = np.full((100, 100, 3), 200, dtype=np.uint8)

    assert frames_differ(None, frame_a) is True
    assert frames_differ(frame_a, frame_a_copy) is False
    assert frames_differ(frame_a, frame_b) is True


def test_run_agent_turn_calls_look_at_camera_when_tool_emitted(monkeypatch):
    captured_kwargs = {}

    mock_fn = MagicMock()
    mock_fn.name = "look_at_camera"
    mock_fn.arguments = '{"question": "Are there stairs ahead?"}'
    mock_tool_call = MagicMock()
    mock_tool_call.function = mock_fn

    mock_message = MagicMock()
    mock_message.content = None
    mock_message.tool_calls = [mock_tool_call]
    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    class MockCompletions:
        def create(self, **kwargs):
            captured_kwargs.update(kwargs)
            return mock_response

    class MockChat:
        completions = MockCompletions()

    class MockOpenAIClient:
        def __init__(self, base_url=None, api_key=None):
            self.chat = MockChat()

    monkeypatch.setitem(sys.modules, "openai", MagicMock(OpenAI=MockOpenAIClient))

    sharp_frame = _make_sharp_frame(120)
    capture_fn = MagicMock(return_value=sharp_frame)
    analyze_fn = MagicMock(
        return_value=NavigationResponse(
            hazard_level="danger",
            guidance="Stairs directly ahead.",
            obstacles=["stairs"],
            confidence="high",
        )
    )
    memory = SessionMemory()
    settings = Settings(backend="nvidia", nvidia_api_key="test-nv-key")

    intent, reply = run_agent_turn(
        "Can I walk forward?",
        memory=memory,
        capture_fn=capture_fn,
        analyze_fn=analyze_fn,
        backend="nvidia",
        settings=settings,
    )

    assert intent == "vision"
    assert reply == "Stop. Stairs directly ahead."
    assert captured_kwargs["tools"] == [LOOK_AT_CAMERA_TOOL]
    capture_fn.assert_called_once()
    analyze_fn.assert_called_once_with(
        sharp_frame, user_question="Are there stairs ahead?", backend="nvidia"
    )
    assert memory.last_scene_summary == "Stairs directly ahead."
    assert memory.history == [("Can I walk forward?", "Stairs directly ahead.")]


def test_run_agent_turn_answers_from_memory_without_camera_when_no_tool_call(monkeypatch):
    captured_messages = []

    mock_message = MagicMock()
    mock_message.content = "The chair is on your left."
    mock_message.tool_calls = []
    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    class MockCompletions:
        def create(self, **kwargs):
            captured_messages.extend(kwargs["messages"])
            return mock_response

    class MockChat:
        completions = MockCompletions()

    class MockOpenAIClient:
        def __init__(self, api_key=None):
            self.chat = MockChat()

    monkeypatch.setitem(sys.modules, "openai", MagicMock(OpenAI=MockOpenAIClient))

    capture_fn = MagicMock()
    analyze_fn = MagicMock()
    memory = SessionMemory(
        last_scene_summary="A wooden chair is on your left.",
        history=[("What is in front of me?", "A wooden chair is on your left.")],
    )
    settings = Settings(backend="openai", openai_api_key="test-openai-key")

    intent, reply = run_agent_turn(
        "Which side was the chair on?",
        memory=memory,
        capture_fn=capture_fn,
        analyze_fn=analyze_fn,
        backend="openai",
        settings=settings,
    )

    assert intent == "chat"
    assert reply == "The chair is on your left."
    capture_fn.assert_not_called()
    analyze_fn.assert_not_called()
    assert any("A wooden chair is on your left." in m["content"] for m in captured_messages)
    assert memory.history[-1] == ("Which side was the chair on?", "The chair is on your left.")


@patch("main.time.sleep")
@patch("main.speak")
@patch("main.analyze_scene")
@patch("main.capture_image")
def test_run_watch_loop_silent_on_safe_and_speaks_on_danger(
    mock_capture, mock_analyze, mock_speak, mock_sleep
):
    safe_frame = _make_sharp_frame(80)
    danger_frame = _make_sharp_frame(200)
    mock_capture.side_effect = [safe_frame, danger_frame]
    mock_analyze.side_effect = [
        NavigationResponse(
            hazard_level="safe",
            guidance="Path ahead is clear.",
            obstacles=[],
            confidence="high",
        ),
        NavigationResponse(
            hazard_level="danger",
            guidance="Stairs directly ahead.",
            obstacles=["stairs"],
            confidence="high",
        ),
    ]

    run_watch_loop(
        settings=Settings(),
        backend="local",
        tts_enabled=False,
        tts_mode="none",
        interval=0.0,
        cooldown=5.0,
        max_iterations=2,
    )

    assert mock_analyze.call_count == 2
    mock_speak.assert_called_once_with("Stop. Stairs directly ahead.", enabled=False, tts_mode="none")


@patch("main.time.sleep")
@patch("main.speak")
@patch("main.analyze_scene")
@patch("main.capture_image")
def test_run_watch_loop_skips_unchanged_frames(
    mock_capture, mock_analyze, mock_speak, mock_sleep
):
    frame = _make_sharp_frame(120)
    mock_capture.side_effect = [frame, frame.copy()]
    mock_analyze.return_value = NavigationResponse(
        hazard_level="safe",
        guidance="Hallway clear.",
        obstacles=[],
        confidence="high",
    )

    run_watch_loop(
        settings=Settings(),
        backend="local",
        tts_enabled=False,
        tts_mode="none",
        interval=0.0,
        cooldown=5.0,
        max_iterations=2,
    )

    assert mock_analyze.call_count == 1
    mock_speak.assert_not_called()


@patch("main.run_watch_loop")
def test_main_watch_flag_invokes_watch_loop(mock_watch_loop):
    exit_code = main(["--watch", "--watch-interval", "1.2", "--backend", "local", "--no-tts"])
    assert exit_code == 0
    mock_watch_loop.assert_called_once()
    assert mock_watch_loop.call_args.kwargs["interval"] == 1.2
    assert mock_watch_loop.call_args.kwargs["backend"] == "local"
    assert mock_watch_loop.call_args.kwargs["tts_enabled"] is False


@patch("main.time.monotonic", side_effect=[10.0, 12.0, 16.0])
@patch("main.time.sleep")
@patch("main.speak")
@patch("main.analyze_scene")
@patch("main.capture_image")
def test_run_watch_loop_respects_cooldown(
    mock_capture, mock_analyze, mock_speak, mock_sleep, mock_monotonic
):
    mock_capture.side_effect = [
        _make_sharp_frame(70),
        _make_sharp_frame(140),
        _make_sharp_frame(210),
    ]
    mock_analyze.return_value = NavigationResponse(
        hazard_level="caution",
        guidance="Person ahead.",
        obstacles=["person"],
        confidence="high",
    )

    run_watch_loop(
        settings=Settings(),
        backend="local",
        tts_enabled=False,
        tts_mode="none",
        interval=0.0,
        cooldown=5.0,
        max_iterations=3,
    )

    assert mock_analyze.call_count == 3
    # Spoken at t=10.0, suppressed at t=12.0 (2s < 5s), spoken again at t=16.0 (6s >= 5s)
    assert mock_speak.call_count == 2


def test_run_agent_turn_exit_keywords():
    capture_fn = MagicMock()
    analyze_fn = MagicMock()
    memory = SessionMemory()

    for word in ("stop", "exit", "quit", "goodbye", "sleep"):
        intent, reply = run_agent_turn(
            word, memory=memory, capture_fn=capture_fn, analyze_fn=analyze_fn, backend="nvidia"
        )
        assert intent == "exit"
        assert reply == "Stopping assistant. Goodbye."

    capture_fn.assert_not_called()
    analyze_fn.assert_not_called()

