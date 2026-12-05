import sys
import pytest
from unittest.mock import MagicMock, patch
from Vocals_Generation.speech import speak

def test_speak_disabled_prints_to_console(capsys):
    speak("Hello world", enabled=False)
    captured = capsys.readouterr()
    assert "[Assistant]: Hello world" in captured.out

def test_speak_tts_mode_none_prints_to_console(capsys):
    speak("Hello world", enabled=True, tts_mode="none")
    captured = capsys.readouterr()
    assert "[Assistant]: Hello world" in captured.out

def test_speak_edge_fallback_to_pyttsx3():
    with patch("Vocals_Generation.speech._speak_edge", return_value=False) as mock_edge, \
         patch("Vocals_Generation.speech._speak_pyttsx3", return_value=True) as mock_pyttsx3:
        
        speak("Caution ahead", enabled=True, tts_mode="edge")
        mock_edge.assert_called_once_with("Caution ahead")
        mock_pyttsx3.assert_called_once_with("Caution ahead")

def test_speak_audio_hardware_missing_fallback_to_console(capsys):
    with patch("Vocals_Generation.speech._speak_edge", return_value=False), \
         patch("Vocals_Generation.speech._speak_pyttsx3", return_value=False):
        
        speak("No audio hardware available", enabled=True, tts_mode="edge")
        captured = capsys.readouterr()
        assert "[Assistant]: No audio hardware available" in captured.out

def test_speak_pyttsx3_mode():
    with patch("Vocals_Generation.speech._speak_pyttsx3", return_value=True) as mock_pyttsx3:
        speak("Pyttsx3 test", enabled=True, tts_mode="pyttsx3")
        mock_pyttsx3.assert_called_once_with("Pyttsx3 test")
