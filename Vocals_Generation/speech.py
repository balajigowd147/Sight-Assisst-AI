import os
import sys
import tempfile
import time
import asyncio

def _speak_pyttsx3(text: str) -> bool:
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
        return True
    except Exception:
        return False

def _speak_edge(text: str, voice: str = "en-US-AriaNeural") -> bool:
    temp_path = None
    try:
        import edge_tts
        temp_fd, temp_path = tempfile.mkstemp(suffix=".mp3")
        os.close(temp_fd)

        async def _synthesize():
            communicate = edge_tts.Communicate(text, voice)
            await communicate.save(temp_path)

        asyncio.run(_synthesize())

        import pygame
        pygame.mixer.init()
        pygame.mixer.music.load(temp_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.05)
        pygame.mixer.music.unload()
        return True
    except Exception:
        return False
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass

def speak(text: str, enabled: bool = True, tts_mode: str = "edge") -> None:
    if not enabled or tts_mode == "none":
        print(f"[Assistant]: {text}")
        return

    if tts_mode == "edge":
        success = _speak_edge(text)
        if not success:
            # Automatic fallback to pyttsx3
            fallback_success = _speak_pyttsx3(text)
            if not fallback_success:
                print(f"[Assistant]: {text}")
        return

    if tts_mode == "pyttsx3":
        success = _speak_pyttsx3(text)
        if not success:
            print(f"[Assistant]: {text}")
        return

    print(f"[Assistant]: {text}")
