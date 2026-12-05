import argparse
import sys

from PIL import Image

from chat_model import SessionMemory, chat_response
from config import Settings
from image_loader import assess_frame_quality, capture_image
from intent_detection import EXIT_KEYWORDS, get_intent
from Text_Generation.Text_Generation import analyze_scene
from Vocals_Generation.speech import speak
from Voice_recorder import listen_command, listen_wake_up


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Sight Assist - Blind Navigation Assistant")
    parser.add_argument(
        "--image", type=str, default=None, help="Path to a static image file for testing"
    )
    parser.add_argument(
        "--prompt", type=str, default=None, help="Prompt question for the assistant"
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "gemini", "nvidia", "openai", "local"],
        default="auto",
        help="Inference backend",
    )
    parser.add_argument(
        "--tts", choices=["edge", "pyttsx3", "none"], default="edge", help="TTS synthesis engine"
    )
    parser.add_argument(
        "--no-tts", action="store_true", help="Disable audio synthesis (print to console only)"
    )
    return parser.parse_args(argv)


def handle_user_turn(
    text: str,
    img=None,
    memory: SessionMemory | None = None,
    settings: Settings | None = None,
    tts_enabled: bool = True,
    tts_mode: str = "edge",
    backend: str = "auto",
) -> tuple[str, str]:
    if settings is None:
        settings = Settings()

    user_text = text.strip() if text else ""
    text_lower = user_text.lower()

    if any(k in text_lower for k in EXIT_KEYWORDS):
        msg = "Assistant stopped. Goodbye!"
        print(f"[Assistant]: {msg}")
        speak(msg, enabled=tts_enabled, tts_mode=tts_mode)
        return "exit", msg

    intent = get_intent(user_text)

    if intent == "vision":
        if img is None:
            msg = "Camera error. Cannot capture image."
            speak(msg, enabled=tts_enabled, tts_mode=tts_mode)
            return "vision", msg

        ok, quality_msg = assess_frame_quality(
            img,
            min_brightness=settings.min_brightness,
            min_blur_variance=settings.min_blur_variance,
        )
        if not ok:
            speak(quality_msg, enabled=tts_enabled, tts_mode=tts_mode)
            return "vision", quality_msg

        nav_resp = analyze_scene(img, user_question=user_text, backend=backend)
        if memory is not None:
            memory.update_scene(nav_resp.guidance)
            memory.add_turn(user_text, nav_resp.guidance)

        spoken_reply = nav_resp.format_for_speech()
        speak(spoken_reply, enabled=tts_enabled, tts_mode=tts_mode)
        return "vision", spoken_reply

    else:
        reply = chat_response(user_text, memory=memory, backend=backend)
        speak(reply, enabled=tts_enabled, tts_mode=tts_mode)
        return "chat", reply


def main(argv=None):
    args = parse_args(argv)
    settings = Settings()
    memory = SessionMemory()

    tts_enabled = not args.no_tts
    tts_mode = "none" if args.no_tts else (args.tts or settings.tts_mode)
    backend = args.backend or settings.backend

    if args.image:
        try:
            pil_img = Image.open(args.image)
        except Exception as e:
            print(f"Error opening image file {args.image}: {e}")
            return 1

        prompt = args.prompt or "Describe the surroundings and any hazards in front of me."
        intent, reply = handle_user_turn(
            prompt,
            img=pil_img,
            memory=memory,
            settings=settings,
            tts_enabled=tts_enabled,
            tts_mode=tts_mode,
            backend=backend,
        )
        print(f"[{intent.upper()}]: {reply}")
        return 0

    print("Sight Assist is ready. Waiting for wake-up command...")
    while True:
        if listen_wake_up():
            speak("I am listening.", enabled=tts_enabled, tts_mode=tts_mode)
            while True:
                cmd = listen_command()
                if not cmd:
                    continue

                img = None
                intent_guess = get_intent(cmd)
                if intent_guess == "vision":
                    img = capture_image()

                intent, reply = handle_user_turn(
                    cmd,
                    img=img,
                    memory=memory,
                    settings=settings,
                    tts_enabled=tts_enabled,
                    tts_mode=tts_mode,
                    backend=backend,
                )

                if intent == "exit":
                    break


if __name__ == "__main__":
    sys.exit(main())
