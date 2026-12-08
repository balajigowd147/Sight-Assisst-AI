import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import sys
import time

from PIL import Image

from chat_model import SessionMemory, run_agent_turn
from config import Settings
from image_loader import assess_frame_quality, capture_image, frames_differ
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
    parser.add_argument(
        "--no-wake",
        action="store_true",
        help="Start listening immediately without waiting for wake-word",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Enable proactive continuous hazard monitoring mode",
    )
    parser.add_argument(
        "--watch-interval",
        type=float,
        default=2.5,
        help="Seconds between frame checks in --watch mode (default: 2.5)",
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
    if memory is None:
        memory = SessionMemory()

    capture_fn = (lambda: img) if img is not None else capture_image
    intent, reply = run_agent_turn(
        text,
        memory=memory,
        capture_fn=capture_fn,
        analyze_fn=analyze_scene,
        backend=backend,
        settings=settings,
    )
    speak(reply, enabled=tts_enabled, tts_mode=tts_mode)
    return intent, reply


def run_watch_loop(
    settings: Settings | None = None,
    backend: str = "auto",
    tts_enabled: bool = True,
    tts_mode: str = "edge",
    interval: float = 2.5,
    cooldown: float = 5.0,
    max_iterations: int | None = None,
) -> None:
    """Proactively monitor camera frames and speak only on caution/danger hazards."""
    if settings is None:
        settings = Settings()

    prev_frame = None
    last_alert_time: float | None = None
    iterations = 0

    print("Sight Assist watch mode active. Monitoring for hazards...")
    while max_iterations is None or iterations < max_iterations:
        iterations += 1
        try:
            frame = capture_image()
            if frame is not None and frames_differ(prev_frame, frame):
                prev_frame = frame
                ok, _quality_msg = assess_frame_quality(
                    frame,
                    min_brightness=settings.min_brightness,
                    min_blur_variance=settings.min_blur_variance,
                )
                if ok:
                    nav_resp = analyze_scene(
                        frame,
                        user_question="Check for immediate navigation hazards ahead.",
                        backend=backend,
                    )
                    if nav_resp.hazard_level in ("caution", "danger"):
                        now = time.monotonic()
                        if last_alert_time is None or (now - last_alert_time) >= cooldown:
                            speak(
                                nav_resp.format_for_speech(),
                                enabled=tts_enabled,
                                tts_mode=tts_mode,
                            )
                            last_alert_time = now

            if max_iterations is None or iterations < max_iterations:
                time.sleep(interval)
        except KeyboardInterrupt:
            break


def run_voice_loop(
    memory: SessionMemory | None = None,
    settings: Settings | None = None,
    tts_enabled: bool = True,
    tts_mode: str = "edge",
    backend: str = "auto",
    max_empty_commands: int = 3,
    max_wake_cycles: int | None = None,
    no_wake: bool = False,
) -> None:
    """Run the wake-word standby loop and continuous multi-turn voice session."""
    if settings is None:
        settings = Settings()
    if memory is None:
        memory = SessionMemory()

    cycles = 0
    while max_wake_cycles is None or cycles < max_wake_cycles:
        cycles += 1
        if no_wake and cycles == 1:
            woke = True
            print("Sight Assist is ready. Listening for command...")
        else:
            print("Sight Assist is ready. Waiting for wake-up command...")
            try:
                woke = listen_wake_up()
            except KeyboardInterrupt:
                break

        if not woke:
            continue

        if not (no_wake and cycles == 1):
            speak("Yes, I'm listening.", enabled=tts_enabled, tts_mode=tts_mode)
        empty_timeouts = 0

        while True:
            try:
                cmd = listen_command()
            except KeyboardInterrupt:
                return

            if not cmd or not cmd.strip():
                empty_timeouts += 1
                if empty_timeouts >= max_empty_commands:
                    print("No command detected. Returning to standby.")
                    break
                continue

            empty_timeouts = 0
            intent, _reply = handle_user_turn(
                cmd,
                memory=memory,
                settings=settings,
                tts_enabled=tts_enabled,
                tts_mode=tts_mode,
                backend=backend,
            )

            if intent == "exit":
                cmd_lower = cmd.lower()
                if "sleep" in cmd_lower:
                    break
                return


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

    if args.watch:
        run_watch_loop(
            settings=settings,
            backend=backend,
            tts_enabled=tts_enabled,
            tts_mode=tts_mode,
            interval=args.watch_interval,
        )
        return 0

    run_voice_loop(
        memory=memory,
        settings=settings,
        tts_enabled=tts_enabled,
        tts_mode=tts_mode,
        backend=backend,
        no_wake=args.no_wake,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
