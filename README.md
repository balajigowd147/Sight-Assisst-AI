# Sight Assist AI

An assistive vision and voice navigation companion for blind and visually impaired users.

## Features
- **Scene Analysis (`Text_Generation/Text_Generation.py`)**: Structured `NavigationResponse` (`hazard_level`, `guidance`, `obstacles`, `confidence`) with support for `gemini` (`gemini-2.5-flash`), `openai` (`gpt-4o-mini`), and `local` (`Qwen/Qwen2.5-VL-3B-Instruct`).
- **Conversational Memory (`chat_model.py`)**: `SessionMemory` tracks the latest scene summary and the last 5 conversation turns, injecting context into `gemini`, `openai`, or `local` (`google/flan-t5-base`).
- **Frame Quality Guardrails (`image_loader.py`)**: Rejects dark or blurry frames before inference.
- **Speech Synthesis (`Vocals_Generation/speech.py`)**: Uses `edge_tts` (`en-US-AriaNeural`) with automatic fallback to `pyttsx3` and console output.

## Quickstart

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

Run with a static image:
```bash
python main.py --image test_image.jpg --prompt "What is ahead?" --backend auto --no-tts
```

## Testing & Evals

```bash
ruff check .
pytest -v
python evals/run_evals.py
```
