import base64
import io
import json
import os
from functools import lru_cache

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from config import Settings
from image_loader import to_pil_image
from schemas import NavigationResponse

MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"


@lru_cache(maxsize=2)
def _load_vlm(device: str = "auto"):
    is_cuda = torch.cuda.is_available() and device != "cpu"
    torch_dtype = torch.float16 if is_cuda else torch.float32
    device_map = "auto" if is_cuda else "cpu"

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch_dtype,
        device_map=device_map,
        attn_implementation="eager",
        trust_remote_code=True,
    )
    processor = AutoProcessor.from_pretrained(
        MODEL_NAME, min_pixels=256 * 28 * 28, max_pixels=320 * 28 * 28
    )
    return model, processor


def analyze_scene(
    image, user_question: str | None = None, backend: str = "auto", api_key: str | None = None
) -> NavigationResponse:
    pil_image = to_pil_image(image)

    if backend == "auto":
        settings = Settings()
        backend = settings.backend

    base_prompt = (
        "You are an assistive AI for a blind person. Analyze the scene and prioritize navigation hazards "
        "such as stairs, curbs, vehicles, doorways, and obstacles ahead, left, or right.\n"
        "Return valid JSON ONLY with the following keys:\n"
        '- "hazard_level": "safe" | "caution" | "danger"\n'
        '- "guidance": 1-2 concise sentences for safe navigation\n'
        '- "obstacles": list of detected obstacles (strings)\n'
        '- "confidence": "high" | "medium" | "low"\n'
    )

    if user_question and user_question.strip():
        prompt_text = f"{base_prompt}\nUser Question: {user_question.strip()}"
    else:
        prompt_text = f"{base_prompt}\nDescribe the scene for safe navigation."

    raw_text = ""

    if backend == "gemini":
        resolved_key = api_key or os.getenv("GEMINI_API_KEY", "")
        try:
            from google import genai

            client = genai.Client(api_key=resolved_key if resolved_key else None)
            response = client.models.generate_content(
                model="gemini-2.5-flash", contents=[pil_image, prompt_text]
            )
            raw_text = response.text
        except Exception as e:
            try:
                import google.generativeai as gai

                if resolved_key:
                    gai.configure(api_key=resolved_key)
                gmodel = gai.GenerativeModel("gemini-1.5-flash")
                response = gmodel.generate_content([pil_image, prompt_text])
                raw_text = response.text
            except Exception:
                raw_text = json.dumps(
                    {
                        "hazard_level": "caution",
                        "guidance": f"Gemini backend error: {e!s}",
                        "obstacles": [],
                        "confidence": "low",
                    }
                )

    elif backend == "nvidia":
        settings = Settings()
        resolved_key = api_key or settings.nvidia_api_key
        try:
            import openai

            client = openai.OpenAI(
                base_url=settings.nvidia_base_url,
                api_key=resolved_key if resolved_key else None,
            )
            buffered = io.BytesIO()
            pil_image.save(buffered, format="JPEG")
            base64_image = base64.b64encode(buffered.getvalue()).decode("utf-8")

            response = client.chat.completions.create(
                model=settings.nvidia_vision_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt_text},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                            },
                        ],
                    }
                ],
            )
            raw_text = response.choices[0].message.content
        except Exception as e:
            raw_text = json.dumps(
                {
                    "hazard_level": "caution",
                    "guidance": f"NVIDIA backend error: {e!s}",
                    "obstacles": [],
                    "confidence": "low",
                }
            )

    elif backend == "openai":
        resolved_key = api_key or os.getenv("OPENAI_API_KEY", "")
        try:
            import openai

            client = openai.OpenAI(api_key=resolved_key if resolved_key else None)
            buffered = io.BytesIO()
            pil_image.save(buffered, format="JPEG")
            base64_image = base64.b64encode(buffered.getvalue()).decode("utf-8")

            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt_text},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                            },
                        ],
                    }
                ],
            )
            raw_text = response.choices[0].message.content
        except Exception as e:
            raw_text = json.dumps(
                {
                    "hazard_level": "caution",
                    "guidance": f"OpenAI backend error: {e!s}",
                    "obstacles": [],
                    "confidence": "low",
                }
            )

    else:  # local
        try:
            model, processor = _load_vlm()
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_image},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            text_input = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            target_device = (
                model.device
                if hasattr(model, "device")
                else ("cuda" if torch.cuda.is_available() else "cpu")
            )

            inputs = processor(
                text=[text_input], images=[pil_image], padding=True, return_tensors="pt"
            ).to(target_device)

            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs, max_new_tokens=100, do_sample=False, use_cache=True
                )
            generated_text = processor.decode(generated_ids[0], skip_special_tokens=True)
            raw_text = generated_text.split("assistant")[-1].strip()
        except Exception as e:
            raw_text = json.dumps(
                {
                    "hazard_level": "caution",
                    "guidance": f"Local VLM error: {e!s}",
                    "obstacles": [],
                    "confidence": "low",
                }
            )

    return NavigationResponse.from_json(raw_text)


def image_description(image, user_question: str | None = None) -> str:
    nav_resp = analyze_scene(image, user_question=user_question, backend="auto")
    return nav_resp.format_for_speech()
