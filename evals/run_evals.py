import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from image_loader import assess_frame_quality  # noqa: E402
from schemas import NavigationResponse  # noqa: E402
from intent_detection import get_intent  # noqa: E402


def _make_synthetic_image(brightness: int, blur_variance: float) -> np.ndarray:
    """Create a synthetic grayscale-equivalent BGR image with controlled brightness and sharpness."""
    img = np.full((120, 120, 3), brightness, dtype=np.uint8)
    if blur_variance > 25.0:
        # Add high-frequency checkerboard pattern to raise Laplacian variance
        img[::2, ::2] = min(255, brightness + 80)
        img[1::2, 1::2] = max(0, brightness - 80)
    return img


def run_evals() -> int:
    scenes_path = Path(__file__).resolve().parent / "sample_scenes.json"
    with open(scenes_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    passed = 0
    failed = 0

    for case in cases:
        name = case["name"]
        ctype = case["type"]

        if ctype == "frame_quality":
            img = _make_synthetic_image(case["brightness"], case["blur_variance"])
            ok, msg = assess_frame_quality(img)
            if ok == case["expected_ok"] and case["expected_substring"].lower() in msg.lower():
                passed += 1
                print(f"[PASS] {name}")
            else:
                failed += 1
                print(f"[FAIL] {name}: got ok={ok}, msg={msg!r}")

        elif ctype == "navigation_response":
            resp = NavigationResponse.from_json(case["raw_json"])
            spoken = resp.format_for_speech()
            if spoken.startswith(case["expected_prefix"]):
                passed += 1
                print(f"[PASS] {name}")
            else:
                failed += 1
                print(f"[FAIL] {name}: got spoken={spoken!r}")

        elif ctype == "intent":
            intent = get_intent(case["text"])
            if intent == case["expected_intent"]:
                passed += 1
                print(f"[PASS] {name}")
            else:
                failed += 1
                print(f"[FAIL] {name}: got intent={intent!r}")

        else:
            failed += 1
            print(f"[FAIL] {name}: unknown eval type {ctype!r}")

    print(f"\nEval summary: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(run_evals())
