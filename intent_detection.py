# from langchain_openai import ChatOpenAI
# from pydantic import BaseModel
# from typing import Literal
# from dotenv import load_dotenv

# load_dotenv()

# class Intent(BaseModel):
#     intent : Literal["vision","chat"]


# llm = ChatOpenAI(model="gpt-4o-mini",temperature=0)
# structured_llm = llm.with_structured_output(Intent)

# def get_intent(text):
#     prompt = f"""
#     Classify the user input into:
#     - vision (environment, objects, surroundings)
#     - chat (general conversation)

#     Input: {text}
#     """

#     result = structured_llm.invoke(prompt)

#     return result.intent


# print(get_intent("What is infront of me?"))

from functools import lru_cache

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity

    HAS_SKLEARN_ST = True
except ImportError:
    HAS_SKLEARN_ST = False


@lru_cache(maxsize=1)
def _load_embedder():
    if not HAS_SKLEARN_ST:
        return None
    try:
        return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        return None


task_examples = {
    "navigation_check": [
        "can i walk now",
        "is it safe to move",
        "can i go forward",
        "am i clear to step",
    ],
    "scene_description": [
        "what is in front of me",
        "describe surroundings",
        "what do you see",
        "what's around me",
    ],
    "chat": ["tell me a joke", "how are you", "what is AI"],
}

EXIT_KEYWORDS = {"stop", "exit", "quit", "goodbye"}


def _keyword_fallback(user_input: str):
    text_lower = user_input.strip().lower()
    if any(keyword in text_lower for keyword in EXIT_KEYWORDS):
        return "exit", 1.0

    if any(
        w in text_lower
        for w in [
            "walk",
            "move",
            "forward",
            "step",
            "safe",
            "front",
            "surroundings",
            "see",
            "around",
        ]
    ):
        if any(w in text_lower for w in ["walk", "move", "forward", "step", "safe"]):
            return "navigation_check", 0.8
        else:
            return "scene_description", 0.8
    return "chat", 0.5


def detect_task(user_input: str, use_embeddings: bool = True):
    if not user_input:
        return "chat", 0.0

    text_lower = user_input.strip().lower()
    if any(keyword in text_lower for keyword in EXIT_KEYWORDS):
        return "exit", 1.0

    if not use_embeddings:
        return _keyword_fallback(user_input)

    embedder = _load_embedder()
    if embedder is None or not HAS_SKLEARN_ST:
        return _keyword_fallback(user_input)

    try:
        task_embeddings = getattr(detect_task, "_task_embeddings", None)
        if task_embeddings is None:
            task_embeddings = {}
            for task, examples in task_examples.items():
                task_embeddings[task] = embedder.encode(examples)
            detect_task._task_embeddings = task_embeddings

        user_emb = embedder.encode([user_input])
        best_task = "chat"
        best_score = -1.0

        for task, embeddings in task_embeddings.items():
            scores = cosine_similarity(user_emb, embeddings)
            score = float(np.max(scores))
            if score > best_score:
                best_score = score
                best_task = task

        return best_task, best_score
    except Exception:
        return _keyword_fallback(user_input)


def get_intent(user_input: str, use_embeddings: bool = True):
    task, _score = detect_task(user_input, use_embeddings=use_embeddings)

    if task == "exit":
        return "exit"
    elif task in ["navigation_check", "scene_description"]:
        return "vision"
    else:
        return "chat"


# print(get_intent("is there any obstacle infront of me??"))
