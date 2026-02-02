"""
TalentScout - Sentiment / emotion analysis module.
Uses Hugging Face pretrained pipeline (no fine-tuning) on conversation history.
"""

from transformers import pipeline

# Lazy-loaded pipeline (emotion classification)
_emotion_pipeline = None


def _get_pipeline():
    """Load emotion classification pipeline once and reuse."""
    global _emotion_pipeline
    if _emotion_pipeline is None:
        _emotion_pipeline = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,
        )
    return _emotion_pipeline


def analyze_emotion(text: str) -> list[dict]:
    """
    Run emotion analysis on a single text string.
    Returns list of emotion labels with scores (from the pipeline).
    """
    if not (text and text.strip()):
        return []
    pipe = _get_pipeline()
    text = text.strip()
    # Ask tokenizer for its max length (fallback to 512)
    max_len = getattr(getattr(pipe, "tokenizer", None), "model_max_length", 512) or 512
    try:
        # Use truncation so very long inputs won't cause indexing errors
        result = pipe(text, top_k=None, truncation=True, max_length=max_len)
    except Exception:
        # As a safe fallback, reduce input size and try again
        short_text = text[:2000]
        result = pipe(short_text, top_k=None, truncation=True, max_length=max_len)

    if isinstance(result, list) and len(result) > 0 and isinstance(result[0], list):
        return result[0]
    return result if isinstance(result, list) else [result]


def get_dominant_emotion(emotion_results: list[dict]) -> str:
    """From pipeline output (label + score), return the dominant emotion label."""
    if not emotion_results:
        return "neutral"
    best = max(emotion_results, key=lambda x: x.get("score", 0))
    return best.get("label", "neutral")


def analyze_conversation(messages: list[dict]) -> dict:
    """
    Run emotion analysis on the full conversation (user + assistant messages).
    Concatenates all text and also returns per-message dominant emotions,
    then computes an overall dominant emotion.
    Returns dict with keys: overall_emotion, overall_scores, message_emotions.
    """
    full_text_parts = []
    message_emotions = []

    for msg in messages:
        role = msg.get("role", "")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        full_text_parts.append(content)
        # Truncate very long messages for pipeline (max length limits)
        chunk = content[:2000] if len(content) > 2000 else content
        emotions = analyze_emotion(chunk)
        dominant = get_dominant_emotion(emotions)
        message_emotions.append({"role": role, "emotion": dominant, "scores": emotions})

    if not full_text_parts:
        return {
            "overall_emotion": "neutral",
            "overall_scores": [],
            "message_emotions": [],
        }

    # Overall: concatenate and run once (sample if too long)
    full_text = " ".join(full_text_parts)
    if len(full_text) > 4000:
        full_text = full_text[:4000] + " " + full_text[-500:]
    overall_results = analyze_emotion(full_text)

    return {
        "overall_emotion": get_dominant_emotion(overall_results),
        "overall_scores": overall_results,
        "message_emotions": message_emotions,
    }
