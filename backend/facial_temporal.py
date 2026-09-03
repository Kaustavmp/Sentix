from collections import defaultdict, deque

from .utils import clip_intensity, intensity_to_severity


EMOTIONS = ["anger", "fear", "joy", "sadness", "neutral"]
_SESSION_FACE_HISTORY = defaultdict(lambda: deque(maxlen=8))


def _map_face_label(label):
    normalized = (label or "neutral").lower()
    return {
        "angry": "anger",
        "happy": "joy",
        "sad": "sadness",
        "surprise": "joy",
        "disgust": "anger",
        "fear": "fear",
        "neutral": "neutral",
    }.get(normalized, "neutral")


def _normalize_face_scores(scores):
    normalized = {emotion: 0.0 for emotion in EMOTIONS}
    for label, value in (scores or {}).items():
        mapped = _map_face_label(label)
        normalized[mapped] += float(value or 0.0)

    total = sum(normalized.values())
    if total > 1.5:
        normalized = {emotion: value / total for emotion, value in normalized.items()}

    return {emotion: clip_intensity(value) for emotion, value in normalized.items()}


def smooth_facial_emotion_sequence(session_id, observations):
    """Smooth a short per-message face trajectory plus recent session context."""
    observations = observations or []
    history = _SESSION_FACE_HISTORY[session_id or "default"]

    for observation in observations:
        dominant = _map_face_label(observation.get("dominant"))
        scores = _normalize_face_scores(observation.get("scores"))
        if not any(scores.values()):
            scores[dominant] = 1.0
        history.append(scores)

    if not history:
        return None

    smoothed = {emotion: 0.0 for emotion in EMOTIONS}
    total_weight = 0.0
    for index, scores in enumerate(history):
        weight = 1.0 + index * 0.15
        total_weight += weight
        for emotion in EMOTIONS:
            smoothed[emotion] += scores.get(emotion, 0.0) * weight

    smoothed = {
        emotion: clip_intensity(value / max(total_weight, 1.0))
        for emotion, value in smoothed.items()
    }
    dominant = max(smoothed, key=smoothed.get)
    intensity = smoothed[dominant]

    return {
        "primary": dominant,
        "severity": intensity_to_severity(intensity),
        "intensity": round(intensity, 3),
        "confidence": round(intensity, 3),
        "all": {emotion: round(value, 3) for emotion, value in smoothed.items()},
        "frames": len(observations),
        "history": len(history),
    }
