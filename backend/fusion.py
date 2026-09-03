from .utils import clip_intensity, intensity_to_severity


EMOTIONS = ["anger", "fear", "joy", "sadness", "neutral"]
DEFAULT_WEIGHTS = {
    "text": 0.45,
    "face": 0.25,
    "audio": 0.30,
}
DISTRESS_EMOTIONS = {"sadness", "fear", "anger"}


def _vector(emotion_info):
    if not emotion_info:
        return None

    raw = emotion_info.get("all") or {}
    vector = {emotion: clip_intensity(raw.get(emotion, 0.0)) for emotion in EMOTIONS}
    primary = emotion_info.get("primary")
    intensity = clip_intensity(emotion_info.get("intensity", 0.0))
    if primary in EMOTIONS and vector.get(primary, 0.0) < intensity:
        vector[primary] = intensity

    if not any(vector.values()):
        vector["neutral"] = 1.0
    return vector


def _confidence(emotion_info):
    if not emotion_info:
        return 0.0
    return clip_intensity(
        emotion_info.get("confidence", emotion_info.get("intensity", 0.0))
    )


def _dominant(vector):
    primary = max(vector, key=vector.get)
    intensity = clip_intensity(vector[primary])
    return primary, intensity


def _detect_conflict(text_info, face_info, audio_info):
    text_primary = (text_info or {}).get("primary", "neutral")
    text_intensity = clip_intensity((text_info or {}).get("intensity", 0.0))

    signals = []
    for name, info in (("face", face_info), ("audio", audio_info)):
        primary = (info or {}).get("primary")
        intensity = clip_intensity((info or {}).get("intensity", 0.0))
        if primary in DISTRESS_EMOTIONS and intensity >= 0.55:
            signals.append({"modality": name, "primary": primary, "intensity": round(intensity, 3)})

    if not signals:
        return {"detected": False, "signals": [], "policy": "none"}

    if text_primary in {"neutral", "joy"} or text_intensity < 0.4:
        return {
            "detected": True,
            "signals": signals,
            "policy": "hedged_support_for_incongruence",
            "summary": "Text appears neutral/positive while nonverbal cues suggest distress.",
        }

    if any(signal["primary"] != text_primary for signal in signals):
        return {
            "detected": True,
            "signals": signals,
            "policy": "acknowledge_uncertainty",
            "summary": "Modalities disagree about the dominant emotion.",
        }

    return {"detected": False, "signals": signals, "policy": "congruent_distress"}


def fuse_emotions(text_info, face_info=None, audio_info=None, weights=None):
    weights = weights or DEFAULT_WEIGHTS
    modalities = {
        "text": text_info,
        "face": face_info,
        "audio": audio_info,
    }

    fused = {emotion: 0.0 for emotion in EMOTIONS}
    total_weight = 0.0
    used = {}

    for name, info in modalities.items():
        vector = _vector(info)
        if vector is None:
            continue

        confidence = max(_confidence(info), 0.25)
        weight = weights.get(name, 0.0) * confidence
        if weight <= 0:
            continue

        total_weight += weight
        used[name] = {
            "primary": info.get("primary", "neutral"),
            "intensity": round(clip_intensity(info.get("intensity", 0.0)), 3),
            "confidence": round(confidence, 3),
            "weight": round(weight, 3),
        }
        for emotion in EMOTIONS:
            fused[emotion] += vector[emotion] * weight

    if total_weight <= 0:
        return text_info or {
            "primary": "neutral",
            "severity": intensity_to_severity(0.0),
            "intensity": 0.0,
            "all": {emotion: 0.0 for emotion in EMOTIONS},
        }

    fused = {
        emotion: clip_intensity(value / total_weight)
        for emotion, value in fused.items()
    }
    primary, intensity = _dominant(fused)
    conflict = _detect_conflict(text_info, face_info, audio_info)

    if conflict.get("detected"):
        distress_values = {emotion: fused.get(emotion, 0.0) for emotion in DISTRESS_EMOTIONS}
        distress_primary, distress_intensity = _dominant(distress_values)
        if distress_intensity >= intensity * 0.8:
            primary = distress_primary
            intensity = max(intensity, distress_intensity)

    return {
        "primary": primary,
        "severity": intensity_to_severity(intensity),
        "intensity": round(intensity, 3),
        "confidence": round(intensity, 3),
        "all": {emotion: round(value, 3) for emotion, value in fused.items()},
        "modalities": used,
        "fusion": {
            "method": "confidence_weighted_late_fusion",
            "weights": weights,
            "conflict": conflict,
        },
    }
