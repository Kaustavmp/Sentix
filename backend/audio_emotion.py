import base64
import os
import tempfile
from pathlib import Path
from wave import open as wave_open

import joblib
import numpy as np

from .utils import clip_intensity, intensity_to_severity


EMOTIONS = ["anger", "fear", "joy", "sadness", "neutral"]
FEATURE_NAMES = [
    "duration",
    "rms_mean",
    "rms_std",
    "zcr_mean",
    "spectral_centroid_mean",
    "spectral_rolloff_mean",
    "pitch_mean",
    "pitch_std",
    "pitch_range",
    "pause_ratio",
    "speaking_rate_proxy",
]

BASE_DIR = Path(__file__).resolve().parents[1]
SER_MODEL_PATH = Path(os.getenv("SER_MODEL_PATH", BASE_DIR / "Model" / "ser_classifier.joblib"))
_ser_model = None
_ser_model_checked = False


def _empty_result(reason="missing_audio"):
    return {
        "primary": "neutral",
        "severity": intensity_to_severity(0.0),
        "intensity": 0.0,
        "confidence": 0.0,
        "all": {emotion: 0.0 for emotion in EMOTIONS},
        "features": {},
        "reason": reason,
    }


def _decode_audio(audio_b64):
    if not audio_b64:
        return b"", ""

    header = ""
    payload = audio_b64
    if "," in audio_b64:
        header, payload = audio_b64.split(",", 1)

    return base64.b64decode(payload), header


def _load_wav_native(raw_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name

    try:
        with wave_open(tmp_path, "rb") as wav:
            channels = wav.getnchannels()
            sample_rate = wav.getframerate()
            frames = wav.readframes(wav.getnframes())
            sample_width = wav.getsampwidth()

        dtype = np.int16 if sample_width == 2 else np.uint8
        audio = np.frombuffer(frames, dtype=dtype).astype(np.float32)
        if sample_width == 2:
            audio /= 32768.0
        else:
            audio = (audio - 128.0) / 128.0
        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1)
        return audio, sample_rate
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def _load_audio(raw_bytes, header):
    if not raw_bytes:
        raise ValueError("empty audio payload")

    if raw_bytes[:4] == b"RIFF":
        return _load_wav_native(raw_bytes)

    try:
        import librosa
    except Exception as exc:
        raise RuntimeError("librosa is required for non-WAV browser audio") from exc

    suffix = ".webm"
    if "wav" in header:
        suffix = ".wav"
    elif "ogg" in header:
        suffix = ".ogg"
    elif "mp4" in header:
        suffix = ".m4a"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name

    try:
        return librosa.load(tmp_path, sr=16000, mono=True)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def _extract_features(audio, sample_rate):
    try:
        import librosa
    except Exception:
        librosa = None

    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        raise ValueError("no samples after decoding")

    duration = float(audio.size / max(sample_rate, 1))
    rms_frame = _frame_rms(audio)
    rms_mean = float(np.mean(rms_frame))
    rms_std = float(np.std(rms_frame))
    zcr_mean = float(np.mean(np.abs(np.diff(np.signbit(audio)))))

    centroid_mean = 0.0
    rolloff_mean = 0.0
    pitch_mean = 0.0
    pitch_std = 0.0
    pitch_range = 0.0
    pause_ratio = 0.0

    if librosa is not None:
        zcr_mean = float(np.mean(librosa.feature.zero_crossing_rate(audio)))
        centroid_mean = float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sample_rate)))
        rolloff_mean = float(np.mean(librosa.feature.spectral_rolloff(y=audio, sr=sample_rate)))

        try:
            f0 = librosa.yin(audio, fmin=50, fmax=500, sr=sample_rate)
            f0 = f0[np.isfinite(f0)]
            if f0.size:
                pitch_mean = float(np.mean(f0))
                pitch_std = float(np.std(f0))
                pitch_range = float(np.percentile(f0, 90) - np.percentile(f0, 10))
        except Exception:
            pass

        try:
            intervals = librosa.effects.split(audio, top_db=28)
            voiced_samples = sum(end - start for start, end in intervals)
            pause_ratio = 1.0 - (voiced_samples / max(audio.size, 1))
        except Exception:
            pause_ratio = float(np.mean(rms_frame < max(rms_mean * 0.35, 0.01)))
    else:
        pause_ratio = float(np.mean(rms_frame < max(rms_mean * 0.35, 0.01)))

    speaking_rate_proxy = float((1.0 - pause_ratio) / max(duration, 0.1))

    return {
        "duration": duration,
        "rms_mean": rms_mean,
        "rms_std": rms_std,
        "zcr_mean": zcr_mean,
        "spectral_centroid_mean": centroid_mean,
        "spectral_rolloff_mean": rolloff_mean,
        "pitch_mean": pitch_mean,
        "pitch_std": pitch_std,
        "pitch_range": pitch_range,
        "pause_ratio": pause_ratio,
        "speaking_rate_proxy": speaking_rate_proxy,
    }


def _frame_rms(audio, frame_size=1024, hop=512):
    if audio.size < frame_size:
        return np.array([float(np.sqrt(np.mean(np.square(audio))))])

    values = []
    for start in range(0, audio.size - frame_size + 1, hop):
        frame = audio[start:start + frame_size]
        values.append(float(np.sqrt(np.mean(np.square(frame)))))
    return np.asarray(values, dtype=np.float32)


def _load_ser_model():
    global _ser_model_checked, _ser_model
    if _ser_model_checked:
        return _ser_model

    _ser_model_checked = True
    if SER_MODEL_PATH.exists():
        try:
            _ser_model = joblib.load(SER_MODEL_PATH)
        except Exception:
            _ser_model = None
    return _ser_model


def _predict_with_optional_model(features):
    model = _load_ser_model()
    if model is None:
        return None

    vector = np.asarray([[features[name] for name in FEATURE_NAMES]], dtype=np.float32)
    try:
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(vector)[0]
            labels = list(getattr(model, "classes_", EMOTIONS))
            scores = {emotion: 0.0 for emotion in EMOTIONS}
            for label, probability in zip(labels, probabilities):
                mapped = _map_label(str(label))
                scores[mapped] = max(scores.get(mapped, 0.0), float(probability))
            return scores

        label = _map_label(str(model.predict(vector)[0]))
        scores = {emotion: 0.05 for emotion in EMOTIONS}
        scores[label] = 0.8
        return scores
    except Exception:
        return None


def _map_label(label):
    normalized = label.lower()
    if normalized in {"happy", "happiness", "excited", "surprise"}:
        return "joy"
    if normalized in {"angry", "frustration", "frustrated"}:
        return "anger"
    if normalized in {"sad", "depressed"}:
        return "sadness"
    if normalized in {"scared", "anxiety", "anxious"}:
        return "fear"
    if normalized in EMOTIONS:
        return normalized
    return "neutral"


def _heuristic_scores(features):
    rms = min(features["rms_mean"] * 12.0, 1.0)
    rms_var = min(features["rms_std"] * 25.0, 1.0)
    pitch_var = min(features["pitch_std"] / 90.0, 1.0) if features["pitch_std"] else 0.0
    pitch_range = min(features["pitch_range"] / 240.0, 1.0) if features["pitch_range"] else 0.0
    roughness = min(features["zcr_mean"] * 18.0, 1.0)
    pause = min(max(features["pause_ratio"], 0.0), 1.0)
    centroid = min(features["spectral_centroid_mean"] / 3500.0, 1.0)

    anger = 0.18 + 0.35 * rms + 0.2 * roughness + 0.18 * centroid + 0.09 * rms_var
    fear = 0.12 + 0.3 * pitch_var + 0.23 * pitch_range + 0.18 * roughness + 0.12 * pause
    joy = 0.15 + 0.28 * rms + 0.28 * pitch_var + 0.18 * (1.0 - pause)
    sadness = 0.16 + 0.35 * pause + 0.24 * (1.0 - rms) + 0.18 * (1.0 - pitch_var)

    if features["duration"] < 0.6 or rms < 0.04:
        return {emotion: 0.0 for emotion in EMOTIONS} | {"neutral": 0.9}

    scores = {
        "anger": clip_intensity(anger),
        "fear": clip_intensity(fear),
        "joy": clip_intensity(joy),
        "sadness": clip_intensity(sadness),
    }
    dominant = max(scores, key=scores.get)
    if scores[dominant] < 0.45:
        scores["neutral"] = 0.65
    else:
        scores["neutral"] = max(0.05, 1.0 - scores[dominant])
    return scores


def detect_audio_emotion(audio_b64):
    try:
        raw_bytes, header = _decode_audio(audio_b64)
        audio, sample_rate = _load_audio(raw_bytes, header)
        features = _extract_features(audio, sample_rate)
    except Exception as exc:
        result = _empty_result("audio_decode_or_feature_error")
        result["error"] = str(exc)
        return result

    scores = _predict_with_optional_model(features) or _heuristic_scores(features)
    scores = {emotion: clip_intensity(scores.get(emotion, 0.0)) for emotion in EMOTIONS}
    dominant = max(scores, key=scores.get)
    intensity = scores[dominant]

    return {
        "primary": dominant,
        "severity": intensity_to_severity(intensity),
        "intensity": round(intensity, 3),
        "confidence": round(intensity, 3),
        "all": {emotion: round(value, 3) for emotion, value in scores.items()},
        "features": {name: round(float(value), 4) for name, value in features.items()},
        "model": "joblib" if _ser_model is not None else "heuristic_prosody",
    }
