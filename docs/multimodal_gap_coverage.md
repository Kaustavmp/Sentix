# Multimodal Gap Coverage

This implementation moves Sentix from prompt-only affect conditioning to a modular multimodal pipeline:

- Text emotion: `backend/emotion_detector.py`
- Temporal face emotion: `backend/facial_temporal.py`
- Speech emotion recognition: `backend/audio_emotion.py`
- Sign/gesture landmarks: `backend/asl_recognizer.py`
- Confidence-weighted fusion: `backend/fusion.py`

## Implemented Research Gaps

1. Late-stage prompt injection fusion
   - Replaced the single facial-emotion string path with `fuse_emotions()`, which combines text, temporal face, and audio emotion vectors by confidence-weighted late fusion.
   - The prompt receives the fused emotion plus structured modality metadata and conflict policy.

2. Single-frame facial emotion
   - The frontend sends a short burst of webcam frames per chat turn.
   - The backend smooths those observations with recent session history to preserve expression trajectory.

3. Missing prosodic/paralinguistic channel
   - `audio_emotion.py` extracts RMS energy, zero-crossing rate, pitch statistics, pause ratio, spectral centroid, and rolloff.
   - A heuristic classifier runs now; setting `SER_MODEL_PATH` to a trained `joblib` classifier upgrades the same interface.

4. Missing Deaf/HoH or non-verbal accessibility channel
   - Signing mode captures MediaPipe Hands landmarks in the browser and sends only coordinate sequences.
   - `/asl` and `/chat` can classify a small isolated-sign vocabulary without sending raw video.

5. No conflict-resolution strategy
   - `fusion.py` detects incongruence, such as neutral text with distressed face/audio signals.
   - The prompt instructs the LLM to respond gently and tentatively instead of silently averaging away the conflict.

6. No dataset/benchmark evaluation
   - `backend/evaluation.py` provides accuracy, macro-F1, and confusion matrix helpers for benchmark CSV outputs.
   - Recommended datasets: RAVDESS, CREMA-D, TESS for SER; WLASL subset or a recorded fixed vocabulary for isolated signs.

7. Privacy/on-device processing not addressed
   - Sign recognition sends landmarks, not raw signing video.
   - Gesture control runs client-side.
   - Audio/face are still sent to the backend for inference, so the report should state retention policy and compare local vs. backend inference tradeoffs.

8. No empathy evaluation metric
   - Add a user study with a 5-point perceived empathy Likert scale, plus optional EPITOME-style empathy scoring.
   - Run ablations: text only, text+face, text+audio, text+face+audio, text+face+audio+sign.

9. Latency/scalability unexamined
   - The pipeline now has separable modules, so per-modality timing can be logged independently.
   - For production, run audio/face inference asynchronously or behind workers; the current Flask route remains suitable for a semester demo.

## Suggested Ablation Table

| Condition | Accuracy/F1 | Empathy score | Median latency |
| --- | ---: | ---: | ---: |
| Text only | TBD | TBD | TBD |
| Text + temporal face | TBD | TBD | TBD |
| Text + audio | TBD | TBD | TBD |
| Text + face + audio | TBD | TBD | TBD |
| Full accessibility mode | TBD | TBD | TBD |
