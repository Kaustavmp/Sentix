from .utils import clip_intensity


def recognize_asl_sequence(sequence):
    """Recognize a small isolated-sign vocabulary from MediaPipe landmarks."""
    frames = _normalize_sequence(sequence)
    if not frames:
        return _result("", [], 0.0, "empty_sequence")

    last = frames[-1]
    motion = _wrist_motion(frames)
    gesture = _classify_hand_pose(last)

    if motion > 0.12 and gesture == "open_palm":
        return _result("hello", ["HELLO"], 0.72, "wave_open_palm")
    if gesture == "thumbs_up":
        return _result("yes", ["YES"], 0.7, "thumbs_up")
    if gesture == "open_palm":
        return _result("stop", ["STOP"], 0.66, "open_palm")
    if gesture == "fist":
        return _result("help", ["HELP"], 0.58, "closed_fist")
    if gesture == "pointing":
        return _result("you", ["YOU"], 0.55, "index_point")

    return _result("", [], 0.0, "unknown_pose")


def _result(text, glosses, confidence, reason):
    return {
        "text": text,
        "glosses": glosses,
        "confidence": round(clip_intensity(confidence), 3),
        "reason": reason,
    }


def _normalize_sequence(sequence):
    frames = []
    for frame in sequence or []:
        landmarks = None
        if isinstance(frame, dict):
            hands = frame.get("hands") or frame.get("landmarks") or []
            if hands and isinstance(hands[0], dict):
                landmarks = hands
            elif hands and isinstance(hands[0], list):
                landmarks = hands[0]
        elif isinstance(frame, list) and frame:
            landmarks = frame[0] if isinstance(frame[0], list) else frame

        if landmarks and len(landmarks) >= 21:
            frames.append([
                {
                    "x": float(point.get("x", 0.0) if isinstance(point, dict) else point[0]),
                    "y": float(point.get("y", 0.0) if isinstance(point, dict) else point[1]),
                    "z": float(point.get("z", 0.0) if isinstance(point, dict) and "z" in point else 0.0),
                }
                for point in landmarks[:21]
            ])
    return frames


def _is_extended(hand, tip, pip):
    return hand[tip]["y"] < hand[pip]["y"]


def _classify_hand_pose(hand):
    index = _is_extended(hand, 8, 6)
    middle = _is_extended(hand, 12, 10)
    ring = _is_extended(hand, 16, 14)
    pinky = _is_extended(hand, 20, 18)
    thumb_up = hand[4]["y"] < hand[3]["y"] < hand[2]["y"]
    thumb_side = abs(hand[4]["x"] - hand[2]["x"]) > 0.08

    extended_count = sum([index, middle, ring, pinky])
    if extended_count >= 4 and thumb_side:
        return "open_palm"
    if thumb_up and extended_count == 0:
        return "thumbs_up"
    if extended_count == 0:
        return "fist"
    if index and not any([middle, ring, pinky]):
        return "pointing"
    return "unknown"


def _wrist_motion(frames):
    if len(frames) < 5:
        return 0.0
    xs = [frame[0]["x"] for frame in frames[-20:]]
    return max(xs) - min(xs)
