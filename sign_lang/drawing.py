"""Dessine la main, la trajectoire du poignet et le texte sur l'image."""

import cv2
import numpy as np

# 21 points MediaPipe Hands : poignet, pouce, index, majeur, annulaire, auriculaire.
HAND_BONES = (
    (0, 1), (0, 5), (0, 17), (5, 9), (9, 13), (13, 17),
    (1, 2), (2, 3), (3, 4),
    (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
)


def draw_hand(frame, points, trajectory):
    """Squelette vert + trajectoire orange du poignet."""
    if points:
        for start, end in HAND_BONES:
            cv2.line(frame, points[start], points[end], (70, 170, 90), 2, cv2.LINE_AA)
        for index, point in enumerate(points):
            color = (40, 90, 230) if index == 0 else (30, 170, 255)
            radius = 6 if index == 0 else 4
            cv2.circle(frame, point, radius, color, -1, cv2.LINE_AA)
    if len(trajectory) >= 2:
        curve = np.array(trajectory, dtype=np.int32)
        cv2.polylines(frame, [curve], False, (40, 140, 255), 2, cv2.LINE_AA)
    return frame


def _text(frame, text, origin, scale, color, thick=2):
    cv2.putText(
        frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA
    )
    cv2.putText(
        frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA
    )


def annotate(frame, info):
    """Bandeau : mot en cours en haut, phrase en bas."""
    height, width = frame.shape[:2]
    word = info.get("candidate") or "—"
    if info.get("waiting_bonjour"):
        color = (0, 170, 255)
    elif info.get("added") or (word and word == _last_word(info)):
        color = (80, 200, 90)
    else:
        color = (255, 255, 255)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 78), (15, 18, 28), -1)
    cv2.rectangle(overlay, (0, height - 58), (width, height), (15, 18, 28), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    _text(frame, word, (16, 52), 1.3, color, 2)
    if info.get("fps"):
        _text(frame, f"{info['fps']} fps", (width - 120, 32), 0.55, (210, 210, 210), 1)
    sentence = info.get("sentence") or "La phrase s'écrit ici"
    if len(sentence) > 48:
        sentence = "…" + sentence[-47:]
    _text(frame, sentence, (16, height - 20), 0.7, (245, 245, 245), 1)
    return frame


def _last_word(info):
    sentence = (info.get("sentence") or "").strip()
    if not sentence:
        return ""
    return sentence.split()[-1]


def blank_frame(width=960, height=540, message="Ouvre la caméra ou une vidéo"):
    frame = np.full((height, width, 3), (22, 24, 32), dtype=np.uint8)
    _text(frame, message, (40, height // 2), 0.9, (230, 230, 230), 2)
    return frame
