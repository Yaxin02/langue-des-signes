"""Suivi de la main et reconnaissance du geste avec MediaPipe.

En mode VIDEO, le modèle réutilise la main de l'image précédente :
c'est le landmark tracking demandé par le projet.
"""

import os

os.environ.setdefault("GLOG_minloglevel", "2")

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options as base_options_lib

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "gesture_recognizer.task"


class HandRecognizer:
    """Détecte une main, ses 21 points, et le nom du geste."""

    def __init__(self, model_path=MODEL_PATH):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Modèle introuvable : {self.model_path}. "
                "Le fichier models/gesture_recognizer.task doit rester dans le projet."
            )
        self.recognizer = None
        self.timestamp_ms = 0
        self._open()

    def _open(self):
        options = vision.GestureRecognizerOptions(
            base_options=base_options_lib.BaseOptions(
                model_asset_path=str(self.model_path)
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.recognizer = vision.GestureRecognizer.create_from_options(options)
        self.timestamp_ms = 0

    def reset(self):
        """Nouveau flux (caméra ou vidéo) : le temps du tracker repart de zéro."""
        self.close()
        self._open()

    def close(self):
        if self.recognizer is not None:
            self.recognizer.close()
            self.recognizer = None

    def detect(self, frame_bgr):
        """Analyse une image BGR. Retourne None s'il n'y a pas de main."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self.timestamp_ms += 33
        result = self.recognizer.recognize_for_video(mp_image, self.timestamp_ms)
        if not result.hand_landmarks:
            return None

        landmarks = result.hand_landmarks[0]
        height, width = frame_bgr.shape[:2]
        points = []
        for point in landmarks:
            x = min(max(int(point.x * width), 0), width - 1)
            y = min(max(int(point.y * height), 0), height - 1)
            points.append((x, y))

        gesture = None
        score = 0.0
        if result.gestures and result.gestures[0]:
            top = max(result.gestures[0], key=lambda item: item.score)
            gesture = top.category_name or top.display_name
            score = float(top.score)

        hand_name = ""
        if result.handedness and result.handedness[0]:
            hand_name = result.handedness[0][0].category_name or ""

        return {
            "points": points,
            "landmarks": [
                (float(point.x), float(point.y), float(point.z)) for point in landmarks
            ],
            "wrist_x": float(landmarks[0].x),
            "gesture": gesture,
            "score": score,
            "hand": hand_name,
        }
