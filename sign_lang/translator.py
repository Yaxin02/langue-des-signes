"""Transforme un geste tenu en mot, puis en phrase.

Chaque mot est une seule forme de main. On ne lit plus un déplacement
ni un cercle : la main immobile suffit. Les mots se mettent bout à bout
pour dire quelque chose, par exemple « Je Veux Faire Un Café ».
"""

from collections import deque
import time

from sign_lang.fingers import classify

# (code, emoji, mot, exemple). L'emoji est le geste lui-même.
_LEXICON = [
    ("bonjour", "🖐️", "Bonjour", "Doigts écartés"),
    ("aurevoir", "👋", "Au revoir", "Au revoir"),
    ("oui", "👍", "Oui", "Oui"),
    ("non", "👎", "Non", "Non"),
    ("accord", "👌", "D'accord", "D'accord"),
    ("stop", "✊", "Stop", "Stop"),
    ("merci", "✌️", "Merci", "Merci"),
    ("je", "☝️", "Je", "Index seul en haut"),
    ("toi", "👈", "Tu", "Tu"),
    ("vous", "✋", "Vous", "Doigts collés vers le haut"),
    ("elle", "👉", "Elle", "Index vers la droite"),
    ("veux", "🤞", "Veux", "Index et majeur collés"),
    ("faire", "🫳", "Faire", "Doigts vers le bas"),
    ("un", "🤛", "Un", "Auriculaire seul en haut"),
    ("prendre", "🫴", "Prendre", "Paume ouverte sur le côté"),
    ("dessous", "👇", "Ici", "Ici"),
    ("aime", "🤟", "Aime", "Je t'aime"),
    ("appelle", "🤙", "Appelle", "Appelle"),
    ("super", "🤘", "Bien", "Bien"),
    ("petit", "🤏", "Petit", "Petit"),
    ("cafe", "🤌", "Café", "Index et majeur vers le bas"),
]


VOCABULARY = [(code, emoji, word, meaning) for code, emoji, word, meaning in _LEXICON]

WORD_BY_CODE = {code: word for code, _emoji, word, _meaning in VOCABULARY}
SIGN_GUIDE = VOCABULARY

# Un geste est accepté s'il revient souvent dans les dernières images.
STABLE_WINDOW = 12
STABLE_NEEDED = 8
MIN_SCORE = 0.5

# « Bonjour » attend un peu, pour ne pas le confondre avec « au revoir ».
BONJOUR_DELAY = 0.9
HAND_GAP = 10

# Mouvement horizontal de la paume : amplitude et changements de direction.
WAVE_WINDOW = 18
WAVE_AMPLITUDE = 0.10
WAVE_TURNS = 2
IGNORED_GESTURES = {"", "None", "Unknown"}


class Stabilizer:
    """Garde le geste seulement s'il reste le même sur plusieurs images."""

    def __init__(self, window=STABLE_WINDOW, needed=STABLE_NEEDED):
        self.buf = deque(maxlen=window)
        self.needed = needed

    def push(self, label):
        self.buf.append(label)

    def stable(self):
        counts = {}
        for label in self.buf:
            if label is None:
                continue
            counts[label] = counts.get(label, 0) + 1
        if not counts:
            return None
        best, count = max(counts.items(), key=lambda item: item[1])
        if count >= self.needed:
            return best
        return None

    def reset(self):
        self.buf.clear()


class WaveDetector:
    """Repère un aller-retour horizontal du poignet (signe « au revoir »)."""

    def __init__(self):
        self.xs = deque(maxlen=WAVE_WINDOW)
        self.misses = 0

    def reset(self):
        self.xs.clear()
        self.misses = 0

    def update(self, wrist_x):
        if wrist_x is None:
            self.misses += 1
            if self.misses > 6:
                self.xs.clear()
            return False
        self.misses = 0
        self.xs.append(float(wrist_x))
        if len(self.xs) < 10:
            return False

        values = list(self.xs)
        amplitude = max(values) - min(values)
        if amplitude < WAVE_AMPLITUDE:
            return False

        turns = 0
        previous_sign = 0
        for older, newer in zip(values, values[1:]):
            delta = newer - older
            if abs(delta) < 0.008:
                continue
            sign = 1 if delta > 0 else -1
            if previous_sign and sign != previous_sign:
                turns += 1
            previous_sign = sign
        return turns >= WAVE_TURNS


class SignTranslator:
    """Construit la phrase à partir des gestes confirmés."""

    def __init__(self):
        self.stabilizer = Stabilizer()
        self.wave = WaveDetector()
        self.words = []
        self.families = []
        self.history = []
        self.latched = None
        self.latched_family = None
        self.pending_bonjour_at = None
        self.shown = ""
        self.hand_gap = 0

    def reset_tracking(self):
        """Oublie le suivi en cours, sans effacer la phrase."""
        self.stabilizer.reset()
        self.wave.reset()
        self.latched = None
        self.latched_family = None
        self.pending_bonjour_at = None
        self.shown = ""
        self.hand_gap = 0

    def clear_sentence(self):
        self.words.clear()
        self.families.clear()
        self.history.clear()

    def undo(self):
        if not self.words:
            return
        removed = self.words.pop()
        family = self.families.pop() if self.families else None
        if self.history:
            self.history.pop()
        # Tant que la même main reste levée, on ne réécrit pas le mot.
        self.latched = removed
        self.latched_family = family

    @property
    def sentence(self):
        return " ".join(self.words)

    def update(self, gesture, score, wrist_x, now, landmarks=None):
        """Met à jour l'état avec le geste d'une image.

        gesture : nom MediaPipe, ou None si aucune main.
        score : confiance entre 0 et 1.
        wrist_x : position horizontale du poignet, entre 0 et 1.
        now : temps en secondes (time.monotonic).
        landmarks : 21 points (x, y) normalisés, pour les signes en plus.
        """
        if gesture in IGNORED_GESTURES or score < MIN_SCORE:
            gesture = None
        hand_present = wrist_x is not None
        code = classify(landmarks, gesture) if hand_present else None
        if hand_present:
            self.stabilizer.push(code)
        stable = self.stabilizer.stable()
        waving = self.wave.update(wrist_x) and (stable == "bonjour" or code == "bonjour")

        added = None
        candidate = ""
        status = "Montre ta main devant la caméra"
        waiting_bonjour = False

        if not hand_present:
            self.hand_gap += 1
            if self.hand_gap < HAND_GAP and self.shown:
                candidate = self.shown
                status = f"Signe : {candidate}"
            else:
                self.pending_bonjour_at = None
                self.latched = None
                self.latched_family = None
                self.shown = ""
                self.stabilizer.reset()
                self.wave.reset()
                status = "Aucune main — baisse la main entre deux mots"
        elif stable == "bonjour" and waving:
            self.hand_gap = 0
            self.pending_bonjour_at = None
            candidate = WORD_BY_CODE["aurevoir"]
            added = self._commit(candidate, score, "bonjour")
            status = "Mouvement détecté : Au revoir"
        elif stable == "bonjour" and self.latched == WORD_BY_CODE["aurevoir"]:
            self.hand_gap = 0
            candidate = WORD_BY_CODE["aurevoir"]
            status = "Au revoir enregistré. Baisse la main pour continuer."
        elif stable == "bonjour":
            self.hand_gap = 0
            candidate = WORD_BY_CODE["bonjour"]
            if self.pending_bonjour_at is None:
                self.pending_bonjour_at = now
            if now - self.pending_bonjour_at >= BONJOUR_DELAY:
                added = self._commit(candidate, score, "bonjour")
                status = "Bonjour confirmé"
            else:
                waiting_bonjour = True
                status = "Main immobile… validation de Bonjour"
        elif stable in WORD_BY_CODE:
            self.hand_gap = 0
            self.pending_bonjour_at = None
            candidate = WORD_BY_CODE[stable]
            added = self._commit(candidate, score, stable)
            status = f"Signe confirmé : {candidate}"
        else:
            self.hand_gap = 0
            self.pending_bonjour_at = None
            candidate = self.shown
            status = "Signe pas encore stable" if not candidate else f"Signe : {candidate}"

        if candidate:
            self.shown = candidate

        if added:
            status = f"Ajouté : {added}"

        return {
            "raw_gesture": gesture or "—",
            "score": float(score or 0),
            "stable_gesture": stable,
            "candidate": candidate,
            "sentence": self.sentence,
            "added": added,
            "status": status,
            "waving": waving,
            "waiting_bonjour": waiting_bonjour,
            "hand_present": hand_present,
        }

    def _commit(self, word, score, family):
        if not word or word == self.latched:
            return None
        if self.latched == WORD_BY_CODE["aurevoir"]:
            return None
        if family and family == self.latched_family:
            return None
        self.latched = word
        self.latched_family = family
        self.words.append(word)
        self.families.append(family)
        self.history.append((time.strftime("%H:%M:%S"), word, float(score or 0)))
        return word

    def report(self):
        if not self.history:
            average = 0
        else:
            average = sum(item[2] for item in self.history) / len(self.history)
        lines = [
            "Reconnaissance de la langue des signes — bilan",
            f"Phrase : {self.sentence or '(vide)'}",
            f"Nombre de mots : {len(self.words)}",
            f"Confiance moyenne : {average:.0%}",
            "",
            "Détail :",
        ]
        if not self.history:
            lines.append("- aucun signe confirmé")
        for stamp, word, score in self.history:
            lines.append(f"- {stamp}  {word}  (confiance {score:.0%})")
        lines.append("")
        lines.append("Modèle : MediaPipe Gesture Recognizer")
        lines.append("Fichier : models/gesture_recognizer.task")
        return "\n".join(lines) + "\n"
