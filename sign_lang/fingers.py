"""Signes supplémentaires à partir des 21 points de la main.

Le modèle Google connaît 7 gestes. Ici on lit quels doigts sont tendus
pour les formes qui ont un emoji de main : OK, appel, cornes, pincement.
"""


def _distance(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


# Bout du doigt, et l'articulation juste avant, pour chaque doigt.
_FINGERS = {
    "thumb": (4, 3),
    "index": (8, 6),
    "middle": (12, 10),
    "ring": (16, 14),
    "pinky": (20, 18),
}

_MODEL_CODES = {
    "Open_Palm": "bonjour",
    "Thumb_Up": "oui",
    "Thumb_Down": "non",
    "Victory": "merci",
    "Pointing_Up": "je",
    "Closed_Fist": "stop",
    "ILoveYou": "aime",
}

# Seulement les formes dont l'emoji de main montre vraiment les doigts.
_EXACT = {
    frozenset({"thumb", "index", "pinky"}): "aime",
    frozenset({"thumb", "pinky"}): "appelle",
    frozenset({"index", "pinky"}): "super",
}


def _aims_up(landmarks, tip, knuckle):
    """La pointe est au-dessus de l'articulation, même si le doigt est un peu penché."""
    dx = landmarks[tip][0] - landmarks[knuckle][0]
    dy = landmarks[tip][1] - landmarks[knuckle][1]
    return dy < -0.02 and abs(dy) >= abs(dx) * 0.65


def _points_down(landmarks, tip, knuckle, palm):
    dx = landmarks[tip][0] - landmarks[knuckle][0]
    dy = landmarks[tip][1] - landmarks[knuckle][1]
    length = _distance(landmarks[tip], landmarks[knuckle])
    return dy >= 0.08 and abs(dy) >= abs(dx) * 1.5 and length > palm * 0.7


def _fingers_down(landmarks):
    """Main ouverte vers le bas. Si l'index est en haut, c'est Je, pas Faire."""
    palm = _palm_width(landmarks)
    if palm < 1e-4 or _aims_up(landmarks, 8, 5):
        return False
    if not _points_down(landmarks, 8, 5, palm):
        return False
    others = 0
    for tip, knuckle in ((12, 9), (16, 13), (20, 17)):
        if _points_down(landmarks, tip, knuckle, palm):
            others += 1
    return others >= 2


def _down_easy(landmarks, tip, knuckle, palm):
    """Vers le bas, même si le doigt est court ou un peu penché."""
    dx = landmarks[tip][0] - landmarks[knuckle][0]
    dy = landmarks[tip][1] - landmarks[knuckle][1]
    length = _distance(landmarks[tip], landmarks[knuckle])
    return dy >= 0.045 and abs(dy) >= abs(dx) * 1.05 and length > max(0.055, palm * 0.28)


def _is_un(landmarks):
    """Seul l'auriculaire est en haut. L'index et le majeur restent pliés.

    L'annulaire peut suivre. Index + auriculaire en haut reste Bien.
    """
    palm = _palm_width(landmarks)
    if palm < 1e-4 or _aims_up(landmarks, 8, 5) or _aims_up(landmarks, 12, 9):
        return False
    dx = landmarks[20][0] - landmarks[17][0]
    dy = landmarks[20][1] - landmarks[17][1]
    length = _distance(landmarks[20], landmarks[17])
    return dy < -0.03 and abs(dy) >= abs(dx) * 0.7 and length > max(0.05, palm * 0.28)


def _is_cafe(landmarks):
    """Index et majeur vers le bas. L'annulaire peut suivre.

    L'auriculaire bien tendu vers le bas reste Faire. L'index en haut reste Je.
    """
    palm = _palm_width(landmarks)
    if palm < 1e-4 or _aims_up(landmarks, 8, 5):
        return False
    if not _down_easy(landmarks, 8, 5, palm) or not _down_easy(landmarks, 12, 9, palm):
        return False
    index_len = _distance(landmarks[8], landmarks[5])
    pinky_len = _distance(landmarks[20], landmarks[17])
    return not (
        _down_easy(landmarks, 20, 17, palm) and pinky_len > index_len * 0.72
    )


def _open_hand_up(landmarks, fingers):
    """Paume vers le haut. Collée = vous, écartée = bonjour, entre les deux = rien."""
    if not {"index", "middle", "ring", "pinky"} <= fingers:
        return None
    dx = landmarks[12][0] - landmarks[9][0]
    dy = landmarks[12][1] - landmarks[9][1]
    if dy >= -0.05 or abs(dy) <= abs(dx) * 1.4:
        return None
    palm = _distance(landmarks[5], landmarks[17])
    if palm < 1e-4:
        return None
    tips = (landmarks[8], landmarks[12], landmarks[16], landmarks[20])
    gaps = [_distance(tips[i], tips[i + 1]) for i in range(3)]
    # Tous les écarts petits : vous. Tous les écarts grands : bonjour.
    # Un seul trou au milieu ne doit pas devenir bonjour.
    if max(gaps) < palm * 0.16:
        return "vous"
    if min(gaps) > palm * 0.40:
        return "bonjour"
    return None


def _open_to_the_side(landmarks, fingers):
    """Paume ouverte, doigts vers le côté, pas vers le haut."""
    if not {"index", "middle", "ring", "pinky"} <= fingers:
        return False
    dx = landmarks[12][0] - landmarks[9][0]
    dy = landmarks[12][1] - landmarks[9][1]
    return abs(dx) >= 0.10 and abs(dx) >= abs(dy) * 2.0


def _palm_width(landmarks):
    return _distance(landmarks[5], landmarks[17])


def _is_petit(landmarks):
    """Pouce et index se touchent. Les trois autres doigts restent pliés."""
    palm = _palm_width(landmarks)
    if palm < 1e-4:
        return False
    length = _distance(landmarks[8], landmarks[5])
    if length < 1e-4 or _distance(landmarks[4], landmarks[8]) > min(palm * 0.32, length * 0.45):
        return False
    for tip, knuckle in ((12, 9), (16, 13), (20, 17)):
        if _distance(landmarks[tip], landmarks[knuckle]) > palm * 0.75:
            return False
    return True


def _index_leads(fingers):
    """L'index est tendu et les trois autres doigts sont vraiment pliés."""
    return "index" in fingers and not (fingers & {"middle", "ring", "pinky"})


def _index_aim(landmarks):
    """Où pointe l'index : droite, gauche, bas, ou haut.

    Le doigt doit être nettement sur le côté. Un index presque vertical
    reste « je ».
    """
    dx = landmarks[8][0] - landmarks[5][0]
    dy = landmarks[8][1] - landmarks[5][1]
    if abs(dx) >= 0.08 and abs(dx) >= abs(dy) * 1.15:
        return "elle" if dx > 0 else "toi"
    if dy > 0.05 and dy >= abs(dx):
        return "dessous"
    return "je"


def extended_fingers(landmarks):
    """Ensemble des doigts tendus. Le poignet est le point 0."""
    wrist = landmarks[0]
    extended = set()
    for name, (tip_index, joint_index) in _FINGERS.items():
        tip = landmarks[tip_index]
        joint = landmarks[joint_index]
        margin = 1.18 if name == "thumb" else 1.12
        if _distance(tip, wrist) > _distance(joint, wrist) * margin:
            extended.add(name)
    return extended


def classify(landmarks, model_gesture):
    """Retourne un code de signe, ou None.

    Les formes précises (OK, appel, cornes) passent avant le modèle,
    parce que le modèle ne les connaît pas et les confond souvent.
    """
    if not landmarks or len(landmarks) < 21:
        return _MODEL_CODES.get(model_gesture)

    fingers = extended_fingers(landmarks)
    palm = _palm_width(landmarks)
    pinch = palm > 1e-4 and _distance(landmarks[4], landmarks[8]) < palm * 0.42

    if pinch and {"middle", "ring", "pinky"} <= fingers and "index" not in fingers:
        return "accord"
    if _is_petit(landmarks):
        return "petit"
    if {"thumb", "pinky"} <= fingers and not (fingers & {"index", "middle", "ring"}):
        return "appelle"
    if _is_un(landmarks):
        return "un"
    if {"index", "pinky"} <= fingers and not (fingers & {"thumb", "middle", "ring"}):
        return "super"
    if _is_cafe(landmarks):
        return "cafe"
    if _open_to_the_side(landmarks, fingers):
        return "prendre"
    if _fingers_down(landmarks):
        return "faire"
    open_hand = _open_hand_up(landmarks, fingers)
    if open_hand:
        return open_hand

    # Index et majeur collés : veux. Un V un peu serré reste au modèle (merci).
    if {"index", "middle"} <= fingers and not (fingers & {"ring", "pinky"}):
        if palm > 1e-4 and _distance(landmarks[8], landmarks[12]) < palm * 0.22:
            return "veux"

    # Côté ou bas : plus clair que « je », même si le modèle dit Pointing_Up.
    if _index_leads(fingers):
        aim = _index_aim(landmarks)
        if aim in ("elle", "toi", "dessous"):
            return aim

    # Les 7 gestes du modèle gagnent quand la main n'est pas une forme spéciale.
    if model_gesture in _MODEL_CODES:
        return _MODEL_CODES[model_gesture]

    if fingers == {"thumb"}:
        return "oui" if landmarks[4][1] < landmarks[0][1] else "non"

    exact = _EXACT.get(frozenset(fingers))
    if exact:
        return exact

    if _index_leads(fingers):
        return "je"
    if not fingers:
        return "stop"
    return None
