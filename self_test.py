"""Vérifie la logique des signes, puis le chargement du modèle.

Lancement : .venv/bin/python self_test.py
"""

import math

import numpy as np

from sign_lang.drawing import annotate, draw_hand
from sign_lang.fingers import classify
from sign_lang.recognizer import HandRecognizer
from sign_lang.translator import VOCABULARY, WORD_BY_CODE, SignTranslator


def make_hand(extended, pinch=False, index_side=False, index_right=False, thumb_down=False):
    """Main simplifiée : les doigts pliés restent près du poignet."""
    points = [(0.50, 0.80)] * 21
    points[0] = (0.50, 0.82)
    bases = {
        "thumb": (0.38, 0.70),
        "index": (0.46, 0.62),
        "middle": (0.52, 0.60),
        "ring": (0.58, 0.62),
        "pinky": (0.64, 0.66),
    }
    chains = {
        "thumb": (1, 2, 3, 4),
        "index": (5, 6, 7, 8),
        "middle": (9, 10, 11, 12),
        "ring": (13, 14, 15, 16),
        "pinky": (17, 18, 19, 20),
    }
    for name, indexes in chains.items():
        base_x, base_y = bases[name]
        for step, index in enumerate(indexes):
            points[index] = (base_x, base_y + 0.015 * step)
        if name in extended:
            points[indexes[-2]] = (base_x, base_y - 0.14)
            points[indexes[-1]] = (base_x, base_y - 0.28)
    if thumb_down and "thumb" in extended:
        points[4] = (0.38, 0.98)
        points[3] = (0.38, 0.90)
    if index_side and "index" in extended:
        points[6] = (0.30, 0.62)
        points[8] = (0.12, 0.62)
    if index_right and "index" in extended:
        points[6] = (0.62, 0.62)
        points[8] = (0.88, 0.62)
    if pinch:
        points[4] = (0.46, 0.66)
        points[3] = (0.44, 0.68)
        points[8] = (0.47, 0.66)
        points[6] = (0.46, 0.64)
    return points


def feed(translator, gesture, score, wrist_x, frames, start=0.0, step=1 / 30):
    info = None
    now = start
    for _ in range(frames):
        info = translator.update(gesture, score, wrist_x, now)
        now += step
    return info, now


def test_static_sign_is_written_once():
    translator = SignTranslator()
    info, now = feed(translator, "Thumb_Up", 0.92, 0.50, 15)
    assert translator.sentence == "Oui", translator.sentence
    feed(translator, "Thumb_Up", 0.92, 0.50, 20, start=now)
    assert translator.sentence == "Oui", translator.sentence
    assert info["candidate"] == "Oui"


def test_same_sign_again_after_lowering_the_hand():
    translator = SignTranslator()
    _, now = feed(translator, "Thumb_Up", 0.9, 0.5, 15)
    _, now = feed(translator, None, 0.0, None, 15, start=now)
    feed(translator, "Thumb_Up", 0.9, 0.5, 15, start=now)
    assert translator.sentence == "Oui Oui", translator.sentence


def test_undo_does_not_rewrite_the_sign_still_held():
    translator = SignTranslator()
    _, now = feed(translator, "Closed_Fist", 0.88, 0.4, 15)
    assert translator.sentence == "Stop"
    translator.undo()
    assert translator.sentence == ""
    feed(translator, "Closed_Fist", 0.88, 0.4, 10, start=now)
    assert translator.sentence == "", translator.sentence


def test_sequence_of_different_signs():
    translator = SignTranslator()
    _, now = feed(translator, "Thumb_Up", 0.9, 0.5, 15)
    _, now = feed(translator, "Victory", 0.93, 0.5, 15, start=now)
    _, now = feed(translator, "Thumb_Down", 0.91, 0.5, 15, start=now)
    assert translator.sentence == "Oui Merci Non", translator.sentence


def test_low_score_is_ignored():
    translator = SignTranslator()
    feed(translator, "Thumb_Up", 0.2, 0.5, 20)
    assert translator.sentence == ""


def test_still_palm_becomes_bonjour():
    translator = SignTranslator()
    feed(translator, "Open_Palm", 0.97, 0.48, 50)
    assert translator.sentence == "Bonjour", translator.sentence


def test_wave_becomes_au_revoir_and_not_bonjour():
    translator = SignTranslator()
    now = 0.0
    for index in range(55):
        wrist_x = 0.50 + 0.15 * math.sin(index / 2.2)
        translator.update("Open_Palm", 0.96, wrist_x, now)
        now += 1 / 30
    assert translator.sentence == "Au revoir", translator.sentence


def test_one_direction_is_not_a_wave():
    translator = SignTranslator()
    now = 0.0
    for index in range(20):
        wrist_x = 0.30 + 0.02 * index
        translator.update("Open_Palm", 0.96, wrist_x, now)
        now += 1 / 30
    for _ in range(40):
        translator.update("Open_Palm", 0.96, 0.70, now)
        now += 1 / 30
    assert translator.sentence == "Bonjour", translator.sentence


def test_waving_fist_is_stop():
    translator = SignTranslator()
    now = 0.0
    for index in range(40):
        wrist_x = 0.50 + 0.15 * math.sin(index / 2.2)
        translator.update("Closed_Fist", 0.95, wrist_x, now)
        now += 1 / 30
    assert translator.sentence == "Stop", translator.sentence


def test_report_contains_the_sentence():
    translator = SignTranslator()
    feed(translator, "ILoveYou", 0.8, 0.4, 15)
    text = translator.report()
    assert "Aime" in text
    assert "Gesture Recognizer" in text


def test_extra_signs_from_finger_shape():
    assert classify(make_hand({"middle", "ring", "pinky"}, pinch=True), None) == "accord"
    assert classify(make_hand(set(), pinch=True), None) == "petit"
    assert classify(make_hand({"thumb", "pinky"}), None) == "appelle"
    assert classify(make_hand({"index", "pinky"}), None) == "super"
    assert classify(make_hand({"index", "middle", "ring"}), None) is None
    assert classify(make_hand({"index"}, index_side=True), "Pointing_Up") == "toi"
    assert classify(make_hand({"index"}, index_right=True), "Pointing_Up") == "elle"
    assert classify(make_hand({"index", "thumb"}, index_right=True), "Pointing_Up") == "elle"
    assert classify(make_hand({"index"}), "Pointing_Up") == "je"
    # Pouce le long de l'index, ou en L avec les pointes écartées : ça reste Je.
    assert classify(make_hand({"thumb", "index"}), "Pointing_Up") == "je"
    letter_l = make_hand({"index"})
    letter_l[2] = (0.40, 0.70)
    letter_l[3] = (0.28, 0.68)
    letter_l[4] = (0.16, 0.66)
    assert classify(letter_l, "Pointing_Up") == "je"
    together = make_hand({"index", "middle"})
    together[8] = (0.49, 0.34)
    together[12] = (0.51, 0.34)
    assert classify(together, "Victory") == "veux"
    wide = make_hand({"index", "middle"})
    wide[8] = (0.30, 0.34)
    wide[12] = (0.70, 0.34)
    assert classify(wide, "Victory") == "merci"
    assert classify(make_hand({"index", "middle"}), "Victory") == "merci"
    assert classify(make_hand({"index", "middle"}), None) is None
    assert classify(make_hand({"thumb", "index", "pinky"}), None) == "aime"
    slanted = make_hand({"index"})
    slanted[5] = (0.46, 0.62)
    slanted[6] = (0.62, 0.55)
    slanted[8] = (0.72, 0.42)
    assert classify(slanted, "Pointing_Up") == "elle", classify(slanted, "Pointing_Up")
    assert classify(None, "Thumb_Up") == "oui"


def _thumb_flat(point_right=True):
    """Poing fermé, pouce à l'horizontale."""
    hand = make_hand(set())
    direction = 1 if point_right else -1
    hand[1] = (0.50, 0.72)
    hand[2] = (0.50, 0.72)
    hand[3] = (0.50 + direction * 0.12, 0.72)
    hand[4] = (0.50 + direction * 0.24, 0.72)
    return hand


def _fingers_hanging():
    """Les quatre doigts pointent vers le bas."""
    hand = make_hand({"index", "middle", "ring", "pinky"})
    for tip, knuckle in ((8, 5), (12, 9), (16, 13), (20, 17)):
        knuckle_x, knuckle_y = hand[knuckle]
        hand[tip] = (knuckle_x, knuckle_y + 0.30)
    return hand


def _drop(hand, names):
    """Pointe ces doigts vers le bas."""
    ids = {
        "index": (8, 5),
        "middle": (12, 9),
        "ring": (16, 13),
        "pinky": (20, 17),
    }
    for name in names:
        tip, knuckle = ids[name]
        knuckle_x, knuckle_y = hand[knuckle]
        hand[tip] = (knuckle_x, knuckle_y + 0.30)
    return hand


def test_un_is_written_in_the_sentence():
    translator = SignTranslator()
    hand = make_hand({"pinky"})
    now = 0.0
    for _ in range(20):
        translator.update("Open_Palm", 0.95, 0.5, now, hand)
        now += 1 / 30
    assert translator.sentence == "Un", translator.sentence


def test_faire_is_written_in_the_sentence():
    translator = SignTranslator()
    hand = _fingers_hanging()
    now = 0.0
    for _ in range(20):
        translator.update("Open_Palm", 0.95, 0.5, now, hand)
        now += 1 / 30
    assert translator.sentence == "Faire", translator.sentence


def test_veux_is_written_in_the_sentence():
    translator = SignTranslator()
    hand = make_hand({"index", "middle"})
    hand[8] = (0.49, 0.34)
    hand[12] = (0.51, 0.34)
    now = 0.0
    for _ in range(20):
        translator.update("Victory", 0.95, 0.5, now, hand)
        now += 1 / 30
    assert translator.sentence == "Veux", translator.sentence


def test_new_sign_is_written_in_the_sentence():
    translator = SignTranslator()
    hand = make_hand({"index", "pinky"})
    now = 0.0
    for _ in range(30):
        translator.update(None, 0.0, 0.5, now, hand)
        now += 1 / 30
    assert translator.sentence == "Bien", translator.sentence


def test_vocabulary_is_one_gesture_per_word():
    words = [row[2] for row in VOCABULARY]
    assert len(words) == len(set(words))
    assert all(" · " not in word for word in words)
    codes = [row[0] for row in VOCABULARY]
    assert len(codes) == len(set(codes))
    assert "oui_droite" not in WORD_BY_CODE
    assert "oui_cercle" not in WORD_BY_CODE
    assert WORD_BY_CODE["oui"] == "Oui"
    assert WORD_BY_CODE["je"] == "Je"
    assert WORD_BY_CODE["aime"] == "Aime"
    assert WORD_BY_CODE["veux"] == "Veux"
    assert WORD_BY_CODE["elle"] == "Elle"
    assert WORD_BY_CODE["cafe"] == "Café"
    assert WORD_BY_CODE["un"] == "Un"
    assert WORD_BY_CODE["faire"] == "Faire"
    assert WORD_BY_CODE["prendre"] == "Prendre"
    assert WORD_BY_CODE["vous"] == "Vous"
    assert "trois" not in WORD_BY_CODE
    assert WORD_BY_CODE["super"] == "Bien"
    assert WORD_BY_CODE["aurevoir"] == "Au revoir"


def test_words_form_a_phrase():
    translator = SignTranslator()
    now = 0.0
    signs = (
        (make_hand({"index"}), "Pointing_Up"),
        (make_hand({"thumb", "index", "pinky"}), None),
        (make_hand({"index"}, index_side=True), None),
    )
    for hand, gesture in signs:
        for _ in range(16):
            translator.update(gesture, 0.95, 0.5, now, hand)
            now += 1 / 30
        for _ in range(12):
            translator.update(None, 0.0, None, now)
            now += 1 / 30
    assert translator.sentence == "Je Aime Tu", translator.sentence


def test_un_is_a_split_hand_and_prendre_is_sideways():
    fist = make_hand(set())
    assert classify(fist, "Closed_Fist") == "stop"
    je = [(x, y, -0.12) for x, y in make_hand({"index"})]
    assert classify(je, "Pointing_Up") == "je"
    assert classify(make_hand({"pinky"}), "Closed_Fist") == "un"
    assert classify(make_hand({"pinky", "ring"}), "Open_Palm") == "un"
    assert classify(make_hand({"index", "pinky"}), None) == "super"
    assert classify(_drop(make_hand({"index"}), ("middle", "ring")), "Pointing_Up") == "je"
    assert classify(_drop(make_hand(set()), ("index", "middle")), "Open_Palm") == "cafe"
    assert classify(_drop(make_hand(set()), ("index", "middle", "ring")), "Open_Palm") == "cafe"
    je_pinky = _drop(make_hand({"index"}), ("pinky",))
    assert classify(je_pinky, "Pointing_Up") == "je"
    assert classify(make_hand({"index", "middle", "ring", "pinky"}), "Open_Palm") != "cafe"
    assert classify(make_hand({"middle", "ring", "pinky"}, pinch=True), None) == "accord"
    assert classify(_thumb_flat(), "Thumb_Up") == "oui"
    assert classify(make_hand({"thumb"}), "Thumb_Up") == "oui"
    assert classify(make_hand({"thumb"}, thumb_down=True), "Thumb_Down") == "non"
    tilted = make_hand(set())
    tilted[2] = (0.40, 0.72)
    tilted[3] = (0.48, 0.58)
    tilted[4] = (0.56, 0.44)
    assert classify(tilted, "Thumb_Up") == "oui"
    assert classify(_fingers_hanging(), "Open_Palm") == "faire"
    pointing = make_hand({"index", "middle", "ring", "pinky"})
    for tip, knuckle in ((12, 9), (16, 13), (20, 17)):
        knuckle_x, knuckle_y = pointing[knuckle]
        pointing[tip] = (knuckle_x, knuckle_y + 0.30)
    assert classify(pointing, "Pointing_Up") == "je"
    three = make_hand({"index", "middle", "ring"})
    assert classify(three, "Open_Palm") != "un"

    side = make_hand({"thumb", "index", "middle", "ring", "pinky"})
    for tip, knuckle, joint in ((8, 5, 6), (12, 9, 10), (16, 13, 14), (20, 17, 18)):
        knuckle_x, knuckle_y = side[knuckle]
        side[joint] = (knuckle_x + 0.12, knuckle_y)
        side[tip] = (knuckle_x + 0.26, knuckle_y)
    assert classify(side, "Open_Palm") == "prendre"
    relaxed = make_hand({"thumb", "index", "middle", "ring", "pinky"})
    assert classify(relaxed, "Open_Palm") == "bonjour"
    spread = make_hand({"thumb", "index", "middle", "ring", "pinky"})
    for tip, xpos in ((8, 0.30), (12, 0.46), (16, 0.62), (20, 0.78)):
        spread[tip] = (xpos, spread[tip][1])
    assert classify(spread, "Open_Palm") == "bonjour"
    almost = make_hand({"index"})
    almost[2] = (0.40, 0.55)
    almost[3] = (0.40, 0.45)
    almost[4] = (0.40, 0.36)
    assert classify(almost, "Pointing_Up") == "je"
    held = make_hand({"index"})
    held[2] = (0.42, 0.55)
    held[3] = (0.44, 0.44)
    held[4] = (0.46, 0.35)
    assert classify(held, "Pointing_Up") == "petit"
    flat = make_hand({"thumb", "index", "middle", "ring", "pinky"})
    for tip in (8, 12, 16, 20):
        flat[tip] = (0.52, 0.34)
    assert classify(flat, "Open_Palm") == "vous"


def test_petit_and_cafe_are_written():
    translator = SignTranslator()
    now = 0.0
    petit = make_hand({"index"})
    petit[2] = (0.42, 0.55)
    petit[3] = (0.44, 0.44)
    petit[4] = (0.46, 0.35)
    for _ in range(20):
        translator.update(None, 0.0, 0.5, now, petit)
        now += 1 / 30
    for _ in range(12):
        translator.update(None, 0.0, None, now)
        now += 1 / 30
    cafe = _drop(make_hand(set()), ("index", "middle"))
    for _ in range(20):
        translator.update(None, 0.0, 0.5, now, cafe)
        now += 1 / 30
    assert translator.sentence == "Petit Café", translator.sentence


def test_coffee_pinch_is_not_petit():
    bunch = make_hand(set())
    for tip in (4, 8, 12, 16, 20):
        bunch[tip] = (0.50, 0.58)
    assert classify(bunch, "Closed_Fist") != "cafe"
    assert classify(_drop(make_hand(set()), ("index", "middle")), "Open_Palm") == "cafe"
    assert classify(make_hand(set(), pinch=True), None) == "petit"


def test_moving_the_hand_keeps_the_same_word():
    translator = SignTranslator()
    now = 0.0
    for step in range(24):
        shift = step * 0.012
        hand = [(x + shift, y) for x, y in make_hand({"thumb"})]
        translator.update("Thumb_Up", 0.95, 0.30 + shift, now, hand)
        now += 1 / 30
    assert translator.sentence == "Oui", translator.sentence


def test_index_down_is_dessous():
    hand = make_hand(set())
    hand[5] = (0.46, 0.70)
    hand[6] = (0.46, 0.78)
    hand[8] = (0.46, 0.98)
    assert classify(hand, "Pointing_Up") == "dessous"


def test_scroll_ignores_the_sign():
    from app import App

    app = App()
    app.scroll_pos = 0
    app.last_info["candidate"] = "Bien"
    app.last_info["wrist_y"] = 0.9
    for _ in range(20):
        app.scroll_clock = __import__("time").monotonic() - 0.04
        app._animate_scroll()
    assert app.scroll_pos == 0, app.scroll_pos
    app.handle_key(63233)
    assert app.scroll_pos == 1, app.scroll_pos
    app.handle_key(63232)
    assert app.scroll_pos == 0, app.scroll_pos
    app.handle_key(63233)
    app.handle_key(63233)
    app.handle_key(63233)
    assert app.scroll_pos == 1, app.scroll_pos
    app._scroll_at = 0
    app.handle_mac_key(126, 0, False)
    assert app.scroll_pos == 0, app.scroll_pos
    app.handle_mac_key(125, 0, False)
    assert app.scroll_pos == 1, app.scroll_pos


def test_model_loads_and_ignores_an_empty_image():
    recognizer = HandRecognizer()
    try:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        first = recognizer.detect(blank)
        second = recognizer.detect(blank)
        assert first is None
        assert second is None
        draw_hand(blank, [], [])
        annotate(blank, {"candidate": "—", "sentence": "", "fps": 1})
    finally:
        recognizer.close()


def main():
    tests = [
        test_static_sign_is_written_once,
        test_same_sign_again_after_lowering_the_hand,
        test_undo_does_not_rewrite_the_sign_still_held,
        test_sequence_of_different_signs,
        test_low_score_is_ignored,
        test_still_palm_becomes_bonjour,
        test_wave_becomes_au_revoir_and_not_bonjour,
        test_one_direction_is_not_a_wave,
        test_waving_fist_is_stop,
        test_report_contains_the_sentence,
        test_extra_signs_from_finger_shape,
        test_un_is_written_in_the_sentence,
        test_faire_is_written_in_the_sentence,
        test_veux_is_written_in_the_sentence,
        test_new_sign_is_written_in_the_sentence,
        test_vocabulary_is_one_gesture_per_word,
        test_words_form_a_phrase,
        test_un_is_a_split_hand_and_prendre_is_sideways,
        test_petit_and_cafe_are_written,
        test_coffee_pinch_is_not_petit,
        test_moving_the_hand_keeps_the_same_word,
        test_index_down_is_dessous,
        test_scroll_ignores_the_sign,
        test_model_loads_and_ignores_an_empty_image,
    ]
    for test in tests:
        test()
        print(f"OK  {test.__name__}")
    print(f"\n{len(tests)} tests passés.")


if __name__ == "__main__":
    main()
