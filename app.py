"""Fenêtre du traducteur de langue des signes.

Lancement : ./run.sh
  C caméra    V vidéo    Espace pause
  Retour arrière : effacer le dernier mot    Q quitter

Les boutons à droite font la même chose. On clique, ou on utilise le clavier.
"""

import argparse
import ctypes
import math
import os
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sign_lang.drawing import annotate, draw_hand
from sign_lang.recognizer import HandRecognizer
from sign_lang.translator import SIGN_GUIDE, SignTranslator

ROOT = Path(__file__).resolve().parent
SESSIONS = ROOT / "sessions"
MAX_WIDTH = 720
WINDOW = "Langue des signes"

CANVAS_W = 1180
CANVAS_H = 780
VIDEO_BOX = (16, 58, 700, 500)  # x, y, largeur, hauteur
VISIBLE_ROWS = 14
ROW_H = 28


def focus_mac_app():
    """Sans ça, macOS traite Python comme un processus de fond et cache la fenêtre."""
    if sys.platform != "darwin":
        return
    try:
        from ctypes import c_bool, c_char_p, c_long, c_void_p

        objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        objc.objc_getClass.restype = c_void_p
        objc.objc_getClass.argtypes = [c_char_p]
        objc.sel_registerName.restype = c_void_p
        objc.sel_registerName.argtypes = [c_char_p]
        msg = objc.objc_msgSend
        msg.restype = c_void_p

        def sel(name):
            return objc.sel_registerName(name.encode("utf-8"))

        def cls(name):
            return objc.objc_getClass(name.encode("utf-8"))

        msg.argtypes = [c_void_p, c_void_p]
        app = msg(cls("NSApplication"), sel("sharedApplication"))
        msg(app, sel("finishLaunching"))
        # 0 = application normale, avec une vraie fenêtre à l'écran.
        msg.argtypes = [c_void_p, c_void_p, c_long]
        msg(app, sel("setActivationPolicy:"), 0)
        msg.argtypes = [c_void_p, c_void_p, c_bool]
        msg(app, sel("activateIgnoringOtherApps:"), True)
    except Exception:
        return


def poll_mac_keys():
    """Touches enfoncées depuis le dernier appel : (keyCode, caractère, répétition).

    Sur Mac, waitKey rend mal les flèches. Le keyCode matériel est fiable :
    126 haut, 125 bas, 116 page haut, 121 page bas.
    """
    if sys.platform != "darwin":
        return []
    try:
        from ctypes import c_char_p, c_uint8, c_uint16, c_uint64, c_void_p

        objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        objc.objc_getClass.restype = c_void_p
        objc.objc_getClass.argtypes = [c_char_p]
        objc.sel_registerName.restype = c_void_p
        objc.sel_registerName.argtypes = [c_char_p]

        def sel(name):
            return objc.sel_registerName(name.encode("utf-8"))

        def cls(name):
            return objc.objc_getClass(name.encode("utf-8"))

        def msg(ret, args, obj, name, *values):
            send = objc.objc_msgSend
            send.restype = ret
            send.argtypes = [c_void_p, c_void_p, *args]
            return send(obj, sel(name), *values)

        app = msg(c_void_p, [], cls("NSApplication"), "sharedApplication")
        if not app:
            return []
        until = msg(c_void_p, [], cls("NSDate"), "distantPast")
        mode = msg(
            c_void_p,
            [c_char_p],
            cls("NSString"),
            "stringWithUTF8String:",
            b"NSDefaultRunLoopMode",
        )
        keys = []
        last = getattr(poll_mac_keys, "_last", None)
        for _ in range(8):
            event = msg(
                c_void_p,
                [c_uint64, c_void_p, c_void_p, c_uint8],
                app,
                "nextEventMatchingMask:untilDate:inMode:dequeue:",
                1 << 10,
                until,
                mode,
                1,
            )
            if not event or event == last:
                break
            last = event
            keycode = int(msg(c_uint16, [], event, "keyCode") or 0)
            repeat = bool(msg(c_uint8, [], event, "isARepeat"))
            unichar = 0
            chars = msg(c_void_p, [], event, "charactersIgnoringModifiers")
            if chars:
                length = int(msg(c_uint64, [], chars, "length") or 0)
                if length:
                    unichar = int(
                        msg(c_uint16, [c_uint64], chars, "characterAtIndex:", 0) or 0
                    )
            keys.append((keycode, unichar, repeat))
        poll_mac_keys._last = last
        return keys
    except Exception:
        return []


def limit_width(frame, max_width=MAX_WIDTH):
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / float(width)
    return cv2.resize(frame, (max_width, int(height * scale)))


def hand_label(name, mirrored):
    """Le miroir inverse la main gauche et la main droite."""
    if mirrored:
        names = {"Left": "droite", "Right": "gauche"}
    else:
        names = {"Left": "gauche", "Right": "droite"}
    return names.get(name, "—")


def load_font(size, bold=False):
    if bold:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial Bold.ttf",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    for path in candidates:
        if os.path.isfile(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def wrap_text(draw, text, font, width):
    words = (text or "").split()
    if not words:
        return [""]
    lines = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        if draw.textlength(trial, font=font) <= width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


class App:
    def __init__(self):
        SESSIONS.mkdir(exist_ok=True)
        self.translator = SignTranslator()
        self.recognizer = HandRecognizer()
        self.cap = None
        self.source = None
        self.running = False
        self.paused = False
        self.busy = False
        self.mirrored = True
        self.trajectory = []
        self.fps_times = deque()
        self.fps = 0
        self.hotspots = []
        self.scroll_pos = 0.0
        self.scroll_vel = 0.0
        self.scroll_clock = time.monotonic()
        self.scroll_user_until = 0.0
        self._scroll_step = None
        self._scroll_at = 0.0
        self.dragging = False
        self.drag_last = None
        self.drag_samples = deque(maxlen=6)
        self.mac_scroll_live = False
        self.wrist_smooth = None
        self.table_box = None
        self.scroll_track = None
        self.font = load_font(16)
        self.font_small = load_font(14)
        self.emoji_sprites = {}
        try:
            # 32, pas 20 : les emojis récents (🫰 🫵 🫴) sont vides en taille 20.
            self.font_emoji = ImageFont.truetype(
                "/System/Library/Fonts/Apple Color Emoji.ttc", 32
            )
        except OSError:
            self.font_emoji = None
        self.font_bold = load_font(18, bold=True)
        self.font_tiny = load_font(12)
        self.font_title = load_font(26, bold=True)
        self.font_phrase = load_font(30, bold=True)
        self.last_info = {
            "candidate": "",
            "sentence": "",
            "status": "C : caméra    V : vidéo    ↑↓ défiler    Espace : pause    Q : quitter",
            "raw_gesture": "—",
            "score": 0.0,
            "fps": 0,
            "side": "—",
            "waiting_bonjour": False,
            "added": None,
        }

    def open_camera(self):
        if self.busy:
            return
        self.busy = True
        try:
            self._release_cap()
            cap = self._find_camera()
            if cap is None:
                self.last_info["status"] = (
                    "Caméra refusée. Réglages Système → Confidentialité → Caméra, "
                    "autorise Terminal ou Cursor. Ou touche V pour une vidéo."
                )
                return
            self.cap = cap
            self.source = "camera"
            self.mirrored = True
            self._begin("Caméra ouverte. Lève une main, paume vers l'écran.")
        finally:
            self.busy = False

    def open_video_dialog(self):
        if self.busy:
            return
        path = choose_video_file()
        if path:
            self.open_path(path)

    def open_path(self, path):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            self.last_info["status"] = "Cette vidéo ne s'ouvre pas."
            return
        self._release_cap()
        self.cap = cap
        self.source = "video"
        self.mirrored = False
        self._begin(f"Vidéo : {Path(path).name}")

    def _find_camera(self):
        backends = []
        if hasattr(cv2, "CAP_AVFOUNDATION"):
            backends.append(cv2.CAP_AVFOUNDATION)
        backends.append(cv2.CAP_ANY)
        for backend in backends:
            for index in (0, 1):
                cap = cv2.VideoCapture(index, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                for _ in range(8):
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        return cap
                    time.sleep(0.05)
                cap.release()
        return None

    def _begin(self, message):
        self.paused = False
        self.running = True
        self.trajectory.clear()
        self.fps_times.clear()
        self.recognizer.reset()
        self.translator.reset_tracking()
        self.last_info["status"] = message

    def _release_cap(self):
        self.running = False
        self.paused = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def toggle_pause(self):
        if self.cap is None:
            return
        self.paused = not self.paused
        self.last_info["status"] = "Pause" if self.paused else "Reprise"

    def toggle_mirror(self):
        self.mirrored = not self.mirrored
        state = "activé" if self.mirrored else "désactivé"
        self.last_info["status"] = f"Effet miroir {state}"

    def undo(self):
        self.translator.undo()
        self.last_info["sentence"] = self.translator.sentence
        self.last_info["status"] = "Dernier mot effacé"

    def clear_sentence(self):
        self.translator.clear_sentence()
        self.last_info["sentence"] = ""
        self.last_info["status"] = "Phrase effacée"

    def copy_sentence(self):
        text = self.translator.sentence
        if not text:
            self.last_info["status"] = "La phrase est vide"
            return
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=False)
        self.last_info["status"] = "Phrase copiée"

    def save_report(self):
        SESSIONS.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = SESSIONS / f"bilan_{stamp}.txt"
        path.write_text(self.translator.report(), encoding="utf-8")
        self.last_info["status"] = f"Bilan enregistré : {path.name}"

    def grab(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            end = "Fin de la vidéo." if self.source == "video" else "Caméra interrompue."
            self._release_cap()
            self.last_info["status"] = end
            return None
        if self.mirrored:
            frame = cv2.flip(frame, 1)
        return limit_width(frame)

    def analyze(self, frame):
        try:
            observed = self.recognizer.detect(frame)
        except Exception as exc:
            self.last_info["status"] = f"Erreur modèle : {exc}"
            return frame

        now = time.monotonic()
        if observed is None:
            info = self.translator.update(None, 0.0, None, now)
            self.trajectory.clear()
            side = "—"
        else:
            info = self.translator.update(
                observed["gesture"],
                observed["score"],
                observed["wrist_x"],
                now,
                observed["landmarks"],
            )
            self.trajectory.append(observed["points"][0])
            if len(self.trajectory) > 36:
                del self.trajectory[0]
            draw_hand(frame, observed["points"], self.trajectory)
            side = hand_label(observed["hand"], self.mirrored)
            info["wrist_y"] = observed["landmarks"][0][1]

        self.fps = self._tick_fps()
        info["fps"] = self.fps
        info["side"] = side
        self.last_info = info
        annotate(frame, info)
        return frame

    def _tick_fps(self):
        now = time.monotonic()
        self.fps_times.append(now)
        while self.fps_times and now - self.fps_times[0] > 1:
            self.fps_times.popleft()
        return len(self.fps_times)

    def compose(self, frame):
        """Construit l'image complète : vidéo + mode d'emploi + phrase."""
        self.hotspots = []
        image = Image.new("RGB", (CANVAS_W, CANVAS_H), (238, 241, 246))
        draw = ImageDraw.Draw(image)

        draw.rectangle((0, 0, CANVAS_W, 52), fill=(17, 24, 39))
        draw.text((18, 10), "Langue des signes", font=self.font_title, fill=(255, 255, 255))
        draw.text(
            (760, 16),
            "Sujet 10  ·  MediaPipe",
            font=self.font_small,
            fill=(156, 163, 175),
        )

        vx, vy, vw, vh = VIDEO_BOX
        draw.rectangle((vx, vy, vx + vw, vy + vh), fill=(0, 0, 0))
        if frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            shot = Image.fromarray(rgb)
            scale = min(vw / shot.width, vh / shot.height)
            shot = shot.resize(
                (max(1, int(shot.width * scale)), max(1, int(shot.height * scale))),
                Image.Resampling.BILINEAR,
            )
            ox = vx + (vw - shot.width) // 2
            oy = vy + (vh - shot.height) // 2
            image.paste(shot, (ox, oy))
        if self.cap is None:
            hint = "C : ouvrir la caméra      V : ouvrir une vidéo"
            tw = draw.textlength(hint, font=self.font)
            draw.text((vx + (vw - tw) / 2, vy + vh / 2 - 10), hint, font=self.font, fill=(230, 232, 240))

        self._animate_scroll()
        self._draw_panel(image, draw)
        self._draw_phrase(draw)
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    def _draw_panel(self, image, draw):
        x = 728
        y = 58
        width = 436
        current = self.last_info.get("candidate") or ""
        draw.text((x, y), "Vocabulaire", font=self.font_bold, fill=(17, 24, 39))
        draw.text(
            (x + 148, y + 4),
            f"{len(SIGN_GUIDE)} signes    ↑ ↓ clavier",
            font=self.font_tiny,
            fill=(107, 114, 128),
        )
        y += 26
        body_top = y + 26
        body_h = VISIBLE_ROWS * ROW_H
        table_h = 26 + body_h
        self.table_box = (x, y, x + width, y + table_h)
        draw.rounded_rectangle((x, y, x + width, y + table_h), radius=10, fill=(255, 255, 255))
        draw.rectangle((x, y, x + width, y + 26), fill=(17, 24, 39))
        draw.rounded_rectangle((x, y, x + width, y + 16), radius=8, fill=(17, 24, 39))
        for title, column in (("Signe", x + 8), ("Mot", x + 70), ("Désignation", x + 230)):
            draw.text((column, y + 5), title, font=self.font_tiny, fill=(229, 231, 235))

        content_w = width - 16
        sheet = Image.new("RGB", (content_w, body_h), (255, 255, 255))
        sheet_draw = ImageDraw.Draw(sheet)
        start = int(math.floor(self.scroll_pos))
        shift = self.scroll_pos - start
        for step in range(VISIBLE_ROWS + 1):
            index = start + step
            if index < 0 or index >= len(SIGN_GUIDE):
                continue
            _code, emoji, word, meaning = SIGN_GUIDE[index]
            row_y = int(round(step * ROW_H - shift * ROW_H))
            active = word == current
            if active:
                sheet_draw.rectangle((0, row_y, content_w, row_y + ROW_H - 1), fill=(220, 252, 231))
                sheet_draw.rectangle((0, row_y, 3, row_y + ROW_H - 1), fill=(22, 163, 74))
            elif index % 2 == 0:
                sheet_draw.rectangle((0, row_y, content_w, row_y + ROW_H - 1), fill=(248, 250, 252))
            sprite = self._emoji_sprite(emoji)
            if sprite is not None:
                ey = row_y + (ROW_H - sprite.height) // 2
                sheet.paste(sprite, (4, ey), sprite)
            sheet_draw.text(
                (72, row_y + 6),
                word,
                font=self.font_tiny,
                fill=(22, 101, 52) if active else (17, 24, 39),
            )
            sheet_draw.text((232, row_y + 6), meaning, font=self.font_tiny, fill=(75, 85, 99))
        image.paste(sheet, (x + 1, body_top))

        track_x = x + width - 12
        self.scroll_track = (track_x, body_top, track_x + 8, body_top + body_h)
        draw.rounded_rectangle(self.scroll_track, radius=4, fill=(229, 231, 235))
        span = max(1.0, float(self._max_scroll()))
        thumb_h = max(36, int(body_h * VISIBLE_ROWS / len(SIGN_GUIDE)))
        thumb_travel = body_h - thumb_h
        thumb_y = body_top + int(thumb_travel * self.scroll_pos / span)
        draw.rounded_rectangle(
            (track_x, thumb_y, track_x + 8, thumb_y + thumb_h),
            radius=4,
            fill=(17, 24, 39),
        )
        y += table_h + 8
        info = self.last_info
        score = info.get("score") or 0
        score_text = f"{score:.0%}" if score else "—"
        draw.text(
            (x, y),
            f"{info.get('raw_gesture', '—')}   {score_text}   main {info.get('side', '—')}   {info.get('fps', self.fps)} fps",
            font=self.font_tiny,
            fill=(75, 85, 99),
        )
        self._draw_buttons(draw)

    def _draw_buttons(self, draw):
        y = 568
        buttons = [
            ("Caméra", self.open_camera),
            ("Vidéo", self.open_video_dialog),
            ("Pause", self.toggle_pause),
            ("Miroir", self.toggle_mirror),
            ("Effacer mot", self.undo),
            ("Effacer phrase", self.clear_sentence),
            ("Copier", self.copy_sentence),
            ("Bilan", self.save_report),
        ]
        button_w = 84
        gap = 6
        for index, (label, action) in enumerate(buttons):
            column = index % 4
            row = index // 4
            left = 16 + column * (button_w + gap)
            top = y + row * 32
            rect = (left, top, left + button_w, top + 26)
            fill = (17, 24, 39) if label == "Miroir" and self.mirrored else (255, 255, 255)
            ink = (255, 255, 255) if fill == (17, 24, 39) else (17, 24, 39)
            draw.rounded_rectangle(rect, radius=6, fill=fill, outline=(209, 213, 219))
            draw.text((left + 8, top + 4), label, font=self.font_tiny, fill=ink)
            self.hotspots.append((rect, action))

    def _draw_phrase(self, draw):
        top = 640
        draw.rectangle((0, top, CANVAS_W, CANVAS_H), fill=(255, 255, 255))
        draw.text((18, top + 8), "Phrase", font=self.font_small, fill=(107, 114, 128))
        sentence = self.translator.sentence or "—"
        lines = wrap_text(draw, sentence, self.font_phrase, CANVAS_W - 36)[:2]
        y = top + 32
        for line in lines:
            draw.text((18, y), line, font=self.font_phrase, fill=(17, 24, 39))
            y += 36
        status = self.last_info.get("status") or ""
        draw.text((18, CANVAS_H - 24), status[:110], font=self.font_small, fill=(75, 85, 99))

    def to_image_point(self, x, y):
        """Ramène le clic à la taille réelle de l'image (écran Retina)."""
        try:
            rect = cv2.getWindowImageRect(WINDOW)
        except cv2.error:
            return x, y
        if not rect or rect[2] <= 0 or rect[3] <= 0:
            return x, y
        return int(x * CANVAS_W / rect[2]), int(y * CANVAS_H / rect[3])

    def _emoji_sprite(self, emoji):
        """Emoji de main réduit pour tenir dans la ligne du tableau."""
        sprite = self.emoji_sprites.get(emoji)
        if sprite is not None or self.font_emoji is None:
            return sprite
        canvas = Image.new("RGBA", (48, 48), (0, 0, 0, 0))
        ImageDraw.Draw(canvas).text((4, 4), emoji, font=self.font_emoji, embedded_color=True)
        box = canvas.getbbox()
        if box is None:
            return None
        sprite = canvas.crop(box)
        sprite.thumbnail((24, 24), Image.Resampling.LANCZOS)
        self.emoji_sprites[emoji] = sprite
        return sprite

    def _max_scroll(self):
        return max(0, len(SIGN_GUIDE) - VISIBLE_ROWS)

    def _clamp_scroll(self, value):
        return max(0.0, min(float(value), float(self._max_scroll())))

    def _word_index(self, word):
        if not word:
            return None
        for index, row in enumerate(SIGN_GUIDE):
            if row[2] == word:
                return index
        return None

    def _animate_scroll(self):
        """Le tableau ne suit ni la main ni l'inertie. Seul le clavier le déplace."""
        self.scroll_vel = 0.0
        self.scroll_pos = self._clamp_scroll(self.scroll_pos)

    def _scroll_rows(self, rows):
        """Une flèche = une ligne. Les répétitions trop rapides ne font pas sauter la liste."""
        step = int(round(rows))
        if step == 0:
            return
        now = time.monotonic()
        if step == self._scroll_step and (now - self._scroll_at) < 0.08:
            return
        self._scroll_step = step
        self._scroll_at = now
        self.scroll_vel = 0.0
        self.scroll_user_until = now + 2.0
        self.scroll_pos = self._clamp_scroll(round(self.scroll_pos) + step)

    def _on_mac_scroll(self, points):
        # Positif = doigts vers le haut : on remonte dans la liste.
        self._scroll_rows(-float(points) / ROW_H)

    def _in_table(self, x, y):
        if not self.table_box:
            return False
        left, top, right, bottom = self.table_box
        return left <= x <= right and top <= y <= bottom

    def _begin_drag(self, y):
        self.dragging = True
        self.drag_last = y
        self.drag_samples.clear()
        self.scroll_vel = 0.0
        self.scroll_user_until = time.monotonic() + 30

    def _drag_to(self, y):
        if self.drag_last is None:
            self.drag_last = y
            return
        delta = y - self.drag_last
        self.scroll_pos = self._clamp_scroll(self.scroll_pos - delta / ROW_H)
        self.drag_samples.append((time.monotonic(), delta))
        self.drag_last = y

    def _end_drag(self):
        if not self.dragging:
            return
        self.dragging = False
        now = time.monotonic()
        if len(self.drag_samples) >= 2:
            started, _first = self.drag_samples[0]
            elapsed = max(0.016, now - started)
            distance = sum(sample[1] for sample in self.drag_samples)
            self.scroll_vel = -(distance / ROW_H) / elapsed
        self.scroll_user_until = now + 0.7
        self.drag_last = None

    def _wheel_notches(self, flags):
        delta = 0
        if hasattr(cv2, "getMouseWheelDelta"):
            try:
                delta = int(cv2.getMouseWheelDelta(flags))
            except cv2.error:
                delta = 0
        if delta == 0:
            high = (int(flags) >> 16) & 0xFFFF
            if high >= 0x8000:
                high -= 0x10000
            delta = high
        if delta == 0:
            delta = 1 if flags > 0 else -1
        if abs(delta) >= 120:
            return delta / 120.0
        return 1.0 if delta > 0 else -1.0

    def on_mouse(self, event, x, y, flags, param):
        x, y = self.to_image_point(x, y)
        wheel = event == cv2.EVENT_MOUSEWHEEL or event == getattr(cv2, "EVENT_MOUSEHWHEEL", -1)
        if wheel:
            return
        if event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self._drag_to(y)
            return
        if event == cv2.EVENT_LBUTTONUP:
            self._end_drag()
            return
        if event != cv2.EVENT_LBUTTONDOWN or self.busy:
            return
        for (x1, y1, x2, y2), action in self.hotspots:
            if x1 <= x <= x2 and y1 <= y <= y2:
                action()
                return

    def _arrow_step(self, keycode, unichar):
        """Haut = vers le début de la liste, bas = vers la fin. Une page = un écran."""
        if keycode == 126 or unichar in (63232, 65362, 0xF700):
            return -1
        if keycode == 125 or unichar in (63233, 65364, 0xF701):
            return 1
        if keycode == 116 or unichar in (63276, 65365, 0xF72C):
            return -VISIBLE_ROWS
        if keycode == 121 or unichar in (63277, 65366, 0xF72D):
            return VISIBLE_ROWS
        return None

    def handle_mac_key(self, keycode, unichar, repeat):
        step = self._arrow_step(keycode, unichar)
        if step is not None:
            self._scroll_rows(step)
            return True
        if not unichar:
            return True
        return self.handle_key(unichar)

    def handle_key(self, key):
        if key is None or key < 0:
            return True
        step = self._arrow_step(0, key)
        if step is None:
            step = self._arrow_step(0, key & 0xFFFF)
        if step is not None:
            self._scroll_rows(step)
            return True
        key = key & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            return False
        if key in (ord("c"), ord("C")):
            self.open_camera()
        elif key in (ord("v"), ord("V")):
            self.open_video_dialog()
        elif key == ord(" "):
            self.toggle_pause()
        elif key in (8, 127):
            self.undo()
        elif key in (ord("m"), ord("M")):
            self.toggle_mirror()
        elif key in (ord("["),):
            self._scroll_rows(-1)
        elif key in (ord("]"),):
            self._scroll_rows(1)
        return True

    def window_closed(self):
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 0
        except cv2.error:
            return True

    def run(self):
        focus_mac_app()
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, CANVAS_W, CANVAS_H)
        cv2.moveWindow(WINDOW, 80, 40)
        try:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
        except cv2.error:
            pass
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        self.mac_scroll_live = False
        frames = 0
        try:
            while True:
                frame = np.zeros((405, 720, 3), dtype=np.uint8)
                if self.cap is not None and self.running:
                    grabbed = self.grab()
                    if grabbed is not None:
                        frame = grabbed if self.paused else self.analyze(grabbed)
                        if self.paused:
                            annotate(
                                frame,
                                {
                                    "candidate": "Pause",
                                    "sentence": self.translator.sentence,
                                    "fps": self.fps,
                                },
                            )
                quit_app = False
                for keycode, unichar, repeat in poll_mac_keys():
                    if not self.handle_mac_key(keycode, unichar, repeat):
                        quit_app = True
                        break
                canvas = self.compose(frame)
                cv2.imshow(WINDOW, canvas)
                frames += 1
                if frames == 1:
                    focus_mac_app()
                    cv2.moveWindow(WINDOW, 80, 40)
                elif frames == 40:
                    try:
                        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 0)
                    except cv2.error:
                        pass
                key = cv2.waitKeyEx(10)
                if quit_app or not self.handle_key(key):
                    break
                if self.window_closed():
                    break
        finally:
            self.shutdown()

    def shutdown(self):
        self._release_cap()
        self.recognizer.close()
        cv2.destroyAllWindows()


def choose_video_file():
    """Dialogue macOS natif. Retourne le chemin, ou None si on annule."""
    script = (
        'POSIX path of (choose file with prompt "Choisir une vidéo" '
        'of type {"mp4", "mov", "avi", "mkv", "m4v", "webm", "public.movie"})'
    )
    try:
        out = subprocess.check_output(["osascript", "-e", script], text=True)
    except subprocess.CalledProcessError:
        return None
    path = out.strip()
    return path or None


def main():
    parser = argparse.ArgumentParser(description="Traducteur de langue des signes")
    parser.add_argument("video", nargs="?", help="Vidéo à ouvrir au démarrage")
    args = parser.parse_args()
    app = App()
    if args.video:
        app.open_path(args.video)
    app.run()


if __name__ == "__main__":
    main()
