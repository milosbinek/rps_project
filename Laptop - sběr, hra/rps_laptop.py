#!/usr/bin/env python3
"""
Kámen–nůžky–papír s kamerou notebooku (bez JetBota).

Sběr fotek:   python rps_laptop.py collect --data dataset_laptop
Hra:          python rps_laptop.py play --model rps_MobileNetV2.keras

Instalace:    pip install opencv-python numpy      (pro hru je potřeba i tensorflow)
Pozn.: kód spouštěj přímo ve Windows (ne ve WSL), kamera se do WSL2 běžně nepředává.
"""
import argparse
import os
import random
import sys
import time

import cv2
import numpy as np

CLASSES = ["kamen", "nuzky", "papir"]
NAMES = {0: "KAMEN", 1: "NUZKY", 2: "PAPIR"}       # cv2.putText neumí diakritiku
BEATS = {0: 1, 1: 2, 2: 0}                         # kámen porazí nůžky, nůžky papír, papír kámen
IMG = 224
WINDOW = "Kamen - nuzky - papir"
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---------------------------------------------------------------- kamera a obraz
def open_camera(index):
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)       # rychlejší start na Windows
    else:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"Kameru {index} se nepodařilo otevřít. Zkus --camera 1 nebo zavři aplikace, které ji používají.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def read_frame(cap, mirror):
    ok, frame = cap.read()
    if not ok:
        return None
    return cv2.flip(frame, 1) if mirror else frame


def square_box(frame):
    h, w = frame.shape[:2]
    s = min(h, w)
    return (w - s) // 2, (h - s) // 2, s


def crop_resize(frame):
    """Střed snímku jako čtverec 224x224 (BGR). Přesně tohle vidí model a tohle se ukládá."""
    x0, y0, s = square_box(frame)
    return cv2.resize(frame[y0:y0 + s, x0:x0 + s], (IMG, IMG), interpolation=cv2.INTER_AREA)


def draw_text(img, text, org, scale=0.8, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_guide(img):
    x0, y0, s = square_box(img)
    cv2.rectangle(img, (x0, y0), (x0 + s, y0 + s), (0, 200, 255), 2)


def draw_center_text(img, text, scale, color):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 6)
    h, w = img.shape[:2]
    draw_text(img, text, ((w - tw) // 2, (h + th) // 2), scale, color, 6)


# ---------------------------------------------------------------- sběr fotek
def run_collect(args):
    for c in CLASSES:
        os.makedirs(os.path.join(args.data, c), exist_ok=True)
    counts = {i: len([f for f in os.listdir(os.path.join(args.data, c)) if f.endswith(".jpg")])
              for i, c in enumerate(CLASSES)}

    cap = open_camera(args.camera)
    label, recording, last, idx = 0, False, 0.0, 0
    session = time.strftime("%Y%m%d_%H%M%S")

    while True:
        frame = read_frame(cap, not args.no_mirror)
        if frame is None:
            continue
        now = time.monotonic()
        if recording and now - last >= 1.0 / args.fps:
            last = now
            idx += 1
            path = os.path.join(args.data, CLASSES[label], f"img_{session}_{idx:06d}.jpg")
            cv2.imwrite(path, crop_resize(frame), [cv2.IMWRITE_JPEG_QUALITY, 90])
            counts[label] += 1

        view = frame.copy()
        draw_guide(view)
        draw_text(view, f"Trida: {NAMES[label]}  (klavesy 1/2/3)", (20, 40), 1.0, (0, 255, 255))
        draw_text(view, "  |  ".join(f"{NAMES[i]} {counts[i]}" for i in range(3)), (20, 80), 0.8)
        if recording:
            draw_text(view, "REC  (SPACE = stop)", (20, 120), 0.9, (0, 0, 255))
        else:
            draw_text(view, "SPACE = start sberu, Q = konec", (20, 120), 0.8)
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            recording = not recording
            last = 0.0
        elif key in (ord("1"), ord("2"), ord("3")):
            label = key - ord("1")
            recording = False

    cap.release()
    cv2.destroyAllWindows()
    print("Hotovo. Počty fotek:", {CLASSES[i]: counts[i] for i in range(3)}, "| složka:", os.path.abspath(args.data))


# ---------------------------------------------------------------- model
class Predictor:
    """Načte .keras nebo .tflite. Vstup: RGB 224x224, hodnoty 0-255 (model má Rescaling uvnitř)."""

    def __init__(self, path, scale="none"):
        import tensorflow as tf
        self.scale = scale
        self.tflite = path.endswith(".tflite")
        if self.tflite:
            self.interp = tf.lite.Interpreter(model_path=path)
            self.interp.allocate_tensors()
            self.inp = self.interp.get_input_details()[0]
            self.out = self.interp.get_output_details()[0]
        else:
            self.model = tf.keras.models.load_model(path, compile=False)

    def __call__(self, bgr224):
        rgb = cv2.cvtColor(bgr224, cv2.COLOR_BGR2RGB)
        if self.tflite and self.inp["dtype"] == np.uint8:
            x = rgb.astype(np.uint8)
        else:
            x = rgb.astype(np.float32)
            if self.scale == "0_1":
                x /= 255.0
            elif self.scale == "-1_1":
                x = x / 127.5 - 1.0
        x = x[None]
        if self.tflite:
            self.interp.set_tensor(self.inp["index"], x)
            self.interp.invoke()
            y = self.interp.get_tensor(self.out["index"])[0].astype(np.float32)
        else:
            y = np.asarray(self.model(x, training=False))[0].astype(np.float32)
        if abs(float(y.sum()) - 1.0) > 0.01 or y.min() < 0:      # logity -> softmax
            e = np.exp(y - y.max())
            y = e / e.sum()
        return y


# ---------------------------------------------------------------- hra
def decide(player, robot):
    if player == robot:
        return "draw"
    return "player" if BEATS[player] == robot else "robot"


def run_play(args):
    predictor = Predictor(args.model, args.scale)
    cap = open_camera(args.camera)

    score = {"player": 0, "robot": 0, "draw": 0}
    state, t0, robot_choice, probs = "idle", 0.0, 0, []
    result_lines, result_color = [], (255, 255, 255)
    live_text, last_live, last_probe = "", 0.0, 0.0

    while True:
        frame = read_frame(cap, not args.no_mirror)
        if frame is None:
            continue
        now = time.monotonic()
        view = frame.copy()
        draw_guide(view)

        if state == "idle" or state == "result":
            if now - last_live > 0.3:                           # živý náhled, co model vidí
                last_live = now
                p = predictor(crop_resize(frame))
                i = int(np.argmax(p))
                live_text = f"Vidim: {NAMES[i]} ({p[i] * 100:.0f} %)"
            draw_text(view, live_text, (20, 120), 0.8, (200, 200, 200))

        if state == "idle":
            draw_text(view, "SPACE = hrat kolo", (20, 160), 0.9, (0, 255, 255))

        elif state == "countdown":
            el = now - t0
            if el >= 2.4:
                state, t0, probs, last_probe = "capture", now, [], 0.0
            else:
                draw_center_text(view, str(3 - int(el / 0.8)), 6.0, (0, 255, 255))

        elif state == "capture":
            draw_center_text(view, "UKAZ GESTO!", 2.0, (0, 255, 0))
            if now - last_probe >= 0.08:
                last_probe = now
                probs.append(predictor(crop_resize(frame)))
            if len(probs) >= args.frames:
                mean = np.mean(probs, axis=0)
                player = int(np.argmax(mean))
                conf = float(mean[player])
                if conf < args.threshold:
                    result_lines = [f"Nepoznal jsem gesto ({conf * 100:.0f} %)", "Zkus to znovu"]
                    result_color = (0, 165, 255)
                else:
                    outcome = decide(player, robot_choice)
                    score[outcome] += 1
                    who = {"player": "BOD PRO TEBE", "robot": "BOD PRO ROBOTA", "draw": "REMIZA"}[outcome]
                    result_lines = [f"Ty: {NAMES[player]} ({conf * 100:.0f} %)   Robot: {NAMES[robot_choice]}", who]
                    result_color = {"player": (0, 255, 0), "robot": (0, 0, 255), "draw": (255, 255, 0)}[outcome]
                state, t0 = "result", now

        elif state == "result":
            for k, line in enumerate(result_lines):
                draw_text(view, line, (20, 200 + 50 * k), 1.0, result_color, 3)
            draw_text(view, "SPACE = dalsi kolo", (20, 320), 0.8, (0, 255, 255))

        draw_text(view, f"Hrac {score['player']} : {score['robot']} Robot   (remizy {score['draw']})",
                  (20, 40), 1.0, (255, 255, 255))
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            score = {"player": 0, "robot": 0, "draw": 0}
        if key == ord(" ") and state in ("idle", "result"):
            robot_choice = random.randint(0, 2)         # robot si vybere dřív, než hráč ukáže gesto
            state, t0 = "countdown", now

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------- spuštění
def main():
    ap = argparse.ArgumentParser(description="Kámen-nůžky-papír s kamerou notebooku")
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("collect", "play"):
        p = sub.add_parser(name)
        p.add_argument("--camera", type=int, default=0, help="index kamery (0 = vestavěná)")
        p.add_argument("--no-mirror", action="store_true", help="nezrcadlit obraz")
    sub.choices["collect"].add_argument("--data", default="dataset_laptop", help="složka pro fotky")
    sub.choices["collect"].add_argument("--fps", type=float, default=5.0, help="snímků za sekundu")
    pl = sub.choices["play"]
    pl.add_argument("--model", required=True, help="cesta k .keras nebo .tflite")
    pl.add_argument("--scale", default="none", choices=["none", "0_1", "-1_1"], help="škálování vstupu modelu")
    pl.add_argument("--threshold", type=float, default=0.6, help="minimální jistota rozpoznání")
    pl.add_argument("--frames", type=int, default=8, help="kolik snímků se průměruje")
    args = ap.parse_args()
    run_collect(args) if args.mode == "collect" else run_play(args)


if __name__ == "__main__":
    main()
