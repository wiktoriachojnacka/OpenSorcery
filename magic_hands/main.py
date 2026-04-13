#!/usr/bin/env python3
"""
Magic Hands — real-time hand tracking VFX with webcam.
Controls:
  1-4  Switch effect (Electric Webs / Bendy Fabric / Galaxy / Dr. Strange)
  D    Toggle dark background
  C    Toggle chromatic aberration
  S    Screenshot
  Q/ESC Quit
"""

import sys
import os
import time

# Ensure package imports work when running from this directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from hand_tracker import HandTracker
from particles import Particles
from clap_detector import ClapDetector
from effects.electric_webs import ElectricWebs
from effects.bendy_fabric import BendyFabric
from effects.galaxy import Galaxy
from effects.dr_strange import DrStrange


def apply_chromatic_aberration(frame, shift=2):
    """Shift R and B channels in opposite directions."""
    h, w = frame.shape[:2]
    result = frame.copy()
    # Shift red channel right
    result[:, shift:, 2] = frame[:, :w - shift, 2]
    # Shift blue channel left
    result[:, :w - shift, 0] = frame[:, shift:, 0]
    return result


def list_cameras(max_index=5):
    """Try to open cameras 0..max_index and return list of working indexes."""
    working = []
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                working.append(i)
            cap.release()
    return working


def main():
    # Camera index from CLI (default 0)
    cam_index = 0
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg == "--list":
            print("Scanning cameras...")
            found = list_cameras()
            print(f"Working camera indexes: {found}")
            print("Run: python main.py <index>")
            sys.exit(0)
        try:
            cam_index = int(arg)
        except ValueError:
            print(f"Invalid camera index: {arg}")
            sys.exit(1)

    print(f"Opening camera {cam_index}...")
    # CAP_DSHOW is faster/more reliable on Windows
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print(f"Error: Cannot open camera {cam_index}.")
        print("Try: python main.py --list  (to see available cameras)")
        sys.exit(1)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera opened: {actual_w}x{actual_h}")

    tracker = HandTracker()
    particles = Particles(limit=800)
    clap_detector = ClapDetector()

    effects = [ElectricWebs(), BendyFabric(), Galaxy(), DrStrange()]
    current_idx = 0
    current_effect = effects[current_idx]

    dark_bg = False
    chroma_ab = False
    t = 0.0
    fps_time = time.time()
    fps_val = 0

    print(f"Effect: {current_effect.name}")
    print("Keys: 1-4 effects, D dark, C chroma, S screenshot, Q quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # Mirror
        h, w = frame.shape[:2]

        # Hand tracking
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hands_data = tracker.process(rgb, w, h)

        # Clap detection
        now = time.time()
        centers = [hd['center'] for hd in hands_data]
        clapped = clap_detector.update(centers, now)

        # Dark background
        if dark_bg:
            frame = (frame.astype(np.float32) * 0.15).astype(np.uint8)

        # Overlay for additive effects
        overlay = np.zeros_like(frame)

        # Apply current effect
        frame = current_effect.draw(frame, overlay, hands_data, particles, t, clapped)

        # Particles
        particles.update_and_draw(overlay)

        # Additive blending
        glow = cv2.GaussianBlur(overlay, (11, 11), 0)
        frame = cv2.add(frame, glow)
        frame = cv2.add(frame, overlay)

        # Global chromatic aberration
        if chroma_ab:
            frame = apply_chromatic_aberration(frame, shift=3)

        # HUD
        cv2.putText(frame, f"[{current_idx + 1}] {current_effect.name}",
                     (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                     (255, 255, 255), 2, cv2.LINE_AA)
        hand_count = len(hands_data)
        cv2.putText(frame, f"Hands: {hand_count}",
                     (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                     (200, 200, 200), 1, cv2.LINE_AA)

        # FPS counter
        frame_count = getattr(main, '_fc', 0) + 1
        main._fc = frame_count
        elapsed = time.time() - fps_time
        if elapsed > 0.5:
            fps_val = int(frame_count / elapsed)
            main._fc = 0
            fps_time = time.time()
        cv2.putText(frame, f"FPS: {fps_val}",
                     (w - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                     (200, 200, 200), 1, cv2.LINE_AA)

        # Show flags
        flags = []
        if dark_bg:
            flags.append("DARK")
        if chroma_ab:
            flags.append("CA")
        if flags:
            cv2.putText(frame, " | ".join(flags),
                         (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                         (150, 150, 150), 1, cv2.LINE_AA)

        cv2.imshow("Magic Hands", frame)

        # Key handling
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # Q or ESC
            break
        elif key == ord('1'):
            current_idx = 0
        elif key == ord('2'):
            current_idx = 1
        elif key == ord('3'):
            current_idx = 2
        elif key == ord('4'):
            current_idx = 3
        elif key == ord('d'):
            dark_bg = not dark_bg
            print(f"Dark background: {'ON' if dark_bg else 'OFF'}")
        elif key == ord('c'):
            chroma_ab = not chroma_ab
            print(f"Chromatic aberration: {'ON' if chroma_ab else 'OFF'}")
        elif key == ord('s'):
            filename = f"screenshot_{int(time.time())}.png"
            cv2.imwrite(filename, frame)
            print(f"Screenshot saved: {filename}")

        if current_idx != effects.index(current_effect):
            current_effect = effects[current_idx]
            print(f"Effect: {current_effect.name}")

        t += 1 / 30.0  # Approximate time increment

    cap.release()
    cv2.destroyAllWindows()
    tracker.release()
    print("Bye!")


if __name__ == "__main__":
    main()
