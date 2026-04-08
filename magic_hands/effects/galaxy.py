import random
import math
import cv2
import numpy as np
from utils import dist, midpoint, angle_between


class Galaxy:
    name = "Galaxy"

    def __init__(self):
        self.orbit_angles = [0.0, 0.0, 0.0]
        self.orbit_speeds = [0.8, -1.2, 0.5]
        self.label_timer = 0
        self.labels = []  # (landmark_idx, label_text, frames_left)

    def draw(self, frame, overlay, hands, particles, t, clapped):
        h, w = frame.shape[:2]

        if len(hands) == 0:
            return frame

        if len(hands) == 1:
            # Single hand: sparkles from fingertips
            hand = hands[0]
            for tip in hand['tips']:
                if random.random() < 0.3:
                    particles.emit(tip[0], tip[1], 1,
                                   vx=random.uniform(-1, 1),
                                   vy=random.uniform(-2, 0),
                                   life=0.6, size=1,
                                   color=(255, 255, 255))
            return frame

        h0, h1 = hands[0], hands[1]
        c0, c1 = h0['center'], h1['center']
        mid = midpoint(c0, c1)
        d = dist(c0, c1)
        angle = angle_between(c0, c1)

        if d < 20:
            return frame

        # Clap = star burst
        if clapped:
            particles.emit_burst(mid[0], mid[1], 80,
                                 speed_range=(1.0, 6.0),
                                 life=2.0, size=2,
                                 color=(255, 255, 255))

        # Center glow
        glow_r = int(d * 0.08)
        if glow_r > 2:
            cv2.circle(overlay, (int(mid[0]), int(mid[1])), glow_r,
                       (180, 180, 180), -1, cv2.LINE_AA)
            cv2.circle(overlay, (int(mid[0]), int(mid[1])), glow_r + 5,
                       (60, 60, 60), -1, cv2.LINE_AA)

        # Rotating ellipses (orbits)
        major = d / 2
        minor = major * 0.3
        for i in range(3):
            self.orbit_angles[i] += self.orbit_speeds[i] * 0.02
            orbit_angle = angle + self.orbit_angles[i]
            a_deg = int(math.degrees(orbit_angle))
            axes = (int(major * (0.7 + 0.15 * i)), int(minor * (0.8 + 0.1 * i)))
            color = 100 + i * 40
            cv2.ellipse(overlay, (int(mid[0]), int(mid[1])), axes,
                        a_deg, 0, 360, (color, color, color), 1, cv2.LINE_AA)

        # Thin lines finger-to-finger
        for i in range(5):
            p1 = h0['tips'][i]
            p2 = h1['tips'][i]
            cv2.line(overlay, (int(p1[0]), int(p1[1])),
                     (int(p2[0]), int(p2[1])),
                     (140, 140, 140), 1, cv2.LINE_AA)

        # Star particles spawning in elliptical area
        if random.random() < 0.4:
            # Random point in ellipse
            rand_angle = random.uniform(0, 2 * math.pi)
            rand_r = random.uniform(0, 1) ** 0.5
            px = mid[0] + math.cos(rand_angle + angle) * major * rand_r
            py = mid[1] + math.sin(rand_angle + angle) * minor * rand_r
            particles.emit(px, py, 1,
                           vx=random.uniform(-0.3, 0.3),
                           vy=random.uniform(-0.3, 0.3),
                           life=1.5, size=1,
                           color=(255, 255, 255))

        # Labels on some landmarks
        self.label_timer += 1
        if self.label_timer % 30 == 0:
            # Add a new label to a random landmark
            hand_choice = random.choice([h0, h1])
            lm_idx = random.randint(0, 20)
            label = f"#{random.randint(1, 99):03d}"
            self.labels.append((hand_choice['all_landmarks'][lm_idx], label, 45))

        alive_labels = []
        for pos, text, frames in self.labels:
            if frames > 0:
                alpha = min(1.0, frames / 20.0)
                c = int(120 * alpha)
                cv2.putText(overlay, text,
                            (int(pos[0]) + 5, int(pos[1]) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.25,
                            (c, c, c), 1, cv2.LINE_AA)
                alive_labels.append((pos, text, frames - 1))
        self.labels = alive_labels

        return frame
