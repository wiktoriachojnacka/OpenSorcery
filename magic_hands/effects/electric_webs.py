import random
import math
import cv2
import numpy as np
from utils import dist, midpoint


class ElectricWebs:
    name = "Electric Webs"

    def __init__(self):
        self.intensity = 0.0
        self.active = False

    def draw(self, frame, overlay, hands, particles, t, clapped):
        h, w = frame.shape[:2]

        if clapped and len(hands) >= 2:
            self.intensity = 1.0
            self.active = True
            # Burst from clap point
            mid = midpoint(hands[0]['center'], hands[1]['center'])
            particles.emit_burst(mid[0], mid[1], 60,
                                 speed_range=(2.0, 8.0),
                                 life=1.5, size=3,
                                 color=(255, 200, 150))

        if self.intensity > 0:
            self.intensity *= 0.995
        if self.intensity < 0.01:
            self.intensity = 0.0
            self.active = False

        if len(hands) < 2:
            # Single hand: subtle sparkles on fingertips
            if len(hands) == 1:
                for tip in hands[0]['tips']:
                    ix, iy = int(tip[0]), int(tip[1])
                    alpha = 0.3 + 0.2 * math.sin(t * 5)
                    c = int(180 * alpha)
                    cv2.circle(overlay, (ix, iy), 5, (c, c, 255), -1, cv2.LINE_AA)
            return frame

        h0, h1 = hands[0], hands[1]

        # Fingertip glow (always)
        for hand in [h0, h1]:
            for tip in hand['tips']:
                ix, iy = int(tip[0]), int(tip[1])
                glow_alpha = 0.4 + 0.3 * math.sin(t * 4)
                r = int(12 * glow_alpha)
                c = int(200 * glow_alpha)
                cv2.circle(overlay, (ix, iy), r, (c, c, 255), -1, cv2.LINE_AA)

        if not self.active:
            return frame

        intensity = self.intensity

        # Primary lines: matching fingers
        for i in range(5):
            p1 = h0['tips'][i]
            p2 = h1['tips'][i]
            self._draw_electric_line(overlay, p1, p2, intensity, t, primary=True)

            # Spawn particles along line occasionally
            if random.random() < 0.1:
                particles.emit_along_line(p1[0], p1[1], p2[0], p2[1], 1,
                                          vx=random.uniform(-0.5, 0.5),
                                          vy=random.uniform(-0.5, 0.5),
                                          life=0.8, size=2,
                                          color=(255, 200, 150))

        # Cross lines with less intensity
        cross_pairs = [(0, 2), (1, 3), (2, 4), (3, 0), (4, 1)]
        for i, j in cross_pairs:
            p1 = h0['tips'][i]
            p2 = h1['tips'][j]
            self._draw_electric_line(overlay, p1, p2, intensity * 0.4, t, primary=False)

        return frame

    def _draw_electric_line(self, overlay, p1, p2, intensity, t, primary=True):
        segments = 18
        d = dist(p1, p2)
        if d < 5:
            return

        # Direction and normal
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        nx = -dy / d
        ny = dx / d

        jitter_amp = d * 0.04 if primary else d * 0.025
        wave_amp = d * 0.02

        points = []
        for s in range(segments + 1):
            frac = s / segments
            bx = p1[0] + dx * frac
            by = p1[1] + dy * frac

            # Taper jitter at endpoints
            envelope = math.sin(frac * math.pi)

            # Random jitter
            jit = random.gauss(0, jitter_amp) * envelope
            # Slow sine wave
            wave = math.sin(frac * math.pi * 3 + t * 3) * wave_amp * envelope

            offset = jit + wave
            px = int(bx + nx * offset)
            py = int(by + ny * offset)
            points.append((px, py))

        alpha = int(255 * intensity)
        if primary:
            color = (alpha, alpha, min(255, int(alpha * 1.1)))
        else:
            color = (int(alpha * 0.5), int(alpha * 0.5), int(alpha * 0.7))

        thickness = 2 if primary else 1
        pts = np.array(points, dtype=np.int32)
        cv2.polylines(overlay, [pts], False, color, thickness, cv2.LINE_AA)
