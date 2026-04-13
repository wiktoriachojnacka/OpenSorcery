import random
import math
import cv2
import numpy as np
from utils import dist, midpoint, rotate_point


# Energy colors in BGR
ENERGY_COLORS = [
    (0, 100, 255),
    (0, 180, 255),
    (0, 255, 255),
    (30, 200, 255),
    (0, 50, 200),
]


class DrStrange:
    name = "Dr. Strange"

    def __init__(self):
        self.mandala_angle = 0.0

    def draw(self, frame, overlay, hands, particles, t, clapped):
        if len(hands) < 2:
            if len(hands) == 1:
                self._draw_mandala(overlay, hands[0]['center'],
                                   hands[0]['palm_size'] * 0.6, t)
            return frame

        h0, h1 = hands[0], hands[1]
        c0, c1 = h0['center'], h1['center']
        d = dist(c0, c1)

        if d < 20:
            return frame

        mid = midpoint(c0, c1)

        # Clap burst
        if clapped:
            for color in ENERGY_COLORS:
                particles.emit_burst(mid[0], mid[1], 15,
                                     speed_range=(2.0, 7.0),
                                     life=1.5, size=3, color=color)

        # Energy beams between palms
        num_beams = 4
        amp = d * 0.06
        for b in range(num_beams):
            color = ENERGY_COLORS[b % len(ENERGY_COLORS)]
            phase = b * 1.3
            self._draw_energy_beam(overlay, c0, c1, amp, t, phase, color)

            # Particles along beams
            if random.random() < 0.15:
                particles.emit_along_line(
                    c0[0], c0[1], c1[0], c1[1], 1,
                    vx=random.uniform(-0.5, 0.5),
                    vy=random.uniform(-0.5, 0.5),
                    life=0.8, size=2,
                    color=random.choice(ENERGY_COLORS))

        # Mandalas on each hand
        r0 = h0['palm_size'] * 0.5
        r1 = h1['palm_size'] * 0.5
        self._draw_mandala(overlay, c0, r0, t)
        self._draw_mandala(overlay, c1, r1, t)

        # Particles orbiting mandalas
        for hand in [h0, h1]:
            if random.random() < 0.2:
                angle = random.uniform(0, 2 * math.pi)
                r = hand['palm_size'] * 0.4
                px = hand['center'][0] + math.cos(angle) * r
                py = hand['center'][1] + math.sin(angle) * r
                particles.emit(px, py, 1,
                               vx=math.cos(angle + 1.5) * 1.5,
                               vy=math.sin(angle + 1.5) * 1.5,
                               life=0.7, size=2,
                               color=random.choice(ENERGY_COLORS))

        return frame

    def _draw_energy_beam(self, overlay, p1, p2, amp, t, phase, color):
        segments = 25
        d = dist(p1, p2)
        if d < 5:
            return

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        nx = -dy / d
        ny = dx / d

        points = []
        for s in range(segments + 1):
            frac = s / segments
            bx = p1[0] + dx * frac
            by = p1[1] + dy * frac
            envelope = math.sin(frac * math.pi)

            # Two harmonics
            wave1 = math.sin(frac * math.pi * 4 + t * 3 + phase) * amp
            wave2 = math.sin(frac * math.pi * 7 + t * 5 + phase * 2) * amp * 0.3
            offset = (wave1 + wave2) * envelope

            px = int(bx + nx * offset)
            py = int(by + ny * offset)
            points.append((px, py))

        pts = np.array(points, dtype=np.int32)
        cv2.polylines(overlay, [pts], False, color, 2, cv2.LINE_AA)

    def _draw_mandala(self, overlay, center, radius, t):
        cx, cy = int(center[0]), int(center[1])
        r = max(10, int(radius))

        self.mandala_angle = t * 0.8

        # Rings
        for i, frac in enumerate([0.5, 0.75, 1.0]):
            ring_r = int(r * frac)
            color = ENERGY_COLORS[i % len(ENERGY_COLORS)]
            cv2.circle(overlay, (cx, cy), ring_r, color, 1, cv2.LINE_AA)

        # Spokes (8 lines rotating)
        num_spokes = 8
        for i in range(num_spokes):
            angle = self.mandala_angle + i * (2 * math.pi / num_spokes)
            ex = cx + int(math.cos(angle) * r)
            ey = cy + int(math.sin(angle) * r)
            cv2.line(overlay, (cx, cy), (ex, ey),
                     ENERGY_COLORS[i % len(ENERGY_COLORS)], 1, cv2.LINE_AA)

        # Inner triangle (rotating)
        tri_r = r * 0.4
        tri_angle = -self.mandala_angle * 1.5
        tri_pts = []
        for i in range(3):
            a = tri_angle + i * (2 * math.pi / 3)
            px = cx + int(math.cos(a) * tri_r)
            py = cy + int(math.sin(a) * tri_r)
            tri_pts.append((px, py))
        tri_pts_np = np.array(tri_pts, dtype=np.int32)
        cv2.polylines(overlay, [tri_pts_np], True,
                      (0, 180, 255), 1, cv2.LINE_AA)

        # Inner square (rotating opposite)
        sq_r = r * 0.3
        sq_angle = self.mandala_angle * 1.2
        sq_pts = []
        for i in range(4):
            a = sq_angle + i * (math.pi / 2)
            px = cx + int(math.cos(a) * sq_r)
            py = cy + int(math.sin(a) * sq_r)
            sq_pts.append((px, py))
        sq_pts_np = np.array(sq_pts, dtype=np.int32)
        cv2.polylines(overlay, [sq_pts_np], True,
                      (0, 100, 255), 1, cv2.LINE_AA)

        # Runes (short marks on outer orbit)
        num_runes = 12
        rune_r = r * 0.85
        for i in range(num_runes):
            a = self.mandala_angle * 0.5 + i * (2 * math.pi / num_runes)
            rx = cx + int(math.cos(a) * rune_r)
            ry = cy + int(math.sin(a) * rune_r)
            ex = rx + int(math.cos(a + 0.3) * 4)
            ey = ry + int(math.sin(a + 0.3) * 4)
            cv2.line(overlay, (rx, ry), (ex, ey),
                     (0, 140, 200), 1, cv2.LINE_AA)

        # Center glow
        cv2.circle(overlay, (cx, cy), max(3, r // 5),
                   (0, 200, 255), -1, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), max(5, r // 4),
                   (0, 80, 120), -1, cv2.LINE_AA)
