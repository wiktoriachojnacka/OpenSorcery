import random
import math
import cv2
import numpy as np
from utils import dist, midpoint, angle_between, clamp, smooth_value


# Color palettes (BGR)
COLOR_CLOSED = (255, 180, 80)   # blue-white (closed fist = cool energy)
COLOR_OPEN = (50, 150, 255)     # orange (open hand = warm magic)
COLOR_BOND = (100, 255, 255)    # yellow-white (strong bond)


def lerp_color(c1, c2, t):
    t = clamp(t, 0.0, 1.0)
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def hand_openness(hand):
    """
    Returns 0..1 where 0 = closed fist, 1 = fully open hand.
    Measured as average distance from each fingertip to palm center,
    normalized by palm_size.
    """
    tips = hand['tips']
    center = hand['center']
    palm = hand['palm_size']
    if palm < 1:
        return 0.5
    avg = sum(dist(t, center) for t in tips) / len(tips)
    # Normalize: closed fist ~0.6*palm, open hand ~1.6*palm
    ratio = avg / palm
    return clamp((ratio - 0.6) / 1.0, 0.0, 1.0)


class GestureVFX:
    """
    Unified gesture-driven VFX. Visuals morph continuously based on:
      - hand distance (close = strong bond, far = stretched field)
      - hand openness (fist = focused beam, open = scattered particles)
      - hand movement speed (fast = extra sparks)
    """
    name = "Gesture VFX"

    def __init__(self):
        self.prev_c0 = None
        self.prev_c1 = None
        self.speed_smooth = 0.0
        self.bond_flash = 0.0  # flashes up when hands suddenly come close
        self.prev_dist = None

    # ---------- main entry ----------
    def draw(self, frame, overlay, hands, particles, t, clapped):
        h, w = frame.shape[:2]

        if len(hands) == 0:
            return frame

        # Single hand: aura + sparks
        if len(hands) == 1:
            self._draw_single_hand(overlay, hands[0], particles, t)
            return frame

        h0, h1 = hands[0], hands[1]
        c0, c1 = h0['center'], h1['center']
        d = dist(c0, c1)

        # Avg palm size for normalization
        avg_palm = (h0['palm_size'] + h1['palm_size']) / 2
        if avg_palm < 1:
            return frame

        # Distance normalized: 0 = touching, 1 = very far
        d_norm = clamp(d / (avg_palm * 6), 0.0, 1.0)
        # Bond strength: close hands = strong bond
        bond = 1.0 - d_norm

        # Openness of each hand, and combined
        op0 = hand_openness(h0)
        op1 = hand_openness(h1)
        openness = (op0 + op1) / 2

        # Movement speed (pixels per frame)
        speed = 0.0
        if self.prev_c0 is not None:
            s0 = dist(self.prev_c0, c0)
            s1 = dist(self.prev_c1, c1)
            speed = (s0 + s1) / 2
        self.prev_c0 = c0
        self.prev_c1 = c1
        self.speed_smooth = smooth_value(self.speed_smooth, speed, 0.3)

        # Bond flash when hands rapidly close
        if self.prev_dist is not None:
            closing_speed = self.prev_dist - d
            if closing_speed > 10 and d < avg_palm * 2:
                self.bond_flash = min(1.0, self.bond_flash + 0.5)
        self.prev_dist = d
        self.bond_flash *= 0.9

        # If the clap detector fired, pump the flash
        if clapped:
            self.bond_flash = 1.0
            mid = midpoint(c0, c1)
            for _ in range(80):
                ang = random.uniform(0, 2 * math.pi)
                sp = random.uniform(2, 8)
                particles.emit(mid[0], mid[1], 1,
                               vx=math.cos(ang) * sp,
                               vy=math.sin(ang) * sp,
                               life=1.5, size=3,
                               color=lerp_color(COLOR_CLOSED, COLOR_OPEN, openness))

        # ---------- draw layers ----------
        self._draw_aura(overlay, h0, op0, self.speed_smooth)
        self._draw_aura(overlay, h1, op1, self.speed_smooth)

        self._draw_bond_beam(overlay, c0, c1, bond, openness, t)

        # Extra orbits when hands are apart (galaxy mode emerges)
        if d_norm > 0.4:
            self._draw_orbits(overlay, c0, c1, d_norm, openness, t)

        # Central glow scales with bond
        self._draw_central_glow(overlay, c0, c1, bond)

        # Flash ring when bond flashes
        if self.bond_flash > 0.05:
            self._draw_flash_ring(overlay, c0, c1, self.bond_flash)

        # Fingertip sparks: style depends on openness
        self._emit_finger_particles(particles, h0, op0, self.speed_smooth, openness)
        self._emit_finger_particles(particles, h1, op1, self.speed_smooth, openness)

        # Particles along the beam (more when bond is strong)
        beam_rate = 0.05 + 0.4 * bond
        if random.random() < beam_rate:
            color = lerp_color(COLOR_CLOSED, COLOR_OPEN, openness)
            particles.emit_along_line(c0[0], c0[1], c1[0], c1[1], 1,
                                      vx=random.uniform(-0.4, 0.4),
                                      vy=random.uniform(-0.4, 0.4),
                                      life=0.8, size=2, color=color)

        # HUD hint
        cv2.putText(overlay,
                    f"bond {bond:.2f}  open {openness:.2f}  v {int(self.speed_smooth)}",
                    (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (180, 180, 180), 1, cv2.LINE_AA)

        return frame

    # ---------- layers ----------
    def _draw_aura(self, overlay, hand, openness, speed):
        cx, cy = int(hand['center'][0]), int(hand['center'][1])
        palm = hand['palm_size']
        # Aura radius: bigger when open
        base_r = int(palm * (0.6 + openness * 0.9))
        # Multiple concentric circles
        rings = 3
        for i in range(rings):
            rr = base_r + i * 6
            intensity = (1.0 - i / rings) * (0.4 + 0.6 * openness)
            # Color shifts with openness
            c = lerp_color(COLOR_CLOSED, COLOR_OPEN, openness)
            c = tuple(int(v * intensity) for v in c)
            cv2.circle(overlay, (cx, cy), rr, c, 1, cv2.LINE_AA)

        # Extra speed streaks for fast movement
        if speed > 6:
            streak = int(clamp(speed / 2, 3, 30))
            sc = lerp_color(COLOR_CLOSED, COLOR_OPEN, openness)
            cv2.circle(overlay, (cx, cy), streak, sc, 2, cv2.LINE_AA)

    def _draw_bond_beam(self, overlay, p1, p2, bond, openness, t):
        d = dist(p1, p2)
        if d < 4:
            return
        segments = 22
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        nx = -dy / d
        ny = dx / d

        # Thickness: 1..6 based on bond
        thickness = max(1, int(1 + bond * 5))
        # Amplitude grows with openness (more chaotic when open)
        amp = d * (0.02 + 0.08 * openness)
        # Number of harmonics grows with openness
        harmonics = 1 + int(openness * 3)

        pts = []
        for s in range(segments + 1):
            frac = s / segments
            bx = p1[0] + dx * frac
            by = p1[1] + dy * frac
            env = math.sin(frac * math.pi)
            offset = 0.0
            for h_i in range(1, harmonics + 1):
                offset += math.sin(frac * math.pi * (2 * h_i) + t * (2 + h_i) + h_i) * amp / h_i
            offset *= env
            # Jitter when very open
            if openness > 0.7:
                offset += random.gauss(0, amp * 0.2) * env
            px = int(bx + nx * offset)
            py = int(by + ny * offset)
            pts.append((px, py))

        base_color = lerp_color(COLOR_CLOSED, COLOR_OPEN, openness)
        # When bond is very strong, color shifts toward bond/bright
        final_color = lerp_color(base_color, COLOR_BOND, bond * 0.6)

        arr = np.array(pts, dtype=np.int32)
        cv2.polylines(overlay, [arr], False, final_color, thickness, cv2.LINE_AA)

        # Secondary thin beams for "richness" when open
        if openness > 0.3:
            extra = 1 + int(openness * 3)
            for _ in range(extra):
                phase = random.uniform(0, 6.28)
                pts2 = []
                for s in range(segments + 1):
                    frac = s / segments
                    bx = p1[0] + dx * frac
                    by = p1[1] + dy * frac
                    env = math.sin(frac * math.pi)
                    off = math.sin(frac * math.pi * 3 + t * 4 + phase) * amp * 1.4 * env
                    pts2.append((int(bx + nx * off), int(by + ny * off)))
                arr2 = np.array(pts2, dtype=np.int32)
                dim = tuple(v // 2 for v in final_color)
                cv2.polylines(overlay, [arr2], False, dim, 1, cv2.LINE_AA)

    def _draw_orbits(self, overlay, p1, p2, d_norm, openness, t):
        mid = midpoint(p1, p2)
        d = dist(p1, p2)
        angle = angle_between(p1, p2)
        major = d / 2
        minor = major * (0.2 + 0.2 * openness)
        rings = 2 + int(openness * 2)
        for i in range(rings):
            a_deg = int(math.degrees(angle) + t * (40 + i * 20) * (1 - 2 * (i % 2)))
            axes = (int(major * (0.6 + 0.2 * i)),
                    int(minor * (0.7 + 0.15 * i)))
            if axes[0] < 3 or axes[1] < 3:
                continue
            intensity = int(120 * d_norm * (0.6 + 0.4 * (1 - i / rings)))
            c = (intensity, intensity, intensity)
            cv2.ellipse(overlay, (int(mid[0]), int(mid[1])), axes,
                        a_deg, 0, 360, c, 1, cv2.LINE_AA)

    def _draw_central_glow(self, overlay, p1, p2, bond):
        if bond < 0.05:
            return
        mid = midpoint(p1, p2)
        r = int(8 + bond * 35)
        c = lerp_color((80, 80, 80), COLOR_BOND, bond)
        cv2.circle(overlay, (int(mid[0]), int(mid[1])), r, c, -1, cv2.LINE_AA)
        cv2.circle(overlay, (int(mid[0]), int(mid[1])), r + 6,
                   tuple(v // 3 for v in c), -1, cv2.LINE_AA)

    def _draw_flash_ring(self, overlay, p1, p2, flash):
        mid = midpoint(p1, p2)
        r = int(20 + (1.0 - flash) * 120)
        c = tuple(int(v * flash) for v in COLOR_BOND)
        cv2.circle(overlay, (int(mid[0]), int(mid[1])), r, c, 2, cv2.LINE_AA)

    def _emit_finger_particles(self, particles, hand, openness, speed, combined_open):
        """
        Open hand = spray outward from fingertips.
        Closed hand = slow drift back toward palm.
        """
        tips = hand['tips']
        center = hand['center']
        palm = hand['palm_size']
        if palm < 1:
            return
        # Spawn rate scales with openness + speed
        rate = 0.15 + openness * 0.5 + clamp(speed / 50.0, 0, 0.3)
        color = lerp_color(COLOR_CLOSED, COLOR_OPEN, combined_open)
        for tip in tips:
            if random.random() > rate:
                continue
            if openness > 0.4:
                # Spray outward (from center through tip)
                dx = tip[0] - center[0]
                dy = tip[1] - center[1]
                mag = math.sqrt(dx * dx + dy * dy)
                if mag < 0.1:
                    continue
                dx /= mag
                dy /= mag
                sp = 1.0 + openness * 3 + random.uniform(-0.5, 0.5)
                particles.emit(tip[0], tip[1], 1,
                               vx=dx * sp + random.uniform(-0.3, 0.3),
                               vy=dy * sp + random.uniform(-0.3, 0.3),
                               life=0.7 + openness * 0.5,
                               size=2, color=color)
            else:
                # Closed: slow inward drift
                dx = center[0] - tip[0]
                dy = center[1] - tip[1]
                mag = math.sqrt(dx * dx + dy * dy)
                if mag < 0.1:
                    continue
                dx /= mag
                dy /= mag
                sp = 0.3 + random.uniform(0, 0.5)
                particles.emit(tip[0], tip[1], 1,
                               vx=dx * sp,
                               vy=dy * sp,
                               life=0.9, size=2, color=color)

    def _draw_single_hand(self, overlay, hand, particles, t):
        openness = hand_openness(hand)
        cx, cy = int(hand['center'][0]), int(hand['center'][1])
        palm = hand['palm_size']
        # Pulsing aura
        pulse = 0.5 + 0.5 * math.sin(t * 3)
        base_r = int(palm * (0.5 + openness * 0.8))
        c = lerp_color(COLOR_CLOSED, COLOR_OPEN, openness)
        cv2.circle(overlay, (cx, cy), int(base_r * (0.9 + 0.2 * pulse)),
                   c, 1, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), base_r + 10,
                   tuple(v // 3 for v in c), 1, cv2.LINE_AA)
        # Sparks
        self._emit_finger_particles(particles, hand, openness, 0, openness)
