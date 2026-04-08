import random
import math
import cv2
import numpy as np


class Particle:
    __slots__ = ('x', 'y', 'vx', 'vy', 'life', 'max_life', 'size', 'color', 'gravity')

    def __init__(self, x, y, vx=0.0, vy=0.0, life=1.0, size=2, color=(255, 255, 255), gravity=0.0):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.life = life
        self.max_life = life
        self.size = size
        self.color = color
        self.gravity = gravity

    def update(self, dt=1.0):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += self.gravity * dt
        self.vx *= 0.98
        self.vy *= 0.98
        self.life -= dt / 60.0  # ~60fps normalized

    def alive(self):
        return self.life > 0

    def draw(self, frame):
        alpha = max(0.0, self.life / self.max_life)
        ix, iy = int(self.x), int(self.y)
        h, w = frame.shape[:2]
        if ix < 0 or ix >= w or iy < 0 or iy >= h:
            return
        r = max(1, int(self.size * alpha))
        c = (
            int(self.color[0] * alpha),
            int(self.color[1] * alpha),
            int(self.color[2] * alpha),
        )
        cv2.circle(frame, (ix, iy), r, c, -1, cv2.LINE_AA)
        if self.size >= 2:
            glow_r = r + 2
            glow_c = (c[0] // 3, c[1] // 3, c[2] // 3)
            cv2.circle(frame, (ix, iy), glow_r, glow_c, -1, cv2.LINE_AA)


class Particles:
    def __init__(self, limit=800):
        self.particles = []
        self.limit = limit

    def emit(self, x, y, count=1, **kwargs):
        for _ in range(count):
            if len(self.particles) >= self.limit:
                break
            self.particles.append(Particle(x, y, **kwargs))

    def emit_burst(self, x, y, count, speed_range=(1.0, 5.0), **kwargs):
        for _ in range(count):
            if len(self.particles) >= self.limit:
                break
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(speed_range[0], speed_range[1])
            vx = math.cos(angle) * speed
            vy = math.sin(angle) * speed
            self.particles.append(Particle(x, y, vx=vx, vy=vy, **kwargs))

    def emit_along_line(self, x1, y1, x2, y2, count, **kwargs):
        for _ in range(count):
            if len(self.particles) >= self.limit:
                break
            t = random.random()
            px = x1 + (x2 - x1) * t
            py = y1 + (y2 - y1) * t
            self.particles.append(Particle(px, py, **kwargs))

    def update_and_draw(self, frame, dt=1.0):
        alive = []
        for p in self.particles:
            p.update(dt)
            if p.alive():
                p.draw(frame)
                alive.append(p)
        self.particles = alive
