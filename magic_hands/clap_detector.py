import time
from utils import dist


class ClapDetector:
    def __init__(self, cooldown=0.5, distance_threshold=80, speed_threshold=15):
        self.cooldown = cooldown
        self.distance_threshold = distance_threshold
        self.speed_threshold = speed_threshold
        self.last_clap_time = 0
        self.distance_history = []  # last N distances

    def update(self, hand_centers, current_time):
        """
        hand_centers: list of (cx, cy) for each detected hand.
        Returns True if a clap is detected this frame.
        """
        if len(hand_centers) < 2:
            self.distance_history.clear()
            return False

        d = dist(hand_centers[0], hand_centers[1])
        self.distance_history.append(d)

        # Keep last 6 frames of distance
        if len(self.distance_history) > 6:
            self.distance_history.pop(0)

        if len(self.distance_history) < 3:
            return False

        # Average closing speed over last 5 frames
        speeds = []
        for i in range(1, len(self.distance_history)):
            speeds.append(self.distance_history[i - 1] - self.distance_history[i])

        avg_speed = sum(speeds) / len(speeds)

        if (
            avg_speed > self.speed_threshold
            and d < self.distance_threshold
            and (current_time - self.last_clap_time) > self.cooldown
        ):
            self.last_clap_time = current_time
            self.distance_history.clear()
            return True

        return False
