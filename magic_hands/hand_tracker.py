import mediapipe as mp
from utils import smooth_point, smooth_value, dist

# Landmark indices
TIP_IDS = [4, 8, 12, 16, 20]
BASE_IDS = [2, 5, 9, 13, 17]
WRIST_ID = 0
MIDDLE_TIP_ID = 12


class HandTracker:
    def __init__(self, max_hands=2, detection_confidence=0.7, tracking_confidence=0.6, smooth_factor=0.5):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self.smooth_factor = smooth_factor
        # Smoothed data per hand (indexed by hand index)
        self._prev = [{}, {}]

    def _smooth_landmarks(self, hand_idx, key, points):
        """Smooth a list of points for a given hand."""
        prev = self._prev[hand_idx].get(key)
        if prev is None or len(prev) != len(points):
            self._prev[hand_idx][key] = list(points)
            return list(points)
        smoothed = []
        for p, pr in zip(points, prev):
            s = smooth_point(pr, p, self.smooth_factor)
            smoothed.append(s)
        self._prev[hand_idx][key] = smoothed
        return smoothed

    def _smooth_scalar(self, hand_idx, key, value):
        prev = self._prev[hand_idx].get(key)
        s = smooth_value(prev, value, self.smooth_factor)
        self._prev[hand_idx][key] = s
        return s

    def process(self, frame_rgb, w, h):
        """
        Process an RGB frame. Returns list of hand dicts (0-2 hands).
        """
        results = self.hands.process(frame_rgb)
        hands_data = []

        if not results.multi_hand_landmarks:
            # Reset smoothing if no hands
            self._prev = [{}, {}]
            return hands_data

        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            if idx >= 2:
                break

            lms = hand_landmarks.landmark

            # All landmarks in pixel coords
            all_landmarks = [(lm.x * w, lm.y * h) for lm in lms]

            # Tips and bases
            tips = [all_landmarks[i] for i in TIP_IDS]
            bases = [all_landmarks[i] for i in BASE_IDS]
            wrist = all_landmarks[WRIST_ID]

            # Center = average of wrist + base points
            center_pts = [wrist] + bases
            cx = sum(p[0] for p in center_pts) / len(center_pts)
            cy = sum(p[1] for p in center_pts) / len(center_pts)
            center = (cx, cy)

            # Palm size = distance wrist to middle finger tip
            palm_size = dist(wrist, all_landmarks[MIDDLE_TIP_ID])

            # Smooth everything
            tips = self._smooth_landmarks(idx, 'tips', tips)
            bases = self._smooth_landmarks(idx, 'bases', bases)
            all_landmarks = self._smooth_landmarks(idx, 'all', all_landmarks)
            center = self._smooth_landmarks(idx, 'center', [center])[0]
            wrist = self._smooth_landmarks(idx, 'wrist', [wrist])[0]
            palm_size = self._smooth_scalar(idx, 'palm_size', palm_size)

            hands_data.append({
                'tips': tips,
                'bases': bases,
                'center': center,
                'palm_size': palm_size,
                'all_landmarks': all_landmarks,
                'wrist': wrist,
            })

        return hands_data

    def release(self):
        self.hands.close()
