import math
import cv2
import numpy as np
from utils import dist, midpoint, clamp


class BendyFabric:
    name = "Bendy Fabric"

    def __init__(self):
        pass

    def draw(self, frame, overlay, hands, particles, t, clapped):
        if len(hands) < 2:
            return frame

        h, w = frame.shape[:2]
        h0, h1 = hands[0], hands[1]
        c0 = h0['center']
        c1 = h1['center']

        d = dist(c0, c1)
        if d < 30:
            return frame

        # Axis direction (normalized)
        ax = (c1[0] - c0[0]) / d
        ay = (c1[1] - c0[1]) / d
        # Normal direction
        nx = -ay
        ny = ax

        # Bounding box from all fingertips + margin
        all_tips = h0['tips'] + h1['tips']
        xs = [p[0] for p in all_tips]
        ys = [p[1] for p in all_tips]
        margin = 60
        x_min = int(clamp(min(xs) - margin, 0, w - 1))
        x_max = int(clamp(max(xs) + margin, 0, w - 1))
        y_min = int(clamp(min(ys) - margin, 0, h - 1))
        y_max = int(clamp(max(ys) + margin, 0, h - 1))

        roi_w = x_max - x_min
        roi_h = y_max - y_min
        if roi_w < 10 or roi_h < 10:
            return frame

        # Strength increases with distance
        strength = clamp(d / 400.0, 0.0, 1.0) * 40.0

        # Build remap for ROI
        mid = midpoint(c0, c1)

        # Create coordinate grids for ROI
        yy, xx = np.mgrid[y_min:y_max, x_min:x_max].astype(np.float32)

        # Vector from midpoint to each pixel
        dx = xx - mid[0]
        dy = yy - mid[1]

        # Project onto axis and normal
        proj_axis = dx * ax + dy * ay
        proj_norm = dx * nx + dy * ny

        # Envelope: sinusoidal falloff based on distance along axis and normal
        half_d = d / 2.0
        norm_range = d * 0.4

        axis_env = np.clip(1.0 - np.abs(proj_axis) / half_d, 0, 1)
        norm_env = np.clip(1.0 - np.abs(proj_norm) / norm_range, 0, 1)
        envelope = axis_env * norm_env

        # Smooth envelope
        envelope = (np.sin(envelope * math.pi - math.pi / 2) + 1) / 2

        # Wave animation
        wave = np.sin(proj_axis * 0.03 + t * 2) * 3.0

        # Displacement: pull pixels toward the axis (reduce normal component)
        disp = (strength * envelope + wave * envelope)
        # Displace perpendicular to axis (toward axis)
        sign = np.sign(proj_norm)
        map_x = xx - nx * disp * sign
        map_y = yy - ny * disp * sign

        # Remap ROI
        roi = frame[y_min:y_max, x_min:x_max]
        map_x_local = map_x - x_min
        map_y_local = map_y - y_min

        # Clamp maps
        map_x_local = np.clip(map_x_local, 0, roi_w - 1).astype(np.float32)
        map_y_local = np.clip(map_y_local, 0, roi_h - 1).astype(np.float32)

        warped = cv2.remap(roi, map_x_local, map_y_local, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT_101)

        # Blend mask for smooth transition
        mask = envelope.astype(np.float32)
        mask_3 = mask[:, :, np.newaxis]

        blended = (warped.astype(np.float32) * mask_3 +
                   roi.astype(np.float32) * (1 - mask_3))
        frame[y_min:y_max, x_min:x_max] = blended.astype(np.uint8)

        # Chromatic aberration at edges
        ca_strength = 3
        edge_mask = (envelope > 0.05) & (envelope < 0.6)
        if np.any(edge_mask):
            ca_region = frame[y_min:y_max, x_min:x_max].copy()
            # Shift R and B channels along axis
            shift_x = int(ax * ca_strength)
            shift_y = int(ay * ca_strength)

            M_pos = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            M_neg = np.float32([[1, 0, -shift_x], [0, 1, -shift_y]])

            shifted_r = cv2.warpAffine(ca_region[:, :, 2], M_pos, (roi_w, roi_h))
            shifted_b = cv2.warpAffine(ca_region[:, :, 0], M_neg, (roi_w, roi_h))

            edge_f = edge_mask.astype(np.float32) * 0.7
            ca_region[:, :, 2] = (shifted_r * edge_f + ca_region[:, :, 2] * (1 - edge_f)).astype(np.uint8)
            ca_region[:, :, 0] = (shifted_b * edge_f + ca_region[:, :, 0] * (1 - edge_f)).astype(np.uint8)
            frame[y_min:y_max, x_min:x_max] = ca_region

        # Clap burst
        if clapped:
            particles.emit_burst(mid[0], mid[1], 40,
                                 speed_range=(2.0, 6.0),
                                 life=1.0, size=2,
                                 color=(200, 200, 255))

        return frame
