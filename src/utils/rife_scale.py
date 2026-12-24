"""RIFE's working scale.

RIFE estimates motion on an image pyramid, and `scale` shrinks the frames it
estimates on. Below 1 it can follow bigger moves, such as a fast zoom; above 1
it looks at finer detail. `AUTO_RIFE_SCALE` picks a scale for each pair of
frames from how far the picture moves between them.
"""

from typing import Tuple

import cv2
import numpy as np

AUTO_RIFE_SCALE = 0.0

DEFAULT_RIFE_SCALE = AUTO_RIFE_SCALE

SUPPORTED_RIFE_SCALES: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)

# Mean motion between two frames, in pixels of the frames RIFE sees, and the
# scale to use up to that much motion. Measured at 1344x768 on zooms and pans
# of real stills, filling 4x against the true in-between frames (worker#85):
# scale 1 is best up to about 50 px; 0.5 gains 1-2 dB on fast zooms; 0.25
# gains about 8 dB on a pan of a fifth of the width, and loses up to 10 dB on
# slow motion, so it is only for the fastest moves.
AUTO_SCALE_STEPS: Tuple[Tuple[float, float], ...] = (
    (60.0, 1.0),
    (180.0, 0.5),
    (float('inf'), 0.25),
)

# Motion is measured on a copy this wide: DIS follows moves up to about half
# the width there, in a few milliseconds.
MOTION_WIDTH = 320


def pad_multiple(scale: float) -> int:
    """Frame sizes RIFE accepts at this scale: a multiple of 64 down to 0.5, of 128 at 0.25."""
    return max(64, int(32 / scale))


def measure_motion(frame0: np.ndarray, frame1: np.ndarray) -> float:
    """Mean optical-flow length from frame0 to frame1, in pixels at the frames' own size."""
    h, w = frame0.shape[:2]
    small_w = min(w, MOTION_WIDTH)
    small = (small_w, max(1, round(h * small_w / w)))
    grey0 = cv2.cvtColor(cv2.resize(frame0, small, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    grey1 = cv2.cvtColor(cv2.resize(frame1, small, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(grey0, grey1, None)
    return float(np.linalg.norm(flow, axis=2).mean()) * w / small_w


def auto_scale(motion: float) -> float:
    for limit, scale in AUTO_SCALE_STEPS:
        if motion <= limit:
            return scale
    return AUTO_SCALE_STEPS[-1][1]
