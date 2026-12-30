"""RIFE's working scale.

RIFE estimates motion on an image pyramid, and `scale` shrinks the frames it
estimates on. Below 1 it can follow bigger moves, such as a fast zoom; above 1
it looks at finer detail. `AUTO_RIFE_SCALE` picks one scale for the whole
video from how far the picture typically moves between frames: changing scale
partway through shows as a flash (#8).
"""

from collections.abc import Iterable
from statistics import median
from typing import Tuple

import cv2
import numpy as np

AUTO_RIFE_SCALE = 0.0

DEFAULT_RIFE_SCALE = AUTO_RIFE_SCALE

SUPPORTED_RIFE_SCALES: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)

# Median motion between two frames, in pixels of the frames RIFE sees, and the
# scale to use up to that much motion. Measured on two dreams, by dropping
# frames and comparing what RIFE fills in with the real ones, and on slow zooms
# made from their stills (#8): 2 gains 1-3 dB below 5 px and ties with 1 from
# there to about 23 px; 0.5 overtakes 1 between 45 and 75 px, and 0.25
# overtakes 0.5 around 130 px.
AUTO_SCALE_STEPS: Tuple[Tuple[float, float], ...] = (
    (16.0, 2.0),
    (60.0, 1.0),
    (130.0, 0.5),
    (float('inf'), 0.25),
)

# Scale 2 works on frames twice the size, so auto leaves it out above this.
SCALE_2_MAX_PIXELS = 3840 * 2160

# Motion is measured on a copy this wide: DIS follows moves up to about half
# the width there, in a few milliseconds.
MOTION_WIDTH = 320

# Less motion than this, in pixels of that copy, is a repeated frame.
STILL_MOTION = 0.1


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


def dream_motion(frames: Iterable[bytes], full_width: int) -> Tuple[float, int]:
    """Median motion between neighbouring frames, in pixels at full_width, and the number of pairs.

    The frames are encoded images of the whole video, and may be shrunk. Pairs
    that don't move are left out: a video saved at a higher frame rate than it
    was made at repeats frames, and they would hide how far the others move.
    """
    motions = []
    previous = None
    for data in frames:
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError('Could not decode a frame to measure motion')
        if previous is not None:
            motions.append(measure_motion(previous, frame) / frame.shape[1])
        previous = frame
    moving = [motion for motion in motions if motion * MOTION_WIDTH > STILL_MOTION]
    return (median(moving) * full_width if moving else 0.0), len(motions)


def pick_scale(motion: float, frame_pixels: int) -> float:
    """The scale for a video with this median motion and frame size, both as RIFE sees them."""
    scale = next(scale for limit, scale in AUTO_SCALE_STEPS if motion <= limit)
    return 1.0 if scale > 1 and frame_pixels > SCALE_2_MAX_PIXELS else scale
