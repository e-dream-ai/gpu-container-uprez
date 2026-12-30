"""RIFE scale (worker#85). Run from the repo root: python -m pytest tests"""

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from runpod.serverless.utils.rp_validator import validate  # noqa: E402

from input_schema import INPUT_SCHEMA  # noqa: E402
from services.frame_manager import FrameManager  # noqa: E402
from services.video_processor import ProcessingOptions, VideoProcessorService  # noqa: E402
from utils.rife_scale import (  # noqa: E402
    SCALE_2_MAX_PIXELS,
    dream_motion,
    measure_motion,
    pad_multiple,
    pick_scale,
)


def test_padding_grows_only_below_half_scale():
    assert [pad_multiple(s) for s in (2, 1, 0.5, 0.25)] == [64, 64, 64, 128]


@pytest.mark.parametrize('motion, scale', [(0, 2), (4, 2), (30, 1), (74, 0.5), (200, 0.25), (1e9, 0.25)])
def test_auto_picks_smaller_scales_for_bigger_moves(motion, scale):
    assert pick_scale(motion, 1280 * 720) == scale


def test_auto_leaves_scale_2_out_for_huge_frames():
    assert pick_scale(4, SCALE_2_MAX_PIXELS) == 2
    assert pick_scale(4, SCALE_2_MAX_PIXELS + 1) == 1


def test_motion_is_in_pixels_of_the_frame():
    rng = np.random.default_rng(0)
    texture = (rng.random((90, 160)) * 255).astype(np.uint8)
    texture = np.kron(texture, np.ones((8, 8), np.uint8))  # 720x1280, blobs that flow can follow
    frame = np.dstack([texture] * 3)
    moved = np.roll(frame, 24, axis=1)
    assert measure_motion(frame, frame) < 1
    assert measure_motion(frame, moved) == pytest.approx(24, rel=0.25)


def zoom(count, step, repeat=1):
    """PNG frames of a zoom, each shown `repeat` times."""
    rng = np.random.default_rng(1)
    still = cv2.resize((rng.random((45, 80, 3)) * 255).astype(np.uint8), (640, 360), interpolation=cv2.INTER_CUBIC)
    for i in range(count):
        grow = 1.02 * step ** i
        matrix = np.float32([[grow, 0, (1 - grow) * 320], [0, grow, (1 - grow) * 180]])
        png = cv2.imencode('.png', cv2.warpAffine(still, matrix, (640, 360)))[1].tobytes()
        yield from [png] * repeat


def test_dream_motion_scales_to_the_full_width():
    motion, pairs = dream_motion(zoom(6, 1.05), 640)
    assert pairs == 5 and motion > 3
    assert dream_motion(zoom(6, 1.05), 2560)[0] == pytest.approx(4 * motion)


def test_repeated_frames_do_not_hide_the_motion():
    motion = dream_motion(zoom(6, 1.05), 640)[0]
    assert dream_motion(zoom(6, 1.05, repeat=3), 640) == (pytest.approx(motion), 17)


@pytest.mark.parametrize('frames, pairs', [([], 0), (list(zoom(1, 1)), 0), (list(zoom(1, 1, repeat=4)), 3)])
def test_a_video_that_never_moves(frames, pairs):
    assert dream_motion(frames, 640) == (0.0, pairs)


@pytest.fixture
def processor(tmp_path):
    service = VideoProcessorService.__new__(VideoProcessorService)
    service.frame_manager = FrameManager(tmp_path, None)
    return service


def options(**changes):
    values = dict(upscale_factor=1, interpolation_factor=2, fps=24, output_format='mp4',
                  tile_size=1024, tile_padding=10, quality='high', rife_scale=0.0)
    return ProcessingOptions(**{**values, **changes})


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='needs ffmpeg')
def test_first_pass_picks_one_scale_from_the_file(processor, tmp_path):
    frames = [cv2.imdecode(np.frombuffer(f, np.uint8), cv2.IMREAD_COLOR) for f in zoom(8, 1.05)]
    path = tmp_path / 'zoom.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 12, (640, 360))
    for frame in frames:
        writer.write(frame)
    writer.release()
    # About 8 px per frame, and 4 times that after a 4x upscale.
    assert processor._resolve_rife_scale(path, 640, 360, options()) == 2
    assert processor._resolve_rife_scale(path, 640, 360, options(upscale_factor=4)) == 1


@pytest.mark.parametrize('changes', [{'rife_scale': 0.5}, {'interpolation_factor': 1}])
def test_no_first_pass_when_the_scale_is_set_or_unused(processor, changes):
    chosen = options(**changes)
    assert processor._resolve_rife_scale(Path('missing.mp4'), 640, 360, chosen) == chosen.rife_scale


@pytest.mark.parametrize('value, expected', [(None, 0.0), (0, 0.0), (0.5, 0.5), (2, 2.0)])
def test_schema_takes_a_scale_or_auto(value, expected):
    job = {'video_uuid': 'x'} if value is None else {'video_uuid': 'x', 'rife_scale': value}
    result = validate(job, INPUT_SCHEMA)
    assert 'errors' not in result
    assert result['validated_input']['rife_scale'] == expected


@pytest.mark.parametrize('value', [0.3, 4, 8, -1])
def test_schema_refuses_other_scales(value):
    assert 'errors' in validate({'video_uuid': 'x', 'rife_scale': value}, INPUT_SCHEMA)
