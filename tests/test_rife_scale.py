"""RIFE scale (worker#85). Run from the repo root: python -m pytest tests"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from runpod.serverless.utils.rp_validator import validate  # noqa: E402

from input_schema import INPUT_SCHEMA  # noqa: E402
from services.interpolator_service import InterpolatorService  # noqa: E402
from utils.rife_scale import (  # noqa: E402
    AUTO_SCALE_STEPS,
    auto_scale,
    measure_motion,
    pad_multiple,
)


def test_padding_grows_only_below_half_scale():
    assert [pad_multiple(s) for s in (2, 1, 0.5, 0.25)] == [64, 64, 64, 128]


def test_auto_picks_smaller_scales_for_bigger_moves():
    picks = [auto_scale(m) for m in (0, 5, 20, 40, 80, 160, 1000)]
    assert picks == sorted(picks, reverse=True)
    assert auto_scale(0) == AUTO_SCALE_STEPS[0][1]
    assert auto_scale(1e9) == AUTO_SCALE_STEPS[-1][1]


def test_motion_is_in_pixels_of_the_frame():
    rng = np.random.default_rng(0)
    texture = (rng.random((90, 160)) * 255).astype(np.uint8)
    texture = np.kron(texture, np.ones((8, 8), np.uint8))  # 720x1280, blobs that flow can follow
    frame = np.dstack([texture] * 3)
    moved = np.roll(frame, 24, axis=1)
    assert measure_motion(frame, frame) < 1
    assert measure_motion(frame, moved) == pytest.approx(24, rel=0.25)


def test_batches_never_mix_scales():
    items = [(i, i + 1, 0.5, i, s) for i, s in enumerate([1, 1, 1, 1, 0.5, 0.5, 1])]
    batches = list(InterpolatorService._batches(items, 3))
    assert [[item[4] for item in b] for b in batches] == [[1, 1, 1], [1], [0.5, 0.5], [1]]
    assert [item for b in batches for item in b] == items


@pytest.mark.parametrize('value, expected', [(None, 0.0), (0, 0.0), (0.5, 0.5), (2, 2.0)])
def test_schema_takes_a_scale_or_auto(value, expected):
    job = {'video_uuid': 'x'} if value is None else {'video_uuid': 'x', 'rife_scale': value}
    result = validate(job, INPUT_SCHEMA)
    assert 'errors' not in result
    assert result['validated_input']['rife_scale'] == expected


@pytest.mark.parametrize('value', [0.3, 4, 8, -1])
def test_schema_refuses_other_scales(value):
    assert 'errors' in validate({'video_uuid': 'x', 'rife_scale': value}, INPUT_SCHEMA)
