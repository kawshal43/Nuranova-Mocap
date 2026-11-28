"""Known depth trajectories, perspective rays and authoritative edit protection."""

import numpy as np
import pytest

from engine.motion_cleanup.depth_stabilization import stabilize_relative_depth
from multi_video_studio.pipeline import CinemaPipelineConfig


def inputs(times):
    count = len(times)
    relative = np.tile([.3, -.4, 0.], (count, 26, 1))
    roots = np.c_[.1 * np.sin(times), np.zeros(count), 4 + .05 * np.cos(times)]
    confidence = np.full((count, 26), .9)
    return relative, roots, confidence


@pytest.mark.parametrize("fps", [24., 30., 60.])
def test_known_depth_noise_reduced_without_moving_off_perspective_rays(fps):
    times = np.arange(int(fps * 6)) / fps
    relative, roots, confidence = inputs(times)
    truth = .2 * np.sin(2 * np.pi * .2 * times)
    relative[:, 9, 2] = truth + .006 * np.sin(2 * np.pi * 6 * times)
    original = relative.copy()
    out, report = stabilize_relative_depth(relative, roots, times, confidence)
    interior = slice(int(fps), -int(fps))
    before = np.sqrt(np.mean((relative[interior, 9, 2] - truth[interior])**2))
    after = np.sqrt(np.mean((out[interior, 9, 2] - truth[interior])**2))
    assert after < before * .65
    first, final = relative + roots[:, None], out + roots[:, None]
    np.testing.assert_allclose(first[..., :2] / first[..., 2:3],
                               final[..., :2] / final[..., 2:3], atol=1e-12)
    np.testing.assert_array_equal(original, relative)
    np.testing.assert_array_equal(out[:, [0, 5, 6, 11, 12, 17, 18, 19]],
                                  relative[:, [0, 5, 6, 11, 12, 17, 18, 19]])
    assert 0 < report["max_depth_correction_m"] <= .02


def test_brief_reach_keeps_its_peak_frame_and_depth():
    times = np.arange(120) / 30
    relative, roots, confidence = inputs(times)
    relative[45:54, 9, 2] = [0, .05, .1, .2, .3, .2, .1, .05, 0]
    out, _ = stabilize_relative_depth(relative, roots, times, confidence)
    assert out[:, 9, 2].max() == pytest.approx(.3, abs=1e-12)
    assert int(np.argmax(out[:, 9, 2])) == 49


def test_manual_edits_low_confidence_and_short_segments_are_exact():
    times = np.arange(120) / 30
    relative, roots, confidence = inputs(times)
    relative[:, 9, 2] = .006 * np.sin(2 * np.pi * 6 * times)
    pins = np.zeros((len(times), 26), bool)
    pins[45:55, 9] = True
    confidence[70:90, 9] = .1
    pins[3:10, 10] = True
    relative[:3, 10, 2] = [0, .006, 0]
    out, _ = stabilize_relative_depth(relative, roots, times, confidence, protected=pins)
    np.testing.assert_array_equal(out[pins], relative[pins])
    np.testing.assert_array_equal(out[70:90, 9], relative[70:90, 9])
    np.testing.assert_array_equal(out[:3, 10], relative[:3, 10])


def test_missing_values_remain_missing_and_timestamp_gap_is_not_filled():
    times = np.arange(60) / 30
    times[30:] += 10
    relative, roots, confidence = inputs(times)
    relative[:, 9, 2] = .006 * np.sin(np.arange(60) * 1.2)
    relative[15:20, 9] = np.nan
    out, _ = stabilize_relative_depth(relative, roots, times, confidence)
    assert np.isnan(out[15:20, 9]).all()
    np.testing.assert_array_equal(out[30, 9], relative[30, 9])


def test_variable_frame_times_preserve_the_same_depth_motion():
    times = np.arange(150) / 30
    times += .003 * np.sin(np.arange(150) * 1.4)
    relative, roots, confidence = inputs(times)
    relative[:, 9, 2] = .006 * np.sin(2 * np.pi * 6 * times)
    out, _ = stabilize_relative_depth(relative, roots, times, confidence)
    assert np.sqrt(np.mean(out[20:-20, 9, 2]**2)) < .001


@pytest.mark.parametrize("count", [0, 1, 2, 3, 4])
def test_short_and_disabled_sequences_are_exact(count):
    times = np.arange(count) / 30
    relative, roots, confidence = inputs(times)
    out, report = stabilize_relative_depth(relative, roots, times, confidence)
    np.testing.assert_array_equal(out, relative)
    assert not report["applied"]
    out, _ = stabilize_relative_depth(relative, roots, times, confidence, threshold_m=0)
    np.testing.assert_array_equal(out, relative)


@pytest.mark.parametrize("invalid", [-.001, .051, np.nan, np.inf])
def test_invalid_thresholds_rejected(invalid):
    times = np.arange(30) / 30
    relative, roots, confidence = inputs(times)
    with pytest.raises(ValueError, match="threshold"):
        stabilize_relative_depth(relative, roots, times, confidence, threshold_m=invalid)
    with pytest.raises(ValueError, match="threshold"):
        CinemaPipelineConfig(single_depth_noise_m=invalid)


def test_unordered_timestamps_are_rejected():
    times = np.arange(30) / 30
    times[10] = times[9]
    relative, roots, confidence = inputs(times)
    with pytest.raises(ValueError, match="ordered"):
        stabilize_relative_depth(relative, roots, times, confidence)
