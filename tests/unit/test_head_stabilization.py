"""Known motions distinguish jitter removal from merely reducing all movement."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from engine.data_format.motion_io import SkeletalMotionTrack
from engine.motion_cleanup.head_stabilization import stabilize_head_world
from engine.skeleton.rig_definition import (
    ActorProfile, BONE_INDEX, BONE_NAMES, DEFAULT_REST_OFFSETS_M,
    compute_forward_kinematics_sequence,
)
from multi_video_studio.pipeline import CinemaPipelineConfig, MultiVideoCinemaPipeline


def make_track(head_degrees, parent_degrees=None, axis="z"):
    count = len(head_degrees)
    actor = ActorProfile("head", "Head test", rest_offsets_m=DEFAULT_REST_OFFSETS_M.copy())
    root = np.tile([.1, -.2, .96], (count, 1)).astype(np.float32)
    q = np.tile([0., 0., 0., 1.], (count, len(BONE_NAMES), 1)).astype(np.float32)
    if count:
        q[:, BONE_INDEX["head"]] = Rotation.from_euler(axis, head_degrees, degrees=True).as_quat()
        if parent_degrees is not None:
            q[:, BONE_INDEX["chest"]] = Rotation.from_euler(axis, parent_degrees, degrees=True).as_quat()
    points, matrices = compute_forward_kinematics_sequence(root, q, actor.rest_offsets_m)
    track = SkeletalMotionTrack(root, q[:, 0], q, matrices, points,
        np.full((count, len(BONE_NAMES)), .9, np.float32),
        rotation_observable=np.ones((count, len(BONE_NAMES)), bool),
        foot_contacts=np.ones((count, 4), np.uint8))
    return track, actor


def head_world(track):
    return Rotation.from_matrix(track.global_matrices[:, BONE_INDEX["head"], :3, :3])


@pytest.mark.parametrize("fps", [24., 30., 60.])
def test_head_cancels_inherited_wobble_and_keeps_known_slow_gesture(fps):
    time = np.arange(int(8 * fps)) / fps
    deliberate = 12 * np.sin(2 * np.pi * .45 * time)
    noise = .9 * np.sin(2 * np.pi * 3 * time)
    track, actor = make_track(deliberate, noise)
    original = track.local_rotations_xyzw.copy()
    result = stabilize_head_world(track, actor, fps)
    truth = Rotation.from_euler("z", deliberate, degrees=True)
    before = np.degrees((truth.inv() * head_world(track)).magnitude())
    after = np.degrees((truth.inv() * head_world(result)).magnitude())
    interior = slice(int(fps), -int(fps))
    assert np.sqrt(np.mean(after[interior]**2)) < .2 * np.sqrt(np.mean(before[interior]**2))
    assert np.max(after[interior]) < .2
    np.testing.assert_array_equal(track.local_rotations_xyzw, original)
    # The head counter-rotation must not move the torso, arms, planted feet,
    # head center, root or confidence. Only the head tip moves with the head.
    other = [i for i in range(len(BONE_NAMES)) if i != BONE_INDEX["head_end"]]
    np.testing.assert_array_equal(result.joint_positions[:, other], track.joint_positions[:, other])
    other_rotations = [i for i in range(len(BONE_NAMES)) if i != BONE_INDEX["head"]]
    np.testing.assert_array_equal(result.local_rotations_xyzw[:, other_rotations], original[:, other_rotations])
    np.testing.assert_array_equal(result.root_translation, track.root_translation)
    np.testing.assert_array_equal(result.joint_confidence, track.joint_confidence)
    np.testing.assert_array_equal(result.foot_contacts, track.foot_contacts)
    points, matrices = compute_forward_kinematics_sequence(
        result.root_translation, result.local_rotations_xyzw, actor.rest_offsets_m)
    np.testing.assert_allclose(points, result.joint_positions, atol=2e-7)
    np.testing.assert_allclose(matrices, result.global_matrices, atol=2e-7)


def test_brief_real_nod_keeps_peak_and_timing():
    angles = np.zeros(120)
    angles[45:54] = [0, 3, 7, 13, 18, 13, 7, 3, 0]
    track, actor = make_track(angles, axis="x")
    result = stabilize_head_world(track, actor, 30)
    measured = np.degrees(head_world(result).as_rotvec()[:, 0])
    assert abs(measured.max() - 18) < .01
    assert int(np.argmax(measured)) == 49
    error = np.degrees((head_world(track).inv() * head_world(result)).magnitude())
    assert error.max() < 2


def test_full_turn_and_input_quaternion_signs_remain_continuous():
    time = np.arange(300) / 30
    track, actor = make_track(time * 60, .7 * np.sin(2 * np.pi * 3 * time))
    signed = track.local_rotations_xyzw.copy()
    signed[::3, BONE_INDEX["head"]] *= -1
    result = stabilize_head_world(replace(track, local_rotations_xyzw=signed), actor, 30)
    q = result.local_rotations_xyzw[:, BONE_INDEX["head"]]
    assert np.min(np.sum(q[1:] * q[:-1], axis=1)) > .99
    expected = Rotation.from_euler("z", time * 60, degrees=True)
    error = np.degrees((expected.inv() * head_world(result)).magnitude())
    assert error[30:-30].max() < .15
    unsigned = stabilize_head_world(track, actor, 30)
    np.testing.assert_allclose(result.global_matrices, unsigned.global_matrices, atol=1e-7)


@pytest.mark.parametrize("count", [0, 1, 2, 12, 13, 14, 15, 16, 17])
def test_short_tracks_are_safe(count):
    track, actor = make_track(np.zeros(count))
    result = stabilize_head_world(track, actor, 30)
    assert np.all(np.isfinite(result.local_rotations_xyzw))
    np.testing.assert_array_equal(result.joint_positions, track.joint_positions)
    if count <= 15:
        assert not result.cleanup_config["head_world_stabilization"]["applied"]


def test_disabled_pass_preserves_tiny_intentional_motion_exactly():
    track, actor = make_track(.5 * np.sin(np.arange(90) * .5))
    assert stabilize_head_world(track, actor, 30, 0) is track
    config = CinemaPipelineConfig(rotation_cutoff_hz=0)
    result, _ = MultiVideoCinemaPipeline(config)._stabilize_outputs(track, actor, None, 30)
    assert result is track


@pytest.mark.parametrize("invalid", [-1, 3.1, np.nan, np.inf])
def test_invalid_thresholds_are_rejected(invalid):
    track, actor = make_track(np.zeros(20))
    with pytest.raises(ValueError, match="threshold"):
        stabilize_head_world(track, actor, 30, invalid)
    with pytest.raises(ValueError, match="threshold"):
        CinemaPipelineConfig(head_world_threshold_deg=invalid)


def test_pipeline_runs_head_cleanup_after_local_smoothing():
    time = np.arange(180) / 30
    track, actor = make_track(np.zeros(180), .8 * np.sin(2 * np.pi * 3 * time))
    result, _ = MultiVideoCinemaPipeline(CinemaPipelineConfig())._stabilize_outputs(track, actor, None, 30)
    report = result.cleanup_config["head_world_stabilization"]
    assert report["applied"] and report["corrected_frames"] > 100
    assert 0 < report["max_correction_deg"] < 2
    assert report["residual_rms_after_deg"] < report["residual_rms_before_deg"] * .1


def test_nonfinite_world_rotation_is_reported():
    track, actor = make_track(np.zeros(30))
    track.global_matrices[12, BONE_INDEX["head"], 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        stabilize_head_world(track, actor, 30)
