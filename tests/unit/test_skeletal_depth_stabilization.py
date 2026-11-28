"""Applying depth targets must never reselect an anatomical IK branch."""

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from engine.ai_tracking.monocular_geometry import CAMERA_TO_STUDIO
from engine.data_format.motion_io import SkeletalMotionTrack
from engine.motion_cleanup.depth_stabilization import stabilize_skeletal_depth
from engine.skeleton.rig_definition import (
    ActorProfile, BONE_INDEX, DEFAULT_REST_OFFSETS_M, compute_forward_kinematics_sequence,
)


def bent_track(angles, straight=False):
    actor = ActorProfile("depth", "Depth test", rest_offsets_m=DEFAULT_REST_OFFSETS_M.copy())
    count = len(angles)
    q = np.tile([0., 0., 0., 1.], (count, 25, 1)).astype(np.float32)
    q[:, BONE_INDEX["left_upper_arm"]] = Rotation.from_euler("z", angles, degrees=True).as_quat()
    if not straight:
        q[:, BONE_INDEX["left_forearm"]] = Rotation.from_euler("z", -70, degrees=True).as_quat()
        q[:, BONE_INDEX["right_forearm"]] = Rotation.from_euler("z", 70, degrees=True).as_quat()
    root = np.tile([0., 0., .96], (count, 1)).astype(np.float32)
    positions, matrices = compute_forward_kinematics_sequence(root, q, actor.rest_offsets_m)
    track = SkeletalMotionTrack(root, q[:, 0], q, matrices, positions,
        np.full((count, 25), .9, np.float32), foot_contacts=np.ones((count, 4), np.uint8))
    return track, actor, np.tile([0., 0., 4.], (count, 1))


def test_solved_depth_removes_known_wrist_noise_and_preserves_contacts_and_bone_lengths():
    count, fps = 180, 30
    time = np.arange(count)/fps
    track, actor, roots = bent_track(.6*np.sin(2*np.pi*6*time))
    truth, _, _ = bent_track(np.zeros(count))
    cleaned = stabilize_skeletal_depth(track, actor, fps, roots)
    wrist = BONE_INDEX["left_hand"]
    before = track.joint_positions[20:-20, wrist, 1]-truth.joint_positions[20:-20, wrist, 1]
    after = cleaned.joint_positions[20:-20, wrist, 1]-truth.joint_positions[20:-20, wrist, 1]
    assert np.sqrt(np.mean(after**2)) < .4*np.sqrt(np.mean(before**2))
    np.testing.assert_array_equal(cleaned.root_translation, track.root_translation)
    np.testing.assert_array_equal(cleaned.joint_positions[:, 14:22], track.joint_positions[:, 14:22])
    np.testing.assert_array_equal(cleaned.local_rotations_xyzw[:, 14:22], track.local_rotations_xyzw[:, 14:22])
    np.testing.assert_array_equal(cleaned.joint_confidence, track.joint_confidence)
    points, matrices = compute_forward_kinematics_sequence(
        cleaned.root_translation, cleaned.local_rotations_xyzw, actor.rest_offsets_m)
    np.testing.assert_allclose(points, cleaned.joint_positions, atol=2e-7)
    np.testing.assert_allclose(matrices, cleaned.global_matrices, atol=2e-7)
    # The wrist follows its original ray and retains its world orientation.
    old_camera = (track.joint_positions[:, wrist]-track.root_translation)@CAMERA_TO_STUDIO+roots
    new_camera = (cleaned.joint_positions[:, wrist]-cleaned.root_translation)@CAMERA_TO_STUDIO+roots
    np.testing.assert_allclose(new_camera[:, :2]/new_camera[:, 2:3],
        old_camera[:, :2]/old_camera[:, 2:3], atol=1e-7)
    np.testing.assert_allclose(cleaned.global_matrices[:, wrist, :3, :3],
        track.global_matrices[:, wrist, :3, :3], atol=2e-7)
    report = cleaned.cleanup_config["depth_stabilization"]
    assert report["applied"] and report["accepted_chain_frames"] > 50
    assert report["max_local_correction_deg"] <= 3
    assert report["max_joint_change_m"] <= .02
    change = np.degrees((Rotation.from_quat(track.local_rotations_xyzw.reshape(-1, 4)).inv()
        * Rotation.from_quat(cleaned.local_rotations_xyzw.reshape(-1, 4))).magnitude())
    assert change.max() <= 3.0001


def test_manual_chain_edit_and_straight_limb_cannot_select_new_pole():
    count = 120
    track, actor, roots = bent_track(.6*np.sin(np.arange(count)*1.2))
    pins = np.zeros((count, 26), bool)
    pins[35:45, 9] = True
    cleaned = stabilize_skeletal_depth(track, actor, 30, roots, pins)
    np.testing.assert_array_equal(cleaned.local_rotations_xyzw[35:45, 7:10],
        track.local_rotations_xyzw[35:45, 7:10])
    straight, actor, roots = bent_track(.6*np.sin(np.arange(count)*1.2), straight=True)
    unchanged = stabilize_skeletal_depth(straight, actor, 30, roots)
    np.testing.assert_array_equal(unchanged.local_rotations_xyzw, straight.local_rotations_xyzw)
    np.testing.assert_array_equal(unchanged.joint_positions, straight.joint_positions)


def test_swing_leg_keeps_foot_orientation_and_stance_transitions_are_protected():
    count = 150
    track, actor, roots = bent_track(np.zeros(count))
    q = track.local_rotations_xyzw.copy()
    q[:, BONE_INDEX["left_upper_leg"]] = Rotation.from_euler("x",
        -25+.6*np.sin(np.arange(count)*1.2), degrees=True).as_quat()
    q[:, BONE_INDEX["left_lower_leg"]] = Rotation.from_euler("x", 60, degrees=True).as_quat()
    positions, matrices = compute_forward_kinematics_sequence(track.root_translation, q, actor.rest_offsets_m)
    contacts = track.foot_contacts.copy()
    contacts[30:120, :2] = 0
    track = replace(track, local_rotations_xyzw=q, joint_positions=positions,
        global_matrices=matrices, foot_contacts=contacts)
    cleaned = stabilize_skeletal_depth(track, actor, 30, roots)
    protected = np.r_[np.arange(32), np.arange(118, 150)]
    np.testing.assert_array_equal(cleaned.joint_positions[protected, 14:18],
        track.joint_positions[protected, 14:18])
    assert np.max(abs(cleaned.joint_positions[40:110, 16]-track.joint_positions[40:110, 16])) > .0001
    np.testing.assert_allclose(cleaned.global_matrices[:, 16, :3, :3],
        track.global_matrices[:, 16, :3, :3], atol=2e-7)


def test_brief_real_gesture_keeps_peak_and_disabled_pass_is_exact():
    angles = np.zeros(120)
    angles[45:54] = [0, 5, 10, 20, 30, 20, 10, 5, 0]
    track, actor, roots = bent_track(angles)
    cleaned = stabilize_skeletal_depth(track, actor, 30, roots)
    np.testing.assert_allclose(cleaned.joint_positions[49], track.joint_positions[49], atol=1e-7)
    disabled = stabilize_skeletal_depth(track, actor, 30, roots, threshold_m=0)
    np.testing.assert_array_equal(disabled.joint_positions, track.joint_positions)
    np.testing.assert_array_equal(disabled.local_rotations_xyzw, track.local_rotations_xyzw)
