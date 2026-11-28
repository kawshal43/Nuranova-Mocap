"""A brief observed fist is motion, not an isolated tracking spike."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from engine.hands.hand_tracker import HandCaptureEngine


def finger_sequence(fps, spike=False):
    count = int(4*fps)
    time = np.arange(count)/fps
    # Close 100 degrees in 1/7.5 second, then open: 750 degrees/second.
    angles = -100*np.maximum(0., 1-abs(time-2.)/(1/7.5))
    if spike:
        angles[:] = 0
        angles[int(2*fps)] = -100
    q = np.tile([0., 0., 0., 1.], (count, 16, 1))
    q[:, 5] = Rotation.from_euler("x", angles, degrees=True).as_quat()
    return q, angles


@pytest.mark.parametrize("fps", [24., 30., 60.])
def test_observed_fast_fist_keeps_peak_and_timing(fps):
    q, angles = finger_sequence(fps)
    output = HandCaptureEngine._smooth_hand_quaternions(q, np.ones(len(q), bool), fps=fps)
    curl = -np.degrees(Rotation.from_quat(output[:, 5]).as_rotvec()[:, 0])
    assert curl.max() > 90., f"A known 100-degree fist was reduced to {curl.max():.1f} degrees"
    assert abs(int(np.argmax(curl))-int(np.argmax(-angles))) <= 1
    assert np.max(abs(output[:, 0]-[0, 0, 0, 1])) < 1e-7


def test_isolated_finger_spike_is_still_removed():
    q, _ = finger_sequence(30., spike=True)
    output = HandCaptureEngine._smooth_hand_quaternions(q, np.ones(len(q), bool), fps=30.)
    assert np.degrees(Rotation.from_quat(output[:, 5]).magnitude()).max() < 20


def build_sparse_fist(fps=30.):
    from engine.hands.hand_tracker import HandObservation
    q, angles = finger_sequence(fps)
    frames = [{"left":HandObservation("left", np.zeros((21,3)), .95, q[t],
        source="single_view" if t%2 == 0 else "interpolated")} for t in range(len(q))]
    engine = HandCaptureEngine.__new__(HandCaptureEngine)
    return engine.build_track(frames, fps=fps), angles


@pytest.mark.parametrize("fps", [24., 30., 60.])
def test_sparse_observations_keep_fist_without_fabricating_gap_confidence(fps):
    track, angles = build_sparse_fist(fps)
    curl = -np.degrees(Rotation.from_quat(track.left_local_rotations_xyzw[:,5]).as_rotvec()[:,0])
    assert curl.max() > 90
    assert abs(int(np.argmax(curl))-int(np.argmax(-angles))) <= 1
    np.testing.assert_array_equal(track.left_confidence[1::2], 0)


def test_final_cinema_filter_keeps_the_supported_fist():
    from tests.unit.test_head_stabilization import make_track
    from multi_video_studio.pipeline import CinemaPipelineConfig, MultiVideoCinemaPipeline
    hands, _ = build_sparse_fist()
    body, actor = make_track(np.zeros(hands.num_frames))
    _, filtered = MultiVideoCinemaPipeline(CinemaPipelineConfig(rotation_cutoff_hz=0))._stabilize_outputs(
        body, actor, hands, 30.)
    curl = -np.degrees(Rotation.from_quat(filtered.left_local_rotations_xyzw[:,5]).as_rotvec()[:,0])
    assert curl.max() > 90
    np.testing.assert_array_equal(filtered.left_confidence, hands.left_confidence)


def test_unreliable_fast_finger_signal_is_not_protected():
    q, _ = finger_sequence(30.)
    output = HandCaptureEngine._smooth_hand_quaternions(q, np.ones(len(q),bool),fps=30.,
        rotation_confidence=np.full((len(q),16),.2))
    assert np.degrees(Rotation.from_quat(output[:,5]).magnitude()).max() < 25


def test_late_single_detection_does_not_backfill_seconds_of_unknown_hand_pose():
    from engine.hands.hand_tracker import HandObservation
    q = np.tile([0.,0.,0.,1.], (16,1))
    q[5] = Rotation.from_euler("x",-80,degrees=True).as_quat()
    frames = [{} for _ in range(120)]
    frames[90] = {"left":HandObservation("left",np.zeros((21,3)),.95,q)}
    track = HandCaptureEngine.__new__(HandCaptureEngine).build_track(frames)
    assert np.degrees(Rotation.from_quat(track.left_local_rotations_xyzw[:45,5]).magnitude()).max() < 1
    np.testing.assert_array_equal(track.left_confidence[:90],0)


def test_long_gap_uses_last_observed_pose_not_untrusted_interpolated_samples():
    from engine.hands.hand_tracker import HandObservation
    q = np.tile([0.,0.,0.,1.], (16,1))
    guessed=q.copy()
    guessed[5]=Rotation.from_euler("x",-100,degrees=True).as_quat()
    frames=[{"left":HandObservation("left",np.zeros((21,3)),.95,
        q if t in (0,119) else guessed,source="single_view" if t in (0,119) else "interpolated")}
        for t in range(120)]
    track=HandCaptureEngine.__new__(HandCaptureEngine).build_track(frames)
    assert np.degrees(Rotation.from_quat(track.left_local_rotations_xyzw[:,5]).magnitude()).max() < 1
    np.testing.assert_array_equal(track.left_confidence[1:-1],0)


@pytest.mark.parametrize("count",[0,1,2,3])
def test_short_finger_tracks_do_not_apply_camera_palm_rotation_twice(count):
    from engine.hands.hand_tracker import HandObservation
    q=np.tile([0.,0.,0.,1.],(count,16,1))
    q[:,0]=Rotation.from_euler("z",120,degrees=True).as_quat()
    output=HandCaptureEngine._smooth_hand_quaternions(q,np.ones(count,bool))
    np.testing.assert_array_equal(output[:,0],np.tile([0,0,0,1],(count,1)))
    frames=[{"left":HandObservation("left",np.zeros((21,3)),.9,q[t])} for t in range(count)]
    track=HandCaptureEngine.__new__(HandCaptureEngine).build_track(frames)
    np.testing.assert_array_equal(track.left_local_rotations_xyzw[:,0],output[:,0])


def test_hinge_filter_cannot_overshoot_the_input_curl_envelope():
    q=np.tile([0.,0.,0.,1.],(150,16,1))
    angles=np.zeros(150)
    angles[45:100]=-105
    q[:,5]=Rotation.from_euler("x",angles,degrees=True).as_quat()
    out=HandCaptureEngine._smooth_hand_quaternions(q,np.ones(150,bool))
    curl=np.degrees(Rotation.from_quat(out[:,5]).magnitude())
    assert curl.max() <= 105.001


def test_final_filter_does_not_invent_an_axial_mcp_rotation():
    from engine.data_format.motion_io import HandMotionTrack
    from tests.unit.test_head_stabilization import make_track
    from multi_video_studio.pipeline import CinemaPipelineConfig,MultiVideoCinemaPipeline
    time=np.arange(120)/30
    q=np.tile([0.,0.,0.,1.],(120,16,1))
    q[:,4]=Rotation.from_euler("xz",np.c_[-45-35*np.sin(2*np.pi*2*time),
        20*np.cos(2*np.pi*3*time)],degrees=True).as_quat()
    hands=HandMotionTrack(left_local_rotations_xyzw=q,left_confidence=np.ones((120,21)))
    body,actor=make_track(np.zeros(120))
    _,out=MultiVideoCinemaPipeline(CinemaPipelineConfig(rotation_cutoff_hz=0))._stabilize_outputs(
        body,actor,hands,30.)
    angles=Rotation.from_quat(out.left_local_rotations_xyzw[:,4]).as_euler("xyz",degrees=True)
    assert np.max(abs(angles[:,1])) < .0001
