"""Protect brief, supported finger gestures without treating gaps as detections."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from engine.math_core.transforms import enforce_quaternion_continuity
from engine.motion_cleanup.rotation_filter import observed_fast_motion


def finger_rotation_confidence(point_confidence, frames):
    """Require the palm basis and the landmarks that determine each phalanx."""
    if point_confidence is None:
        return np.ones((frames, 16))
    confidence = np.asarray(point_confidence, float)
    if confidence.shape != (frames, 21):
        raise ValueError("Finger confidence must contain 21 landmarks per frame.")
    confidence = np.clip(np.nan_to_num(confidence, nan=0., posinf=0., neginf=0.), 0, 1)
    palm = np.min(confidence[:, [0, 5, 9, 17]], axis=1)
    result = np.tile(palm[:, None], (1, 16))
    for finger in range(5):
        start = 1+4*finger
        for segment in range(3):
            ids = [0, start, start+1] if segment == 0 else list(range(start+segment-1, start+segment+2))
            result[:, 1+3*finger+segment] = np.minimum(palm, confidence[:, ids].min(axis=1))
    return result


def finger_motion_support(rotations, confidence, observed, fps):
    """Return per-step limits and gesture weights, keeping reported confidence separate.

    Short SLERP gaps bracketed by reliable observations can support a gesture;
    this internal support never increases the stored detection confidence.
    """
    q = np.asarray(rotations)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Finger motion needs a positive finite frame rate.")
    if q.ndim != 3 or q.shape[1:] != (16, 4):
        raise ValueError("Finger rotations must have shape (frames, 16, 4).")
    count = len(q)
    conf = np.asarray(confidence, float).copy()
    detected = np.asarray(observed, bool)
    if conf.shape != (count, 16) or detected.shape != (count,):
        raise ValueError("Finger motion support must match the frame count.")
    base = 360./fps
    limits = np.full((max(0, count-1), 16), base)
    weights = np.zeros((count, 16))
    if count < 4:
        return limits, weights
    max_bridge = max(2, round(.15*fps))
    for bone in range(1, 16):
        supported = detected & (conf[:, bone] >= .6)
        reliable = np.flatnonzero(supported)
        for a, b in zip(reliable[:-1], reliable[1:]):
            if 1 < b-a <= max_bridge:
                supported[a+1:b] = True
                conf[a+1:b, bone] = min(conf[a, bone], conf[b, bone])
        extra, weights[:, bone] = observed_fast_motion(q[:, bone], conf[:, bone],
            supported, fps, base)
        limits[:, bone] = np.maximum(base, extra)
    return limits, weights


def retain_supported_finger_motion(filtered, reference, confidence, observed, fps, weights=None):
    """Blend back supported short gestures after a smoothing stage."""
    if weights is None:
        _, weights = finger_motion_support(reference, confidence, observed, fps)
    original = np.asarray(reference, float)
    smooth = np.asarray(filtered, float)
    original = original*np.where(np.sum(original*smooth, axis=-1, keepdims=True) < 0, -1, 1)
    mixed = (1-weights[..., None])*smooth + weights[..., None]*original
    mixed /= np.maximum(np.linalg.norm(mixed, axis=-1, keepdims=True), 1e-12)
    return enforce_quaternion_continuity(mixed).astype(np.float32)


def project_finger_dofs(rotations, reference):
    """Keep the canonical hinges and curl/splay joints after temporal filtering.

    Rotation averaging can add an unmodeled axial degree of freedom, while
    Butterworth filtering can overshoot the observed curl/splay envelope.
    Project back to the existing joint model without tightening its input range.
    """
    q = np.asarray(rotations, float)
    ref = np.asarray(reference, float)
    if q.shape != ref.shape or q.ndim != 3 or q.shape[1:] != (16,4):
        raise ValueError("Finger projection needs matching (frames,16,4) rotations.")
    if not len(q):
        return q.astype(np.float32)
    matrix = Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(-1,16,3,3)
    original = Rotation.from_quat(ref.reshape(-1,4)).as_matrix().reshape(-1,16,3,3)
    roll = np.arctan2(matrix[...,2,1],matrix[...,2,2])
    splay = np.arctan2(matrix[...,1,0],matrix[...,0,0])
    ref_roll = np.arctan2(original[...,2,1],original[...,2,2])
    ref_splay = np.arctan2(original[...,1,0],original[...,0,0])
    roll = np.clip(roll,ref_roll.min(axis=0),ref_roll.max(axis=0))
    splay = np.clip(splay,ref_splay.min(axis=0),ref_splay.max(axis=0))
    hinges = (5,6,8,9,11,12,14,15)
    roll[:,hinges] = np.minimum(roll[:,hinges],0.)
    splay[:,hinges] = 0
    half_roll,half_splay = roll/2,splay/2
    result = np.stack([np.sin(half_roll)*np.cos(half_splay),
        np.sin(half_roll)*np.sin(half_splay),np.cos(half_roll)*np.sin(half_splay),
        np.cos(half_roll)*np.cos(half_splay)],axis=-1)
    result[:,0] = [0,0,0,1]
    return enforce_quaternion_continuity(result).astype(np.float32)
