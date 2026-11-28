"""Bound small head orientation noise after the rest of the skeleton is solved.

Local head smoothing cannot remove errors inherited from the spine. Work in
world space, then counter-rotate the head relative to its final parent. This
uses a rotation magnitude gate rather than assumptions about head Euler axes.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from engine.math_core.transforms import enforce_quaternion_continuity
from engine.skeleton.rig_definition import BONE_INDEX, PARENT_INDICES


def stabilize_head_world(track, actor, fps, threshold_deg=1.0):
    """Suppress small world rotation residuals; preserve large, short gestures.

    ``threshold_deg=0`` disables the pass. Corrections are bounded by twice
    this threshold. A zero-phase baseline avoids a time delay, and widening
    the motion gate preserves short peaks. Tiny intentional head movements
    can resemble noise; the user can reduce or disable the threshold.

    Run after stages that rotate the root, spine or neck. All channels except
    the head local rotation and its descendants' FK transforms stay exact.
    Raw observations, confidence, root motion and foot contacts are untouched.
    """
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Head stabilization needs a positive finite frame rate.")
    if not np.isfinite(threshold_deg) or not 0 <= threshold_deg <= 3:
        raise ValueError("Head jitter threshold must be between 0 and 3 degrees.")
    if threshold_deg == 0:
        return track

    # Explicit padding also makes the short-clip rule independent of SciPy's
    # default padding calculation. In particular, 13-15 frames must not fail.
    padding = 15
    if track.num_frames <= padding:
        return replace(track, cleanup_config={**track.cleanup_config,
            "head_world_stabilization": {"applied": False, "reason": "short_clip",
                "threshold_deg": float(threshold_deg)}})

    head = BONE_INDEX["head"]
    parent = PARENT_INDICES[head]
    world = np.asarray(track.global_matrices[:, head, :3, :3], dtype=np.float64)
    if not np.all(np.isfinite(world)):
        raise ValueError("Head world rotations must be finite.")
    source = Rotation.from_matrix(world)
    quaternions = enforce_quaternion_continuity(source.as_quat())
    cutoff = min(1.5, .45 * fps)
    sections = butter(4, cutoff, fs=fps, output="sos")
    baseline_q = sosfiltfilt(sections, quaternions, axis=0, padlen=padding)
    norm = np.linalg.norm(baseline_q, axis=1, keepdims=True)
    # An extreme turn can make a chordal baseline poorly conditioned. Such
    # samples should pass through, rather than inventing a new orientation.
    valid = np.isfinite(norm[:, 0]) & (norm[:, 0] > .5)
    baseline_q = np.where(valid[:, None], baseline_q / np.maximum(norm, 1e-12), quaternions)
    baseline = Rotation.from_quat(baseline_q)
    residual = (baseline.inv() * source).as_rotvec()
    magnitude = np.linalg.norm(residual, axis=1)
    threshold = np.radians(threshold_deg)
    transition = np.clip(magnitude / threshold - 1, 0, 1)
    keep = transition**2 * (3 - 2 * transition)
    # Broadening (rather than averaging away) a brief pass-through peak keeps
    # real nods and turns at their original amplitude and frame.
    keep = np.maximum(keep, gaussian_filter1d(keep, max(.5, .06 * fps)))
    correction = residual * (1 - keep[:, None])
    correction *= np.minimum(1., 2 * threshold /
        np.maximum(np.linalg.norm(correction, axis=1, keepdims=True), 1e-12))
    stabilized = baseline * Rotation.from_rotvec(residual - correction)

    actual_correction = np.degrees((source.inv() * stabilized).magnitude())
    remaining = np.linalg.norm(residual - correction, axis=1)
    report = {"applied": True, "method": "bounded_world_so3_v1",
        "threshold_deg": float(threshold_deg), "baseline_cutoff_hz": float(cutoff),
        "corrected_frames": int(np.count_nonzero(actual_correction > 1e-4)),
        "max_correction_deg": float(np.max(actual_correction)),
        "residual_rms_before_deg": float(np.degrees(np.sqrt(np.mean(magnitude**2)))),
        "residual_rms_after_deg": float(np.degrees(np.sqrt(np.mean(remaining**2))))}
    cleanup = {**track.cleanup_config, "head_world_stabilization": report}
    if actual_correction.max() < 1e-8:
        return replace(track, cleanup_config=cleanup)

    local = (Rotation.from_matrix(track.global_matrices[:, parent, :3, :3]).inv()
             * stabilized).as_quat()
    local = enforce_quaternion_continuity(local).astype(track.local_rotations_xyzw.dtype)
    # Align the first sample too, so external partial-range users can retain
    # the original channel hemisphere at the boundary.
    if np.dot(local[0], track.local_rotations_xyzw[0, head]) < 0:
        local *= -1
    rotations = track.local_rotations_xyzw.copy()
    rotations[:, head] = local
    positions = track.joint_positions.copy()
    matrices = track.global_matrices.copy()
    matrices[:, head, :3, :3] = stabilized.as_matrix()
    descendants = {head}
    for bone, ancestor in enumerate(PARENT_INDICES):
        if ancestor not in descendants:
            continue
        descendants.add(bone)
        positions[:, bone] = positions[:, ancestor] + np.einsum(
            "tij,j->ti", matrices[:, ancestor, :3, :3], actor.rest_offsets_m[bone])
        matrices[:, bone, :3, 3] = positions[:, bone]
        matrices[:, bone, :3, :3] = (matrices[:, ancestor, :3, :3]
            @ Rotation.from_quat(rotations[:, bone]).as_matrix())

    return replace(track, local_rotations_xyzw=rotations, joint_positions=positions,
        global_matrices=matrices, cleanup_config=cleanup)
