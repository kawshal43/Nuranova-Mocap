"""Bound small single-view depth fluctuations without moving points off their rays."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


# Endpoints receive the user threshold; the elbow/knee poles get a gentler
# correction. Pelvis/shoulder anchors and the camera-derived root are excluded.
_BODY26_STRENGTH = {7: 1/3, 8: 1/3, 9: 1., 10: 1., 13: 1/3, 14: 1/3,
    15: 1., 16: 1., 20: 1., 21: 1., 22: 1., 23: 1., 24: 1., 25: 1.}


def _swing_matrix(before, after):
    """Shortest swing with no small-angle deadband (ray corrections can be tiny)."""
    a, b = before/np.linalg.norm(before), after/np.linalg.norm(after)
    dot = float(np.clip(np.dot(a, b), -1, 1))
    if dot < -.999999:
        from scipy.spatial.transform import Rotation
        from engine.math_core.transforms import quat_from_two_vectors
        return Rotation.from_quat(quat_from_two_vectors(a, b)).as_matrix()
    x, y, z = np.cross(a, b)
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + skew + skew@skew/(1+dot)


def stabilize_relative_depth(relative_camera, camera_roots, times, confidence,
                             threshold_m=.01, protected=None):
    """Filter small residuals on contiguous supported camera-depth segments.

    The metric input is root-relative, in camera axes. The root itself never
    changes. Adjust XY along the original perspective ray when changing Z.
    Callers must enforce bone lengths and protect foot contacts when applying
    these targets. Manual corrections, excluded points and gaps are never
    bridged or invented.

    This is a noise control, not extra depth evidence. Very small intentional
    depth motion can resemble noise, so zero disables it completely.
    """
    source = np.asarray(relative_camera, dtype=np.float64)
    roots = np.asarray(camera_roots, dtype=np.float64)
    stamps = np.asarray(times, dtype=np.float64)
    conf = np.asarray(confidence)
    if source.ndim != 3 or source.shape[1:] != (26, 3):
        raise ValueError("Depth cleanup needs metric Body26 points.")
    count = len(source)
    if roots.shape != (count, 3) or stamps.shape != (count,) or conf.shape != (count, 26):
        raise ValueError("Depth cleanup inputs must share their source-frame count.")
    if (not np.isfinite(threshold_m) or not 0 <= threshold_m <= .05
            or not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0)):
        raise ValueError("Depth cleanup needs ordered finite times and a threshold from 0 to .05 meters.")
    pins = np.zeros((count, 26), bool) if protected is None else np.asarray(protected, bool)
    if pins.shape != (count, 26):
        raise ValueError("Protected depth points must match the Body26 source frames.")
    output = source.copy()
    report = {"applied": False, "method": "bounded_camera_ray_residual_v1",
        "threshold_m": float(threshold_m), "corrected_points": 0, "max_depth_correction_m": 0.,
        "protected_points": int(pins.sum())}
    if threshold_m == 0 or count < 5:
        return output, report

    time_gaps = np.r_[False, np.diff(stamps) > max(.2, 3 * np.median(np.diff(stamps)))]
    changes = []
    residuals_before, residuals_after = [], []
    for joint, strength in _BODY26_STRENGTH.items():
        absolute = source[:, joint] + roots
        valid = ((conf[:, joint] > .3) & np.isfinite(conf[:, joint]) & ~pins[:, joint]
            & np.isfinite(absolute).all(axis=1) & (absolute[:, 2] > .15))
        valid &= ~time_gaps
        # Split at gaps and pins. Filtering across a one-frame manual edit can
        # otherwise pull neighboring data towards the automatic estimate.
        boundaries = np.diff(np.r_[False, valid, False].astype(np.int8))
        for start, end in zip(np.flatnonzero(boundaries == 1), np.flatnonzero(boundaries == -1)):
            if end - start < 5 or stamps[end-1] - stamps[start] < .12:
                continue
            segment_times = stamps[start:end]
            # Uniform time support makes the bandwidth stable for VFR video.
            dt = np.median(np.diff(segment_times))
            grid = np.linspace(segment_times[0], segment_times[-1],
                max(5, int(round((segment_times[-1] - segment_times[0]) / dt)) + 1))
            rate = (len(grid) - 1) / (grid[-1] - grid[0])
            depth = source[start:end, joint, 2]
            uniform = np.interp(grid, segment_times, depth)
            sigma = max(.5, .18 * rate)
            low = gaussian_filter1d(uniform, sigma, mode="nearest")
            # A plain Gaussian bends even a slow, large reach towards its
            # average. Cancel its leading curvature bias before extracting
            # the residual; high-frequency noise remains outside the baseline.
            baseline = 2 * low - gaussian_filter1d(low, sigma, mode="nearest")
            baseline = np.interp(segment_times, grid, baseline)
            # Subtract from the actual VFR samples, not a second interpolation
            # of their residuals, which would leave sampling jitter behind.
            residual = depth - baseline
            threshold = threshold_m * strength
            t = np.clip(np.abs(residual) / threshold - 1, 0, 1)
            keep = t**2 * (3 - 2 * t)
            keep = np.maximum(keep, gaussian_filter1d(keep, max(.5, .06 * rate)))
            correction = residual * (1 - keep)
            correction = np.clip(correction, -2 * threshold, 2 * threshold)
            # Absolute camera XY scales with absolute Z to keep the same ray.
            new_depth = absolute[start:end, 2] - correction
            ratio = new_depth / absolute[start:end, 2]
            changed = np.flatnonzero(np.abs(correction) > 1e-12)
            output[start + changed, joint, :2] = (absolute[start + changed, :2] * ratio[changed, None]
                - roots[start + changed, :2])
            output[start + changed, joint, 2] = depth[changed] - correction[changed]
            changes.extend(np.abs(correction))
            residuals_before.extend(residual)
            residuals_after.extend(residual * keep)
    if changes:
        report.update(applied=True,
            corrected_points=int(np.count_nonzero(np.asarray(changes) > 1e-6)),
            max_depth_correction_m=float(np.max(changes)),
            residual_rms_before_m=float(np.sqrt(np.mean(np.square(residuals_before)))),
            residual_rms_after_m=float(np.sqrt(np.mean(np.square(residuals_after)))))
    return output, report


def stabilize_skeletal_depth(track, actor, fps, camera_roots, protected_body26=None, threshold_m=.01):
    """Apply small ray corrections to solved limbs using the existing bend plane.

    Never feed these filtered points back through actor calibration or the
    unconstrained pose solver: a tiny input change there can select a different
    IK branch. Instead keep the solved skeleton, transport its original pole,
    and limit each local correction to 3 degrees and each joint to 2 thresholds.
    Preserve the hand/foot world orientation and all planted leg chains.
    """
    from dataclasses import replace
    from scipy.spatial.transform import Rotation
    from engine.ai_tracking.monocular_geometry import CAMERA_TO_STUDIO
    from engine.skeleton.rig_definition import BONE_INDEX, PARENT_INDICES, compute_forward_kinematics_sequence

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Depth cleanup needs a positive finite frame rate.")
    count = track.num_frames
    points = np.zeros((count, 26, 3))
    confidence = np.zeros((count, 26))
    # (canonical upper/middle/tip, corresponding Body26 point identities)
    chains = [("left_upper_arm", "left_forearm", "left_hand", (5, 7, 9)),
              ("right_upper_arm", "right_forearm", "right_hand", (6, 8, 10)),
              ("left_upper_leg", "left_lower_leg", "left_foot", (11, 13, 15)),
              ("right_upper_leg", "right_lower_leg", "right_foot", (12, 14, 16))]
    protected = (np.zeros((count, 26), bool) if protected_body26 is None
                 else np.asarray(protected_body26, bool).copy())
    if protected.shape != (count, 26):
        raise ValueError("Protected depth points must match the Body26 source frames.")
    for chain_index, (upper, middle, tip, identities) in enumerate(chains):
        for name, identity in zip((upper, middle, tip), identities):
            bone = BONE_INDEX[name]
            points[:, identity] = ((track.joint_positions[:, bone] - track.root_translation)
                @ CAMERA_TO_STUDIO)
            confidence[:, identity] = track.joint_confidence[:, bone]
        protected_ids = list(identities)
        if chain_index >= 2:
            protected_ids += [20, 22, 24] if chain_index == 2 else [21, 23, 25]
        blocked = protected[:, protected_ids].any(axis=1)
        if chain_index >= 2 and track.foot_contacts is not None:
            contact = np.any(track.foot_contacts[:, (chain_index-2)*2:(chain_index-1)*2] > 0, axis=1)
            # Protect the contact transitions as well as the planted samples.
            padded = np.pad(contact, (2, 2), mode="constant")
            blocked |= np.logical_or.reduce([padded[i:i+count] for i in range(5)])
        protected[:, identities[-1]] |= blocked
    filtered, candidate = stabilize_relative_depth(points, camera_roots, np.arange(count)/fps,
        confidence, threshold_m, protected)
    report = {"enabled": bool(threshold_m > 0), "applied": False,
        "method": "bounded_skeletal_camera_ray_v1", "threshold_m": float(threshold_m),
        "accepted_chain_frames": 0, "max_local_correction_deg": 0.,
        "max_joint_change_m": 0., "candidate": candidate}
    if not threshold_m or not candidate["corrected_points"]:
        return replace(track, cleanup_config={**track.cleanup_config, "depth_stabilization": report})

    rotations = track.local_rotations_xyzw.copy()
    affected = np.zeros(rotations.shape[:2], bool)
    position_affected = affected.copy()
    for upper, middle, tip, identities in chains:
        u, m, e = [BONE_INDEX[name] for name in (upper, middle, tip)]
        parent = PARENT_INDICES[u]
        descendants = {u}
        for bone, ancestor in enumerate(PARENT_INDICES):
            if ancestor in descendants:
                descendants.add(bone)
        delta = (filtered[:, identities[-1]] - points[:, identities[-1]]) @ CAMERA_TO_STUDIO.T
        for frame in np.flatnonzero(np.linalg.norm(delta, axis=1) > 1e-6):
            if protected[frame, identities[-1]]:
                continue
            a, b, c = track.joint_positions[frame, [u, m, e]].astype(float)
            l1, l2 = np.linalg.norm(b-a), np.linalg.norm(c-b)
            old_axis = c-a
            old_distance = np.linalg.norm(old_axis)
            if min(l1, l2, old_distance) < 1e-5:
                continue
            old_axis /= old_distance
            pole = b-a - np.dot(b-a, old_axis)*old_axis
            height = np.linalg.norm(pole)
            # A straight chain has no observed bend plane. Fade its correction
            # to zero instead of manufacturing a new elbow/knee direction.
            strength = np.clip((height-.01)/.03, 0, 1)
            strength = strength**2*(3-2*strength)
            if strength < 1e-4:
                continue
            pole /= height
            original_global = track.global_matrices[frame, [u, m, e], :3, :3].astype(float)
            original_local = Rotation.from_quat(track.local_rotations_xyzw[frame, [u, m, e]])
            accepted = None
            # Reduce an ill-conditioned correction continuously rather than
            # changing branch or accepting a large pose change near full reach.
            for fraction in (strength, strength*.5, strength*.25, strength*.125):
                target = c + delta[frame]*fraction
                axis = target-a
                distance = np.linalg.norm(axis)
                if not abs(l1-l2)+1e-6 < distance < l1+l2-1e-6:
                    continue
                axis /= distance
                new_pole = _swing_matrix(old_axis, axis) @ pole
                along = (l1*l1-l2*l2+distance*distance)/(2*distance)
                new_b = a + along*axis + np.sqrt(max(0., l1*l1-along*along))*new_pole
                if max(np.linalg.norm(new_b-b), np.linalg.norm(target-c)) > 2*threshold_m:
                    continue
                new_upper = _swing_matrix(b-a, new_b-a) @ original_global[0]
                new_lower = _swing_matrix(c-b, target-new_b) @ original_global[1]
                local = Rotation.from_matrix(np.stack([
                    track.global_matrices[frame, parent, :3, :3].T @ new_upper,
                    new_upper.T @ new_lower, new_lower.T @ original_global[2]]))
                angle = float(np.degrees((original_local.inv()*local).magnitude()).max())
                if angle <= 3:
                    accepted = local.as_quat()
                    report["max_local_correction_deg"] = max(report["max_local_correction_deg"], angle)
                    report["max_joint_change_m"] = max(report["max_joint_change_m"],
                        float(np.linalg.norm(new_b-b)), float(np.linalg.norm(target-c)))
                    break
            if accepted is None:
                continue
            # Stay in the original keyed hemispheres. Only the accepted
            # samples change; protected rows keep their exact channel values.
            accepted *= np.where(np.sum(accepted*track.local_rotations_xyzw[frame, [u, m, e]],
                axis=1, keepdims=True) < 0, -1, 1)
            rotations[frame, [u, m, e]] = accepted
            affected[frame, list(descendants)] = True
            position_affected[frame, list(descendants-{u})] = True
            report["accepted_chain_frames"] += 1

    changed_bones = np.flatnonzero(affected.any(axis=0))
    if changed_bones.size:
        positions, matrices = compute_forward_kinematics_sequence(
            track.root_translation, rotations, actor.rest_offsets_m)
        positions = np.where(position_affected[..., None], positions, track.joint_positions)
        matrices = np.where(affected[..., None, None], matrices, track.global_matrices)
        matrices[..., :3, 3] = positions
        report["applied"] = True
        return replace(track, local_rotations_xyzw=rotations, joint_positions=positions,
            global_matrices=matrices, cleanup_config={**track.cleanup_config, "depth_stabilization": report})
    return replace(track, cleanup_config={**track.cleanup_config, "depth_stabilization": report})
