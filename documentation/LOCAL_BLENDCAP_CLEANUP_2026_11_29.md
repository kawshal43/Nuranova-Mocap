# Local BlendCap cleanup review and delivery

29 November 2026. Delivery branch: `kawshal/bugFix`.

The local reference is `E:\2026\BlendCap-main\BlendCap-main`, version 1.1.1.
The previous hand fitting, visibility and audio work is documented in
[the earlier report](HAND_VISIBILITY_CONTACT_UPDATES_2026_11_29.md).
This follow-up adds two cleanup methods and corrects the Blender audit and FBX export.

## Delivered changes

**World-space head stabilization.** Small errors inherited from the torso,
spine and neck can leave the head wobbling even after local rotation smoothing.
The new pass builds a zero-phase world-orientation baseline, suppresses small
rotation residuals, then counter-rotates the head relative to its final parent.
An angle-magnitude gate preserves large gestures and widens around brief peaks.
It changes the head local rotation and its descendants' FK transforms only.
Short takes of 15 frames or fewer skip this pass safely.

**Bounded single-camera depth cleanup.** Small hand and swing-foot depth
residuals are filtered along the solved joints' original estimated camera rays. A curvature
correction in the baseline preserves slow reaches. The targets are applied to
the already solved skeleton using analytical two-bone IK, retaining the original
bend plane and wrist/foot world orientation. Straight limbs fade out rather
than acquiring an invented elbow/knee direction. Each added local rotation is
limited to 3 degrees and each joint movement to twice the chosen metric threshold.
Planted leg chains and two frames around stance transitions are protected.
Manual edits and depth hints protect the corresponding chain. Root motion,
actor calibration, observation confidence and finger articulation are preserved.
Unresolved moving-camera fallback disables this additional depth pass.

This pass runs after the established body smoothing, foot physics and observed
wrist orientation. It does not feed filtered targets back into actor calibration.

**Accurate Blender audit.** Matrix decomposition can choose the opposite
quaternion sign at 180 degrees without an actual channel error. The audit now
matches the keyed channel's hemisphere. A Blender regression verifies that a
smooth 150-to-220-degree turn produces zero false flips, while an intentionally
reversed quaternion key still produces two real flips and a bad halfway pose.

**Blender bridge 1.3.5: FBX fidelity.** Quarter-frame sampling preserves animation
between source keys when FBX changes rotation representations. A separate
near-gimbal conversion error also occurred at integer frame 467 of video 2:
the exporter's quaternion-to-Euler conversion changed the left clavicle enough
to fail the existing deformation check. The bridge detects inaccurate conversions
and reconstructs XYZ Euler rotations with double-precision normalization and
continuity. Its temporary exporter hook is restored even after exceptions.
The validation thresholds remain unchanged. Failure reports now identify the
affected bone and frame.

The solve controls contain **Head jitter threshold** (default 1 degree) and
**Depth jitter threshold (single video)** (default 1 cm). Both support **Off**,
persist in review settings, and have CLI equivalents:
`--head-jitter-deg` and `--depth-jitter-cm`. Off disables the corresponding new
pass; the existing solve cleanup still runs. Reduce these controls when very
small intentional movements should pass through. The head pass applies to both
single-camera and multi-camera solves; depth cleanup applies to single-camera
solves only.

## Regression found during implementation

The first depth prototype filtered metric points before anatomical fitting.
Although its direct changes were about 11 mm, rerunning the unconstrained pose
fit could select a different IK branch: maximum joint differences reached
350/414 mm in the two test clips. That prototype was rejected.

The delivered implementation modifies the solved pose with explicit joint and
angle bounds, retaining the existing pole and protecting contacts. Full-video
comparison confirms that the large differences are gone. The rejected experiment
and its measurements remain in the external test directory for traceability;
`with_depth/` is an obsolete prototype. Use `bounded_depth/` for final results.

The initial Gaussian depth baseline also softened a known slow reach, and a
second interpolation left extra VFR sampling jitter. Known-motion regressions
caught both problems; the curvature-corrected baseline and residuals measured
at original timestamps fix them.

## Validation

- Full suite: **251 passed, 1 optional skip**, zero failures. The skipped test
  requires the external Pose2Sim reference videos. A third-party Starlette/AnyIO
  deprecation warning remains nonblocking. Ruff and diff whitespace checks pass.
- Two complete independent videos: `single/1.mp4` (1,335 frames) and
  `single/2.mp4` (1,045 frames), **2,380 frames total**. These are separate takes;
  they were not synchronized or fused together. Native detector caches were
  reused unchanged; all downstream solving and cleanup ran again. Original
  video hashes and H5 pose round trips match exactly.
- Compared with the preceding shipped output: native observations, raw 3D input,
  timestamps, confidence, actor rest offsets, camera-root estimates, final root
  motion and finger quaternion channels match exactly. Planted leg positions
  match exactly. Maximum changed joint position is **12.564 / 16.806 mm**;
  maximum added local rotation is **2.948 / 2.987 degrees**. Accepted limb-frame
  corrections: **1,125 / 1,314**. Foot-slide scores remain **5.65 / 1.93 mm**,
  with both takes retaining Grade B. These are consistency measures, not
  ground-truth tracking accuracy.
- Blender MCP, in the user's open Blender: imported both complete takes into
  an isolated temporary scene, checked **2,380 integer poses and 2,378 halfway
  poses**, with 55 bones per pose. Zero keyed quaternion flips; largest halfway
  interpolation error below **0.00004 degrees**. Removed the temporary objects,
  actions and scene and restored the original scene, frame and mode without
  saving the user's file.
- Rebuilt Windows app: **40 source/entry modules** verified against bundled
  bytecode; current Blender resources verified. Actual CUDA/RTMW3D and
  CPU/MediaPipe runs pass startup, all 21 pages, native inference, hand fitting,
  cache reuse, preview selection/pop-out/zoom, cleanup-control persistence,
  audio alignment, cleanup bounds and Blender export checks.
- Full-take export verification includes an actual character GLB for video 1:
  55 bones, 60 shape channels and 2,669 integer/halfway samples. The original
  character file is unchanged. Maximum round-trip surface difference is
  **0.0323 mm**. Export integrity does not establish capture accuracy or removal
  of all character intersections.
- Complete motion-only FBX for video 2, executed with the packaged Windows
  Blender worker: 55 bones and 2,089 integer/halfway samples pass. Maximum joint
  difference is **0.00135 mm**, maximum deformation-matrix difference is
  **0.0000102**, and the 30 fps timebase is retained. The precise conversion
  repaired 7,525 samples whose original conversion lost accuracy.

FBX regressions cover Euler and quaternion source channels at eighth-frame
intervals, a near-gimbal clavicle, accurate quaternion normalization and exporter
hook restoration after failure. The captured real failure is also reproduced
and verified over frames 464-470 before repeating the complete take.

Known-motion tests cover slow gestures with inherited head noise, full turns,
brief nods and reaches, variable frame timing, missing observations, manual
protection, straight-limb ambiguity, fixed bone lengths, camera rays, swing-foot
orientation, stance transitions, short clips and disabled controls.

## Local SAM 3D Body evaluation

The supplied copy includes a working Python 3.12.16 / PyTorch 2.7.1 CUDA runtime,
SAM 3D Body weights and MHR assets. Separate reference runs completed an initial
8-frame probe and 120-frame body-and-hand sections from each test video
(frames 690-809 of video 1 and 520-639 of video 2). All numeric outputs are finite;
rotation orthogonality error is below 0.000001. Median reported processing times
are approximately 0.58 and 0.56 seconds per frame on this RTX 3060 Ti.

This establishes that the model runs locally. It does not establish superior
3D accuracy. Visual review also shows predicted finger points where the hands
are hidden in the back-facing test frame. The exported reference arrays have
no per-point confidence equivalent to Nuranova's review evidence. SAM is not
silently substituted for the current tracker.

Nuranova keeps its existing Python 3.11, NumPy/SciPy, ONNX Runtime, MediaPipe and
PySide6 stack. No BlendCap source, installer, weights or new runtime dependency
is incorporated. The user-owned reference environment runs separately for
evaluation. See [the license register](../LICENSE_REGISTER.md).

## Artifacts and remaining limits

The rebuilt app is `dist/NuranovaMocapStudio/NuranovaMocapStudio.exe`; retain its
whole application folder. The separate installable Blender bridge is
`installers/NuranovaMocapBridge.zip`, version 1.3.5.

External evidence root:
`D:\2026\nuranova-mocap\Mcapn_results\blendcap_local_2026_11_29`.
Final motion files, BVH exports and Blender audits are under `bounded_depth/`.
The root contains `cleanup_comparison.json`, `release_regressions.xml`,
`windows_bundle_manifest.json`, the frozen CPU/CUDA reports, `final_exports.json`,
`sam_reference_benchmark.json` and `reference_2D_review.png`.

The cleanup is deliberately bounded. Large ambiguous tracking errors, hidden
fingers and uncertain monocular depth still need review. Character proportions
can introduce mesh intersections after retargeting; use the existing Blender
character correction/review tools. These changes do not certify perfect motion,
all-body collision removal, or physical accuracy from a single camera.
