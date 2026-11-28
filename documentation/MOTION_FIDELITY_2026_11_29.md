# Motion fidelity, character correction and repeatability

29 November 2026. Branch: `kawshal/bugFix`. Blender bridge: **1.3.6**.
Comparative filter/solver baseline: commit `10d8659`.

This follows the [local BlendCap review](LOCAL_BLENDCAP_CLEANUP_2026_11_29.md).
The work fixes reproduced motion loss, inappropriate finger rotations,
character-transform errors and inconsistent cached reconstruction. It adds no
model, training requirement or third-party dependency.

## Finger motion

The previous filter could mistake a short deliberate fist for a tracking spike.
A known 100-degree close/open gesture was reduced to 5.14 degrees at 24 fps,
effectively zero at 30 fps, and 63.25 degrees at 60 fps. The revised filter retains
100 degrees at all three rates while still suppressing the isolated-spike test.
It protects coherent, sufficiently confident motion and its timing across both
filtering stages, including short gaps between native hand detections.
Interpolated samples retain zero observation confidence.

Further corrections prevent a late hand detection from establishing a pose
seconds earlier, ignore untrusted guesses in long gaps, and keep the palm entry
at identity even on very short tracks. The body wrist already supplies palm
orientation; finger channels must not apply it again.

Temporal averaging could also introduce axial rotation outside the existing
finger joint model and overshoot a supplied curl. The final rotations now remain
in the canonical curl/splay model, with single-axis non-hyperextending PIP/DIP
hinges and an envelope bounded by the input. The known 105-degree step no longer
overshoots. This preserves the established input model; it does not establish
the true pose of an invisible finger.

## Character contacts and transforms

Mesh containment is independent of triangle winding. Mirrored objects and
reversed mesh normals can no longer hide contained hand surfaces. Escape
directions orient the surface normal outward, and surface correction uses the
actual affine transform instead of discarding reflection or nonuniform scale.
Real skinned-sphere regressions require penetration improvement with a fixed
observed wrist under all four transform cases.

Hand and foot IK now solves in armature coordinates and transforms the goal
from world space. This retains the character's object transform, local limb
lengths, root position and end orientation. Before correction, a reachable
5 mm target displacement on nonuniformly scaled rigs missed by about 4.0 mm
for the arm and 5.35 mm for the leg. The six normal/mirrored/scaled regressions
now require endpoint errors below 0.01 mm.

Each contact proposal is evaluated before acceptance. A successful other-hand
correction survives rejection of a worse proposal. Changes to local scale or
translation, nonfinite transforms and excessive endpoint movement still trigger
the existing frame rollback. Review operates on a duplicate character.

The Blender comparison previously hid the inactive copy only in the viewport;
both versions could still render on top of each other. Comparison and cancellation
now control viewport and render visibility together, retain individual accessory
masks, and select the displayed character as the operation/export target.
Visibility snapshots survive saving, reopening and renaming objects. A real
Blender regression checks both comparison directions, cancellation, successful
completion, saved files and scoped GLB export without changing those masks.

An independent comparison on 14 poses from the supplied character files uses
the same updated detector to measure both implementations. Total squared
penetration depth falls from **0.0203523 to 0.0157600 m²**, about **22.6%**.
The largest remaining penetration among these poses falls from 94.1 to 82.5 mm.
Some individual poses remain slightly worse than the previous correction,
including approximately 1.52 mm at video 2, frame 1030. This is a measured
improvement with unresolved contacts, not universal collision removal.

## Repeatability

Full-video replay exposed a precision-dependent hand fit. Native float32
landmarks and the equivalent float64 cache values subtracted points at different
precision during hand-template calibration. Small template differences could
alter nonlinear fitting and subsequent wrist rotation. Before correction,
cached replay changed a hand endpoint by up to **134 mm** in the second video.
Calibration now consistently computes in double precision. Regression tests
require identical templates for equivalent live/cache values.

Cache loading also discarded an entire hand's image observations when just
one point was nonfinite, and confused zero-confidence observations with absent
ones. Explicit presence flags preserve these distinctions; older cache files
remain readable. No visibility or confidence is invented. The packaged app's
cache check now compares body transforms, finger rotations, palm orientation
and confidence rather than merely checking for a cache hit.

## Validation and delivery

The accompanying [bug sheet](MOTION_FIDELITY_BUG_SHEET_2026_11_29.csv) maps the
reproductions to regression tests. Detailed results and review copies are under
`D:\2026\nuranova-mocap\Mcapn_results\overnight_2026_11_29`.

- Final complete suite: **282 passed, 1 optional skip**, zero failures/errors.
  The skipped Pose2Sim test needs its external reference videos. A nonblocking
  third-party Starlette/AnyIO deprecation warning remains. Modified Python files
  pass Ruff and the changes pass Git whitespace checks.
- Fresh CUDA/RTMW3D analysis of both complete independent videos: **1,335 +
  1,045 = 2,380 frames**. Original hashes, ordered native timestamps and exact
  H5 pose round trips pass. These videos are separate takes, not camera views
  fused together.
- Full cached replay of both videos has **zero body-position, finger-quaternion
  and palm-quaternion difference** from fresh analysis. Compared with the
  preceding delivered cache-based results, final body/root positions and hand
  observation confidence also match exactly. The intended finger-filter changes
  do not alter the solved body trajectory.
  Facial blendshapes, head rotation, gaze, confidence, body matrices and contact
  flags reproduce exactly too. Separately derived review landmarks differ by
  at most **0.000239 mm** from floating-point subtraction; hand-template
  differences are below **0.000000086 mm**. These do not change the motion keys.
- All final finger rotations are finite and hemisphere-continuous. Quaternion
  norm error is below **0.00000006**; unintended axial rotation is below
  **0.000002 degrees**. PIP/DIP rotations retain their canonical hinge axes.
- Blender MCP imports both final takes into a temporary scene in the open
  Blender session: **2,380 integer and 2,378 halfway poses**, 55 bones each,
  finite transforms, zero keyed quaternion flips and interpolation errors below
  0.1 degrees. Temporary data is removed and the original scene/frame/mode
  restored without saving the user's file.
- Rebuilt Windows application: **42 unique source/entry components** verified
  against embedded bytecode, current Blender resources verified, and actual
  CPU/MediaPipe plus CUDA/RTMW3D runs pass. Checks include all 21 workspaces,
  measured startup tasks, native inference, image fitting, exact cached motion,
  audio alignment, preview selection/pop-out/zoom, persisted cleanup controls,
  bounded cleanup and the bundled Blender export worker.
- The bridge ZIP is compared byte-for-byte with current extension sources and
  declares version **1.3.6**.
- Complete corrected-character export round trips pass for GLB (video 1) and
  FBX (video 2): **55 bones, 60 shape channels, 2,669 / 2,089 integer/halfway
  validation poses**, 30 fps retained. Maximum joint differences are
  **0.0309 / 0.0258 mm** and surface differences **0.0323 / 0.0237 mm**.
  Hierarchy and facial channels pass. FBX uses quarter-frame sampling and the
  existing precise Euler conversion; its standard one-frame Blender import
  offset is accounted for in pose comparison. Export integrity does not measure
  tracking accuracy or certify a collision-free character.

The actual Blender UI correction sequence also runs over six continuous ranges:
video 1 frames **1–30, 690–735, 980–1020**, and video 2 frames **280–320,
520–560, 700–740**. These cover **240 corrected integer frames** followed by
temporal regularization and **908 integer/half/quarter validation poses**.
The following comparisons use the same uncorrected retarget as their baseline,
not the earlier 14-pose comparison against the previous solver.

| Video | Validation poses | Poses still reporting contacts | Baseline maximum depth mm | Final maximum depth mm | Reduction in summed squared depth |
|---|---:|---:|---:|---:|---:|
| 1 | 430 | 398 | 88.64 | 78.40 | 64% |
| 2 | 478 | 471 | 100.78 | 100.23 | 47% |

Many poses still report intersections, including forearm/thigh contact in
video 1 and hand/head contact in video 2. Some interpolated poses worsen slightly
after correction regularization. Bounded correction and preservation of the
performance take priority over unrestricted limb displacement. These are
explicit remaining review items, not fixed defects or evidence of perfect mocap.

The prepared files `Overnight_1_Character_Review.blend` and
`Overnight_2_Character_Review.blend` select the corrected rig, hide other actor
copies in viewport/render, embed contact-review results and retain identical
motion-key digests during review setup. The matching `.glb` / `.fbx` exports,
`character_range_delivery.json`, `character_range_summary.json`, per-range
results and review-setup receipts are in the evidence root.

A paired image-consistency check uses 490 high-confidence native hand samples,
the same fitted palm/template for both versions, and weak-perspective projection.
Median errors improve slightly; some 90th-percentile errors worsen slightly.
These changes preserve known fast motion and joint structure without claiming a
large detector-accuracy improvement. This comparison uses fitting observations,
not independent ground-truth 3D motion or the retargeted character mesh.

| Video / hand | Samples | Previous median px | Updated median px | Previous p90 px | Updated p90 px |
|---|---:|---:|---:|---:|---:|
| 1 / left | 90 | 5.32 | 5.26 | 9.78 | 9.70 |
| 1 / right | 123 | 4.84 | 4.81 | 13.87 | 13.90 |
| 2 / left | 143 | 5.30 | 5.29 | 15.02 | 15.01 |
| 2 / right | 134 | 5.99 | 5.92 | 12.68 | 12.73 |

Final native H5/JSON/BVH files and source-armature MCP audits are in
`canonical_native/`. `canonical_cache_replay.json` records the exact replay.
`final_finger_validation.json`, `final_finger_image_proxy.json`,
`character_probe_transactions.json`, `pytest_delivery.xml`,
`windows_bundle_manifest.json` and the frozen CPU/CUDA reports provide the
corresponding measurements. Earlier `native/`, `verified_native/` and
`cache_replay/` folders are intermediate experiments, not final delivery.

The executable is `dist/NuranovaMocapStudio/NuranovaMocapStudio.exe`; keep its
whole folder. The separate Blender extension is
`installers/NuranovaMocapBridge.zip`. Install bridge 1.3.6 to use the updated
character correction in an existing Blender installation.

Original videos and character files are preserved. Single-camera depth, hidden
fingers, large ambiguous motion and intersections introduced by character
proportions still require review. The tests establish the stated consistency,
motion-preservation and export behavior, not ground-truth mocap accuracy or a
guarantee of bug-free software on every character and recording.
