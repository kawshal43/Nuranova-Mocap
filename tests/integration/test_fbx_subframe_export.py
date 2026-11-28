"""FBX resampling must preserve Euler and quaternion source motion between keys."""

import json
from pathlib import Path
import subprocess

import pytest

from desktop.settings.app_settings import detect_blender_executable


@pytest.mark.parametrize("mode", ["XYZ", "QUATERNION"])
def test_fbx_fast_noncommuting_rotations_preserve_subframes(tmp_path, mode):
    blender = detect_blender_executable()
    if not blender:
        pytest.skip("Blender is not installed.")
    repo = Path(__file__).resolve().parents[2]
    script, result = tmp_path/"fbx_subframes.py", tmp_path/"fbx_subframes.json"
    script.write_text(f'''
import bpy,sys,json,numpy as np
from pathlib import Path
from mathutils import Euler
sys.path.insert(0,{str(repo/'blender_addon')!r})
from nuranova_mocap_bridge.auto_rig import create_nuranova_humanoid_rig
from nuranova_mocap_bridge.source_armature import _get_action_fcurves
from nuranova_mocap_bridge.character_export import export_character,_sample_pose
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.render.fps=30
arm=create_nuranova_humanoid_rig('SubframeActor')
bone=arm.pose.bones['left_upper_arm']
bone.rotation_mode={mode!r}
for frame,angles in enumerate([(.2,.1,.3),(.4,.2,.5),(.6,.1,.7),(.4,-.1,.9)],1):
    if bone.rotation_mode=='QUATERNION':
        bone.rotation_quaternion=Euler(angles,'XYZ').to_quaternion()
        bone.keyframe_insert(data_path='rotation_quaternion',frame=frame)
    else:
        bone.rotation_euler=angles
        bone.keyframe_insert(data_path='rotation_euler',frame=frame)
for curve in _get_action_fcurves(arm.animation_data.action,arm):
    for key in curve.keyframe_points:key.interpolation='LINEAR'
frames=np.arange(1,4.01,.125)
names,positions,_,_,_,expected=_sample_pose(arm,[],frames)
path=Path({str(tmp_path/'subframes.fbx')!r})
report=export_character(arm,path,variant='motion',frame_start=1,frame_end=4)
assert report['passed'],report
imported_scene=bpy.data.scenes.new('ImportedFBX')
imported_scene.render.fps=30
bpy.context.window.scene=imported_scene
bpy.ops.import_scene.fbx(filepath=str(path))
imported=next(o for o in imported_scene.objects if o.type=='ARMATURE')
offset=imported.animation_data.action.frame_range[0]-1
errors=[]
for index,frame in enumerate(frames):
    sample=frame+offset
    imported_scene.frame_set(int(np.floor(sample)),subframe=sample%1)
    world=imported.matrix_world
    actual=[np.asarray((world@imported.pose.bones[name].matrix@
        imported.data.bones[name].matrix_local.inverted_safe()@world.inverted_safe()).to_3x3()) for name in names]
    errors.append(float(np.max(abs(np.asarray(actual)-expected[index]))))
assert max(errors)<.001,errors
Path({str(result)!r}).write_text(json.dumps({{'report':report,'eighth_frame_max_matrix_error':max(errors)}}))
''', encoding="utf-8")
    process = subprocess.run([blender,"--background","--factory-startup","--python-exit-code","1",
        "--python",str(script)], capture_output=True, text=True, timeout=120)
    assert result.exists(), process.stdout[-6000:]+process.stderr[-6000:]
    assert json.loads(result.read_text())["report"]["passed"]


def test_fbx_near_gimbal_clavicle_and_conversion_hook_restoration(tmp_path):
    blender = detect_blender_executable()
    if not blender:
        pytest.skip("Blender is not installed.")
    import numpy as np
    from scipy.spatial.transform import Rotation
    from engine.data_format.motion_io import MotionCaptureDocument, SkeletalMotionTrack, export_blender_json
    from engine.skeleton.rig_definition import (
        BONE_INDEX, BONE_NAMES, PARENT_INDICES, DEFAULT_REST_OFFSETS_M,
        compute_forward_kinematics_sequence,
    )
    repo = Path(__file__).resolve().parents[2]
    count = 3
    rotations = np.tile([0., 0., 0., 1.], (count, 25, 1))
    rotations[:, BONE_INDEX["left_clavicle"]] = Rotation.from_euler("xyz", [
        [-.001294266, 2.02154119, -.002814476], [-.001, 2.022, -.0022],
        [-.0008, 2.023, -.002]], degrees=True).as_quat()
    root = np.tile([0., 0., .96], (count, 1))
    positions, matrices = compute_forward_kinematics_sequence(root, rotations, DEFAULT_REST_OFFSETS_M)
    track = SkeletalMotionTrack(root, rotations[:, 0], rotations, matrices, positions, np.ones((count, 25)))
    document = MotionCaptureDocument("test", "test", "gimbal", "test", 30.,
        (np.arange(count)/30*1e9).astype(np.int64), BONE_NAMES, PARENT_INDICES, DEFAULT_REST_OFFSETS_M, track)
    payload = export_blender_json(document, tmp_path/"gimbal.json")
    script, result = tmp_path/"gimbal.py", tmp_path/"gimbal_result.json"
    script.write_text(f'''
import bpy,sys,json,numpy as np
from pathlib import Path
from mathutils import Quaternion
sys.path.insert(0,{str(repo/'blender_addon')!r})
from nuranova_mocap_bridge.source_armature import create_source_armature_from_payload,load_nmocap_json
from nuranova_mocap_bridge.character_export import export_character,_precise_xyz_euler,_precise_fbx_rotation_channels
from io_scene_fbx.fbx_utils import ObjectWrapper
bpy.ops.wm.read_factory_settings(use_empty=True)
q=Quaternion((.5088080167770386,-.49110859632492065,.5087671279907227,.49100175499916077))
euler=_precise_xyz_euler(q)
assert np.max(abs(np.asarray(euler.to_matrix())-np.asarray(q.normalized().to_matrix())))<1e-6
before=ObjectWrapper.fbx_object_tx
try:
    with _precise_fbx_rotation_channels(True):
        raise RuntimeError('restore hook on failure')
except RuntimeError:pass
assert ObjectWrapper.fbx_object_tx is before
arm=create_source_armature_from_payload(load_nmocap_json({str(payload)!r}),push_nla=False)
report=export_character(arm,{str(tmp_path/'gimbal.fbx')!r},variant='motion',frame_start=1,frame_end=3)
assert report['passed'] and report['max_deformation_matrix_error']<1e-5,report
assert report['rotation_conversion']['repaired_samples']>0,report
assert ObjectWrapper.fbx_object_tx is before
Path({str(result)!r}).write_text(json.dumps(report))
''', encoding="utf-8")
    process = subprocess.run([blender,"--background","--factory-startup","--python-exit-code","1",
        "--python",str(script)], capture_output=True, text=True, timeout=120)
    assert result.exists(), process.stdout[-6000:]+process.stderr[-6000:]
    assert json.loads(result.read_text())["passed"]
