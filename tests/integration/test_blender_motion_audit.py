"""Audit the animation channels at 180 degrees, including an actual bad key."""

import json
from pathlib import Path
import subprocess

import pytest

from desktop.settings.app_settings import detect_blender_executable


def test_audit_distinguishes_matrix_sign_choice_from_a_real_channel_flip(tmp_path):
    blender = detect_blender_executable()
    if not blender:
        pytest.skip("Blender is not installed.")
    repo = Path(__file__).resolve().parents[2]
    script, output = tmp_path/"audit_channels.py", tmp_path/"audit_channels.json"
    script.write_text(f'''
import bpy,sys,math,json,importlib.util
from pathlib import Path
sys.path.insert(0,{str(repo/'blender_addon')!r})
from nuranova_mocap_bridge.auto_rig import create_nuranova_humanoid_rig
from nuranova_mocap_bridge.source_armature import _get_action_fcurves
spec=importlib.util.spec_from_file_location('channel_audit',{str(repo/'scripts/blender_motion_audit.py')!r})
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
bpy.ops.wm.read_factory_settings(use_empty=True)
arm=create_nuranova_humanoid_rig('AuditChannels')
bone=arm.pose.bones['left_upper_arm']
for frame,angle in enumerate(range(150,230,10),1):
    half=math.radians(angle)*.5
    bone.rotation_quaternion=(math.cos(half),0,0,math.sin(half))
    bone.keyframe_insert(data_path='rotation_quaternion',frame=frame)
for curve in _get_action_fcurves(arm.animation_data.action,arm):
    for key in curve.keyframe_points:key.interpolation='LINEAR'
good=module.audit_rigs(bpy.context.scene,[arm],1,8,{str(tmp_path/'good.npz')!r})[arm.name]
assert good['antipodal_steps']==0,good
assert good['max_midpoint_error_deg']<.1,good
bpy.context.scene.frame_set(4)
bone.rotation_quaternion.negate()
bone.keyframe_insert(data_path='rotation_quaternion',frame=4)
for curve in _get_action_fcurves(arm.animation_data.action,arm):
    for key in curve.keyframe_points:key.interpolation='LINEAR'
bad=module.audit_rigs(bpy.context.scene,[arm],1,8,{str(tmp_path/'bad.npz')!r})[arm.name]
assert bad['antipodal_steps']==2,bad
assert bad['max_midpoint_error_deg']>170,bad
Path({str(output)!r}).write_text(json.dumps({{'good_flips':good['antipodal_steps'],
 'bad_flips':bad['antipodal_steps'],'bad_midpoint_error':bad['max_midpoint_error_deg']}}))
''', encoding="utf-8")
    process = subprocess.run([blender,"--background","--python",str(script)],
        capture_output=True, text=True, timeout=120)
    assert output.exists(), process.stdout[-5000:]+process.stderr[-5000:]
    result = json.loads(output.read_text())
    assert result["good_flips"] == 0 and result["bad_flips"] == 2
