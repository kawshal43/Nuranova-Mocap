"""Character IK must respect object transforms and retain the end orientation."""

import json
from pathlib import Path
import subprocess

import pytest

from desktop.settings.app_settings import detect_blender_executable


@pytest.mark.parametrize("transform", ["normal", "mirrored", "nonuniform"])
@pytest.mark.parametrize("limb", ["arm", "leg"])
def test_character_ik_keeps_endpoint_orientation_and_local_lengths(tmp_path,transform,limb):
    blender=detect_blender_executable()
    if not blender:
        pytest.skip("Blender is not installed.")
    repo=Path(__file__).resolve().parents[2]
    script,result=tmp_path/"affine_ik.py",tmp_path/"affine_ik.json"
    script.write_text(f'''
import bpy,sys,json,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector,Quaternion
sys.path.insert(0,{str(repo/'blender_addon')!r})
from nuranova_mocap_bridge.auto_rig import create_nuranova_humanoid_rig
from nuranova_mocap_bridge.character_quality import solve_character_limb
bpy.ops.wm.read_factory_settings(use_empty=True)
arm=create_nuranova_humanoid_rig('AffineIK')
kind={limb!r}
names=['left_'+v for v in (('upper_arm','forearm','hand') if kind=='arm' else ('upper_leg','lower_leg','foot'))]
arm.pose.bones[names[1]].rotation_quaternion=Quaternion((1,0,0),.8)
scale=((-1,1,1,1) if {transform!r}=='mirrored' else (1.4,.65,1.1,1) if {transform!r}=='nonuniform' else (1,1,1,1))
arm.matrix_world=Matrix.Diagonal(scale)
bpy.context.view_layer.update()
mapping={{bone.name:bone.name for bone in arm.data.bones}}
end=arm.pose.bones[names[2]]
before=np.asarray((arm.matrix_world@end.matrix).to_3x3())
root=(arm.matrix_world@arm.pose.bones[names[0]].head).copy()
points=[arm.pose.bones[name].head.copy() for name in names]
lengths=[(points[i+1]-points[i]).length for i in (0,1)]
goal=arm.matrix_world@end.head+Vector((.005,.005,.005))
changes=solve_character_limb(arm,mapping,'left',kind,goal)
actual=arm.matrix_world@end.head
error=(goal-actual).length
assert error<1e-5,(kind,scale,error,tuple(goal),tuple(actual))
assert np.max(abs(np.asarray((arm.matrix_world@end.matrix).to_3x3())-before))<1e-5
assert (arm.matrix_world@arm.pose.bones[names[0]].head-root).length<1e-6
after=[arm.pose.bones[name].head.copy() for name in names]
assert max(abs((after[i+1]-after[i]).length-lengths[i]) for i in (0,1))<1e-6
Path({str(result)!r}).write_text(json.dumps({{'passed':True,'endpoint_error':error,'changes':changes}}))
''',encoding="utf-8")
    process=subprocess.run([blender,"--background","--factory-startup","--python-exit-code","1",
        "--python",str(script)],capture_output=True,text=True,timeout=120)
    assert result.exists(),process.stdout[-4000:]+process.stderr[-4000:]
    assert json.loads(result.read_text())["passed"]
