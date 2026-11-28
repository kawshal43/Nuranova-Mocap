"""Only the chosen correction preview should appear in a Blender render."""

import json
from pathlib import Path
import subprocess

import pytest

from desktop.settings.app_settings import detect_blender_executable


def test_character_comparison_and_cancel_preserve_artist_visibility(tmp_path):
    blender = detect_blender_executable()
    if not blender:
        pytest.skip("Blender is not installed.")
    addon = Path(__file__).resolve().parents[2]/"blender_addon"
    script, result = tmp_path/"visibility.py", tmp_path/"visibility.json"
    script.write_text(f'''
import bpy,sys,json
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,{str(addon)!r})
import nuranova_mocap_bridge as bridge
from nuranova_mocap_bridge.auto_rig import create_nuranova_humanoid_rig
from nuranova_mocap_bridge.character_quality import duplicate_character
from nuranova_mocap_bridge.character_export import bound_meshes
from nuranova_mocap_bridge.quality_ops import NURANOVA_OT_character_quality
bpy.ops.wm.read_factory_settings(use_empty=True)
bridge.register()
original=create_nuranova_humanoid_rig('VisibilityTest')
for name,hidden,render_hidden in [('Body',False,False),('HiddenAccessory',True,True),('ViewportOnly',False,True)]:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=8,ring_count=4)
    mesh=bpy.context.object;mesh.name=name
    mesh.vertex_groups.new(name='chest').add(list(range(len(mesh.data.vertices))),1.,'REPLACE')
    mesh.modifiers.new('Skin','ARMATURE').object=original
    mesh.hide_set(hidden);mesh.hide_render=render_hidden
working,mesh_map=duplicate_character(original)
working.name='Renamed correction rig'
bpy.data.objects[mesh_map['HiddenAccessory']].name='Renamed accessory'
mesh_map['HiddenAccessory']='Renamed accessory'
for obj in [original,*bound_meshes(original)]:obj.hide_set(True)
props=bpy.context.scene.nuranova_mocap
props.quality_original=original;props.quality_working=working;props.target_armature=working
assert bpy.ops.nuranova.compare_character()=={{'FINISHED'}}
assert props.target_armature==original
assert bpy.data.objects[mesh_map['Body']].hide_render,'Inactive correction copy still appears in renders'
assert not bpy.data.objects['Body'].hide_get() and not bpy.data.objects['Body'].hide_render
assert bpy.data.objects['HiddenAccessory'].hide_get() and bpy.data.objects['HiddenAccessory'].hide_render
assert not bpy.data.objects['ViewportOnly'].hide_get() and bpy.data.objects['ViewportOnly'].hide_render
bpy.ops.nuranova.compare_character()
assert props.target_armature==working
assert bpy.data.objects['Body'].hide_get() and bpy.data.objects['Body'].hide_render
assert not bpy.data.objects[mesh_map['Body']].hide_get() and not bpy.data.objects[mesh_map['Body']].hide_render
assert bpy.data.objects[mesh_map['HiddenAccessory']].hide_get() and bpy.data.objects[mesh_map['HiddenAccessory']].hide_render
assert not bpy.data.objects[mesh_map['ViewportOnly']].hide_get() and bpy.data.objects[mesh_map['ViewportOnly']].hide_render
states=[(obj,obj.hide_get(),obj.hide_render) for obj in [working,*bound_meshes(working)]]
partial,_=duplicate_character(working)
worker=SimpleNamespace(original=working,working=partial,visibility=states,restore_frame=1)
for obj,_,_ in states:obj.hide_set(True);obj.hide_render=True
NURANOVA_OT_character_quality._restore(worker,bpy.context,cancelled=True)
assert all((obj.hide_get(),obj.hide_render)==(hidden,render_hidden) for obj,hidden,render_hidden in states)
assert all(obj.hide_get() and obj.hide_render for obj in [partial,*bound_meshes(partial)])
assert partial['nuranova_incomplete']
complete,mapping=duplicate_character(working)
worker.working=complete
NURANOVA_OT_character_quality._restore(worker,bpy.context)
assert bpy.data.objects[mesh_map['Body']].hide_render
assert not bpy.data.objects[mapping[mesh_map['Body']]].hide_render
assert bpy.data.objects[mapping[mesh_map['HiddenAccessory']]].hide_get()
path={str(tmp_path/'saved.blend')!r}
bpy.ops.wm.save_as_mainfile(filepath=path)
bpy.ops.wm.open_mainfile(filepath=path)
bpy.ops.nuranova.compare_character()
assert not bpy.data.objects[mesh_map['Body']].hide_render
assert bpy.data.objects[mapping[mesh_map['Body']]].hide_render
from nuranova_mocap_bridge.character_export import export_character
states={{obj.name:(obj.hide_get(),obj.hide_render) for obj in bpy.context.scene.objects}}
exported=export_character(bpy.context.scene.nuranova_mocap.target_armature,
    {str(tmp_path/'visible_actor.glb')!r},variant='static',frame_start=1)
assert exported['passed'] and exported['meshes']==3,exported
assert states=={{obj.name:(obj.hide_get(),obj.hide_render) for obj in bpy.context.scene.objects}}
Path({str(result)!r}).write_text(json.dumps({{'passed':True,'export':exported}}))
''', encoding="utf-8")
    process = subprocess.run([blender,"--background","--factory-startup","--python-exit-code","1",
        "--python",str(script)],capture_output=True,text=True,timeout=120)
    assert result.exists(), process.stdout[-5000:]+process.stderr[-5000:]
    assert json.loads(result.read_text())["passed"]
