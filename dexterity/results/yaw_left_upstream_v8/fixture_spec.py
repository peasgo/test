"""Fixed CAD-nominal left-hand cradle/table assembly.

Call once on the final assembled MjSpec before compilation. The hand XML remains
in its own identity base frame; the calibrated CAD mounting transform is applied
here. These assets are not a hardware metrology certificate.
"""
import json
from pathlib import Path

import mujoco as mj
import numpy as np


BASE = Path(__file__).resolve().parent
CONTRACT = BASE / 'mount_contract.json'
COLLISION_AUDIT = BASE / 'fixture_prism_collision_audit.json'


def read_mount_contract():
    contract = json.loads(CONTRACT.read_text())
    assert contract['mount_basis'] == 'cad_seating_not_hardware_measurement'
    assert contract['simulation_mount_acceptable']
    return contract


def add_fixture(spec, *, robot_root='robot/left_hand_base_link', apply_mount=True):
    contract = read_mount_contract()
    audit = json.loads(COLLISION_AUDIT.read_text())
    assert audit['hull_count'] <= 160, 'Reject overly fragmented reference colliders'
    assert audit['validation']['central_raw_void_filled_by_convex_pieces'] == 0
    if apply_mount:
        root = spec.body(robot_root)
        assert root is not None, robot_root
        root.pos[:] = contract['hand_base_world']['position_m']
        root.quat[:] = contract['hand_base_world']['quaternion_wxyz']
    # All fixture bodies are world-fixed and have no joints.
    table = spec.worldbody.add_body(name='fixture/table_body')
    table.add_geom(name='robot/work_table', type=mj.mjtGeom.mjGEOM_PLANE,
                   pos=[0., 0., contract['table']['top_world_z_m']],
                   size=[.6, .6, .01], group=0, rgba=[.38, .31, .23, 1.],
                   contype=4, conaffinity=3, condim=3,
                   friction=[.8, .005, .0001],
                   solref=[.001, 1.], solimp=[.95, .99, .001, .5, 2.], solmix=10.)
    cradle = spec.worldbody.add_body(name='fixture/cradle_body',
                                    pos=contract['cradle_world']['position_m'],
                                    quat=contract['cradle_world']['quaternion_wxyz'])
    spec.add_mesh(name='fixture_cradle_visual_mesh',
                  file=str(BASE / contract['cradle_world']['source_stl']), scale=[.001, .001, .001])
    cradle.add_geom(name='fixture/cradle_visual', type=mj.mjtGeom.mjGEOM_MESH,
                    meshname='fixture_cradle_visual_mesh', group=2,
                    contype=0, conaffinity=0, rgba=[.16, .38, .57, 1.], density=0.)
    for index, item in enumerate(audit['pieces']):
        name = f'fixture_cradle_convex_{index:03d}'
        spec.add_mesh(name=name, file=str(BASE / item['file']))
        cradle.add_geom(name=f'fixture/cradle_collision_{index:03d}',
                        type=mj.mjtGeom.mjGEOM_MESH, meshname=name, group=3,
                        contype=4, conaffinity=3, condim=3,
                        friction=[1., .005, .0001],
                        solref=[.003, 1.], solimp=[.95, .99, .001, .5, 2.],
                        density=0., rgba=[.16, .38, .57, 1.])
    return contract


def audit_compiled_fixture(model):
    contract = read_mount_contract()
    data = mj.MjData(model)
    mj.mj_kinematics(model, data)
    root = next((mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
                 for name in ['robot/left_hand_base_link', 'left_hand_base_link']
                 if mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name) >= 0), -1)
    assert root >= 0
    assert np.allclose(data.xpos[root], contract['hand_base_world']['position_m'], atol=1e-10)
    assert np.allclose(data.xmat[root].reshape(3, 3), contract['hand_base_world']['rotation_matrix'], atol=1e-10)
    for name in ['fixture/table_body', 'fixture/cradle_body']:
        body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
        assert body >= 0 and model.body_jntnum[body] == 0
    count = sum((mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, i) or '').startswith('fixture/cradle_collision_')
                for i in range(model.ngeom))
    expected = json.loads(COLLISION_AUDIT.read_text())['hull_count']
    assert count == expected
    return dict(state='passed', mount_basis=contract['mount_basis'], fixture_hulls=count,
                base_world_position_m=data.xpos[root].tolist(),
                base_world_rotation=data.xmat[root].reshape(3, 3).tolist(),
                table_top_z_m=contract['table']['top_world_z_m'],
                hardware_pose_calibrated=False)
