"""Repair derived convex-face normals locally, without changing mesh geometry.

Use the area of the complete polygon loop (Newell), rather than its first
three possibly collinear vertices. MuJoCo upstream issue #3691 / 9f03538.
"""
import json
from pathlib import Path
import numpy as np
from mjlab.sim.sim import MujocoCfg

BASE=Path(__file__).resolve().parent


def repair(model):
    # The new cradle also collides. Repair its convex-piece derived normals
    # alongside hand meshes, rather than leaving that part of the plant out.
    import mujoco
    meshes=sorted({int(model.geom_dataid[i]) for i in range(model.ngeom)
        if model.geom_type[i]==mujoco.mjtGeom.mjGEOM_MESH
        and (model.geom_contype[i] or model.geom_conaffinity[i])})
    assert min(meshes)>=0
    changes=[]
    for mesh in meshes:
        vertices=model.mesh_vert[model.mesh_vertadr[mesh]:][:model.mesh_vertnum[mesh]].astype(np.float64)
        for p in range(model.mesh_polyadr[mesh],model.mesh_polyadr[mesh]+model.mesh_polynum[mesh]):
            ids=model.mesh_polyvert[model.mesh_polyvertadr[p]:][:model.mesh_polyvertnum[p]]
            loop=vertices[ids];center=loop.mean(0);local=loop-center
            normal=np.cross(local,np.roll(local,-1,axis=0)).sum(0)
            area=float(np.linalg.norm(normal))
            assert area>1e-15,('Degenerate collision polygon',mesh,p)
            normal/=area
            outward=float(normal@(center-vertices.mean(0)))
            assert abs(outward)>1e-15,('Flat/degenerate collision polygon',mesh,p)
            # Mirrored source meshes can reverse loop winding. Collision face
            # normals must point away from an interior convex-mesh centroid.
            if outward<0:normal=-normal
            angle=float(np.degrees(np.arccos(np.clip(normal@model.mesh_polynormal[p],-1,1))))
            if angle>1:changes.append(dict(mesh=model.mesh(mesh).name,polygon=p,angle_deg=angle))
            model.mesh_polynormal[p]=normal
    return changes


class PolygonNormalMujocoCfg(MujocoCfg):
    def apply(self,model):
        super().apply(model)
        repair(model)
