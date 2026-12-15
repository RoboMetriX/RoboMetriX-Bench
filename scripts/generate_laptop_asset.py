"""Generate a fixed-base laptop with a passive screen hinge."""

import argparse
import json
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


def surface(stage: Usd.Stage, name: str, color: tuple[float, float, float],
            metallic: float, roughness: float) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, '/root/materials/' + name)
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('surface'))
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return material


def box(stage: Usd.Stage, path: str, size: tuple[float, float, float],
        center: tuple[float, float, float], material: UsdShade.Material) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*(center[i] + sign[i] * size[i] / 2 for i in range(3)))
                           for sign in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
                                        (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]])
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7])
    mesh.CreateSubdivisionSchemeAttr('none')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def body(stage: Usd.Stage, name: str, size: tuple[float, float, float],
         center: tuple[float, float, float], mass: float,
         shell: UsdShade.Material, contact: UsdShade.Material) -> None:
    prim = UsdGeom.Xform.Define(stage, '/root/' + name).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    inertia = UsdPhysics.MassAPI.Apply(prim)
    inertia.CreateMassAttr(mass)
    inertia.CreateCenterOfMassAttr(Gf.Vec3f(*center))
    inertia.CreateDiagonalInertiaAttr(Gf.Vec3f(*(mass * (sum(v*v for v in size) - v*v) / 12 for v in size)))
    inertia.CreatePrincipalAxesAttr(Gf.Quatf(1))
    UsdGeom.Xform.Define(stage, prim.GetPath().AppendChild('visual'))
    UsdGeom.Xform.Define(stage, prim.GetPath().AppendChild('collision'))
    box(stage, '/root/' + name + '/visual/shell', size, center, shell)
    mesh = box(stage, '/root/' + name + '/collision/shell', size, center, contact)
    mesh.CreatePurposeAttr('guide')
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
    mesh.GetPrim().CreateAttribute('physxCollision:contactOffset', Sdf.ValueTypeNames.Float).Set(0.0005)
    mesh.GetPrim().CreateAttribute('physxCollision:restOffset', Sdf.ValueTypeNames.Float).Set(0)
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(contact, materialPurpose='physics')


def generate(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output / 'Aligned.usd'))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, 'Z')
    root = UsdGeom.Xform.Define(stage, '/root').GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    root.CreateAttribute('physxArticulation:enabledSelfCollisions', Sdf.ValueTypeNames.Bool).Set(False)
    shell = surface(stage, 'shell', (0.28, 0.31, 0.35), 0.65, 0.35)
    display = surface(stage, 'display', (0.025, 0.12, 0.23), 0.0, 0.2)
    keys = surface(stage, 'keys', (0.035, 0.04, 0.05), 0.0, 0.65)
    trackpad = surface(stage, 'trackpad', (0.19, 0.21, 0.24), 0.3, 0.45)
    contact = UsdShade.Material.Define(stage, '/root/materials/contact')
    physics = UsdPhysics.MaterialAPI.Apply(contact.GetPrim())
    physics.CreateStaticFrictionAttr(0.65)
    physics.CreateDynamicFrictionAttr(0.5)
    physics.CreateRestitutionAttr(0)
    body(stage, 'base', (0.32, 0.22, 0.018), (0, 0, 0.009), 1.2, shell, contact)
    body(stage, 'screen', (0.32, 0.215, 0.008), (0, 0.1075, 0), 0.35, shell, contact)
    UsdGeom.Xformable(stage.GetPrimAtPath('/root/screen')).AddTranslateOp().Set((0, -0.11, 0.026))
    box(stage, '/root/screen/visual/display', (0.292, 0.186, 0.0004), (0, 0.108, -0.0042), display)
    for row in range(5):
        for col in range(12):
            box(stage, f'/root/base/visual/key_{row}_{col}', (0.020, 0.014, 0.001),
                ((col - 5.5) * 0.023, -0.073 + row * 0.018, 0.0185), keys)
    box(stage, '/root/base/visual/trackpad', (0.095, 0.043, 0.0004), (0, 0.071, 0.0182), trackpad)
    fixed = UsdPhysics.FixedJoint.Define(stage, '/root/joints/fixed_base')
    fixed.CreateBody1Rel().SetTargets(['/root/base'])
    hinge = UsdPhysics.RevoluteJoint.Define(stage, '/root/joints/hinge')
    hinge.CreateBody0Rel().SetTargets(['/root/base'])
    hinge.CreateBody1Rel().SetTargets(['/root/screen'])
    hinge.CreateAxisAttr('X')
    hinge.CreateLocalPos0Attr((0, -0.11, 0.026))
    hinge.CreateLocalPos1Attr((0, 0, 0))
    hinge.CreateLocalRot0Attr(Gf.Quatf(1))
    hinge.CreateLocalRot1Attr(Gf.Quatf(1))
    hinge.CreateLowerLimitAttr(0)
    hinge.CreateUpperLimitAttr(150)
    hinge.CreateCollisionEnabledAttr(False)
    hinge.GetPrim().CreateAttribute('physxJoint:jointFriction', Sdf.ValueTypeNames.Float).Set(0.5)
    stage.GetRootLayer().Save()
    metadata = dict(name='laptop', asset_type='fixed_base_articulation', root_prim='/root',
                    meters_per_unit=1, up_axis='Z', links=dict(base='/root/base', screen='/root/screen'),
                    grasp_frame='/root/screen', joint=dict(name='hinge', driven=False,
                    limits_deg=[0, 150], closed_angle_deg=0),
                    physics=dict(base_mass_kg=1.2, screen_mass_kg=0.35,
                                 joint_static_friction_nm=0.5, joint_dynamic_friction_nm=0.4,
                                 joint_viscous_friction_nm_s_rad=0.08,
                                 contact_static_friction=0.65, contact_dynamic_friction=0.5,
                                 restitution=0, contact_offset_m=0.0005, rest_offset_m=0),
                    provenance='Procedural geometry; engineering simulation parameters, not measured hardware.')
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    generate(parser.parse_args().output_dir)
