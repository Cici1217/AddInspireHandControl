"""Run with the isolated USD conversion Python; exercises real physics and files."""

import subprocess
import zipfile

import numpy as np
import pytest

from gear_sonic.scene_modeling import api, projects
from gear_sonic.scene_modeling.converter import build, convert
from gear_sonic.scene_modeling.paths import ROOT
from gear_sonic.scene_modeling.validate import validate

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("pxr")
pytest.importorskip("coacd")
if int(mujoco.__version__.split(".")[0]) < 4:
    pytest.skip("USD decoder requires the scene conversion environment", allow_module_level=True)


def fixture_usdz(tmp_path, *, concave=False, sdf=False, joint=False, floating=False):
    from PIL import Image
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    import trimesh

    source = tmp_path / "input"
    source.mkdir()
    stage = Usd.Stage.CreateNew(str(source / "model.usda"))
    UsdGeom.SetStageUpAxis(stage, "Y")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(world.GetPrim())
    material = UsdShade.Material.Define(stage, "/World/Material")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(0.5)
    physics.CreateDynamicFrictionAttr(0.5)
    physics.CreateRestitutionAttr(0)
    shader = UsdShade.Shader.Define(stage, "/World/Material/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    texture = UsdShade.Shader.Define(stage, "/World/Material/Texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("texture.png"))
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    Image.new("RGB", (2, 2), (100, 180, 220)).save(source / "texture.png")

    table = trimesh.creation.box(extents=[0.8, 0.05, 0.6])
    table.apply_translation([0.75, 0.7, 0])
    if concave:
        parts = []
        for offset in [-0.06, 0.06]:
            part = trimesh.creation.box(extents=[0.04, 0.06, 0.1])
            part.apply_translation([offset, 0, 0])
            parts.append(part)
        obj = trimesh.util.concatenate(parts)
    else:
        obj = trimesh.creation.box(extents=[0.06, 0.06, 0.06])
    obj.apply_translation([2 if floating else 0.7, 0.85, 0])
    for name, mesh, dynamic in [("Table", table, False), ("Object", obj, True)]:
        body = UsdGeom.Xform.Define(stage, "/World/" + name)
        if dynamic:
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim()).CreateRigidBodyEnabledAttr(True)
            UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(0.41)
        geom = UsdGeom.Mesh.Define(stage, str(body.GetPath()) + "/Mesh")
        geom.CreatePointsAttr([Gf.Vec3f(*v) for v in mesh.vertices])
        geom.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
        geom.CreateFaceVertexIndicesAttr(mesh.faces.ravel().tolist())
        UsdGeom.PrimvarsAPI(geom).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
            [Gf.Vec2f(0, 0)] * len(mesh.vertices)
        )
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(geom.GetPrim()).CreateApproximationAttr(
            "sdf" if sdf else "convexDecomposition"
        )
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(material)
    if joint:
        UsdPhysics.FixedJoint.Define(stage, "/World/TestJoint")
    stage.GetRootLayer().Save()
    result = tmp_path / "scene.usdz"
    with zipfile.ZipFile(result, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in source.iterdir():
            archive.write(path, path.name)
    return result


@pytest.mark.parametrize(
    "position,yaw,expected",
    [
        ((0, 0, 0), 0, [0.7, 0, 0.85]),
        ((0.1, 0.2, 0.3), 90, [0.1, 0.9, 1.15]),
    ],
)
def test_textures_axes_mass_contact_and_relocation(tmp_path, position, yaw, expected):
    output = tmp_path / "bundle"
    convert(fixture_usdz(tmp_path), output, position=position, yaw=yaw)
    moved = tmp_path / "renamed"
    output.rename(moved)
    validate(moved)
    m = mujoco.MjModel.from_xml_path(str(moved / "scene.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert m.njnt == 1 and m.ntex == 1
    body = m.body("scene_/World/Object").id
    np.testing.assert_allclose(d.xipos[body], expected, atol=1e-6)
    np.testing.assert_allclose(m.body_mass[body], 0.41, rtol=1e-6)
    for _ in range(2000):
        mujoco.mj_step(m, d)
    assert abs(d.xipos[body, 2] - (0.755 + position[2])) < 0.002
    assert d.ncon > 0
    start = d.xipos[body].copy()
    for _ in range(100):
        d.xfrc_applied[body, 0] = 5
        mujoco.mj_step(m, d)
    assert d.xipos[body, 0] > start[0] + 0.02
    assert m.geom_friction[m.geom_contype != 0, 0].tolist() == [0.5, 0.5]
    runtime = ROOT / ".venv_sim/bin/python"
    if runtime.exists():
        subprocess.run(
            [str(runtime), "-m", "gear_sonic.scene_modeling.validate", str(moved)], cwd=ROOT, check=True
        )


def test_nonconvex_collision_preserves_gap(tmp_path):
    from scipy.spatial import ConvexHull

    output = tmp_path / "bundle"
    result = convert(fixture_usdz(tmp_path, concave=True), output)
    assert result["collision_parts"] > 2
    spec = mujoco.MjSpec.from_file(str(output / "environment.xml"))
    # The gap between both object components cannot lie inside any collision hull.
    for geom in spec.geoms:
        if not geom.contype or "/Object/" not in geom.name:
            continue
        mesh = spec.mesh(geom.meshname)
        hull = ConvexHull(np.array(mesh.uservert).reshape(-1, 3))
        point = np.array([0.7, 0.85, 0])
        assert np.max(hull.equations[:, :3] @ point + hull.equations[:, 3]) > 0.01
    validate(output)


def test_actual_inspire_palm_contacts_object(tmp_path):
    robot = ROOT / "gear_sonic/devices/inspire/assets/scene_41dof_rh56dfx.xml"
    output = tmp_path / "bundle"
    convert(fixture_usdz(tmp_path), output, robot=robot)
    validate(output, robot)
    # Run the contact assertion in the same runtime that controls G1.
    code = """
import mujoco, numpy as np, sys
m = mujoco.MjModel.from_xml_path(sys.argv[1])
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
body = m.body('scene_/World/Object').id
palm = m.geom('collision_hand_left_palm_0').id
joint = int(m.body_jntadr[body])
qpos = int(m.jnt_qposadr[joint])
d.qpos[qpos:qpos+3] += d.geom_xpos[palm] - d.xipos[body]
mujoco.mj_forward(m, d)
contacts = [c for c in d.contact if palm in c.geom and body in m.geom_bodyid[c.geom]]
assert contacts, 'Inspire palm cannot contact the imported object'
mujoco.mj_step(m, d)
assert np.isfinite(d.qvel).all()
assert np.linalg.norm(d.qvel[int(m.jnt_dofadr[joint]):][:3]) > .01
print('Inspire palm contact and object response passed on MuJoCo', mujoco.__version__)
"""
    subprocess.run([str(ROOT / ".venv_sim/bin/python"), "-c", code, str(output / "scene.xml")], check=True)


@pytest.mark.parametrize("option, message", [("sdf", "PhysX SDF"), ("joint", "带关节")])
def test_unsupported_physics_is_explicit(tmp_path, option, message):
    with pytest.raises(ValueError, match=message):
        convert(fixture_usdz(tmp_path, **{option: True}), tmp_path / "bundle")


def test_failed_validation_does_not_publish_scene(tmp_path):
    import base64

    root = tmp_path / "root"
    root.mkdir()
    (root / "gear_sonic").symlink_to(ROOT / "gear_sonic", target_is_directory=True)
    p = projects.create(root, "unsupported placement")
    projects.save(
        root,
        p["id"],
        0,
        {"schema": "rialto.project.v1", "scene": {"object": {"type": "Group"}}, "tree": [], "objects": []},
    )
    source = fixture_usdz(tmp_path, floating=True)
    api.save_usd(root, p["id"], 1, base64.b64encode(source.read_bytes()).decode())
    with pytest.raises(subprocess.CalledProcessError):
        build(root, p["id"], "table", 1, sim_python=ROOT / ".venv_sim/bin/python")
    assert not (root / "scenes/inspire/table").exists()
    assert not list((root / "scenes/inspire").iterdir())
    assert not api.exports(root)
