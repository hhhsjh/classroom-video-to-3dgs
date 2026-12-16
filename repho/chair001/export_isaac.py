"""Use the Isaac Sim 5 Kit Python interpreter with the local USD 25.5 bindings."""

import os, sys, shutil, json
from pathlib import Path
from pxr import Usd, UsdGeom, UsdRender, Gf, Vt
import numpy as np

w = Path(__file__).resolve().parent
root = w / ("Room03_Contact4_" + sys.argv[1])
orig = Path(os.environ["ROOM03_USD"])
assets = root / "assets"
assets.mkdir(parents=True, exist_ok=True)
for name in ["simulation.usda", "BlueChairMesh.usdc", "Classroom.usdc", "Room03_SAGE_7000.usdz"]:
    shutil.copyfile(orig / name, assets / name)
view = "/World/Camera001"
cv = np.diag([1, -1, -1, 1])
stats = {}
for arm in [sys.argv[1]]:
    filename = root / "Room03_Contact4.usdc"
    d = np.load(w / (arm + ".npz"))
    tick = np.rint(d["timestamp_s"] * 30).astype(int).tolist()
    arrays = np.load(w / (arm + "_surf.npz"))
    v, faces, rgb = arrays["v"], arrays["faces"], arrays["rgb"]
    ch = d["chair_poses"]
    stage = Usd.Stage.CreateNew(str(filename))
    stage.GetRootLayer().subLayerPaths = ["./assets/simulation.usda"]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetTimeCodesPerSecond(30)
    stage.SetFramesPerSecond(30)
    stage.SetStartTimeCode(tick[0])
    stage.SetEndTimeCode(tick[-1])
    for name in ["Physics", "RePHO", "BlueChair"]:
        stage.OverridePrim("/World/" + name).SetActive(False)
    for prim in [
        UsdRender.Settings.Get(stage, "/World/Render/Settings"),
        UsdRender.Product.Get(stage, "/World/Render/Product"),
    ]:
        prim.GetCameraRel().SetTargets([view])
    stage.SetMetadata("renderSettingsPrimPath", "/World/Render/Settings")
    stage.GetRootLayer().customLayerData = {
        "cameraSettings": {"boundCamera": view},
        "source": "phone_001 CC | seed 43, rollout 1 | "
        + arm
        + " | Room03 COLMAP | recorded physical states",
    }
    chair = UsdGeom.Xform.Define(stage, "/World/TrackedBlueChair")
    chair.GetPrim().GetReferences().AddReference("./assets/BlueChairMesh.usdc")
    tr = chair.AddTranslateOp()
    ori = chair.AddOrientOp()
    mesh = UsdGeom.Mesh.Define(stage, "/World/RePHO_Skin")
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype("i4").ravel()))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, "i4")))
    col = np.where(rgb < 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(col, dtype="f4"))
    )
    points = mesh.CreatePointsAttr()
    extent = mesh.CreateExtentAttr()
    for i, t in enumerate(tick):
        p = ch[i]
        arr = v[i]
        for k in [Usd.TimeCode.Default(), t] if i == 0 else [t]:
            tr.Set(Gf.Vec3d(*map(float, p[:3])), k)
            ori.Set(Gf.Quatf(float(p[6]), Gf.Vec3f(*map(float, p[3:6]))), k)
            points.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(arr)), k)
            extent.Set(Vt.Vec3fArray.FromNumpy(np.stack([arr.min(0), arr.max(0)])), k)
    stage.GetRootLayer().Save()
    stage = Usd.Stage.Open(str(filename))
    assert stage.GetRootLayer().customLayerData["cameraSettings"]["boundCamera"] == view
    assert not stage.GetPrimAtPath("/World/Physics").IsActive()
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1
    for prim in [
        UsdRender.Settings.Get(stage, "/World/Render/Settings"),
        UsdRender.Product.Get(stage, "/World/Render/Product"),
    ]:
        assert str(prim.GetCameraRel().GetTargets()[0]) == view
    for node in ["/World/Classroom/SourceMesh", "/World/TrackedBlueChair"]:
        assert any(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(stage.GetPrimAtPath(node)))
    camera = UsdGeom.Camera.Get(stage, view)

    fx = 720 * camera.GetFocalLengthAttr().Get() / camera.GetHorizontalApertureAttr().Get()
    fy = 1280 * camera.GetFocalLengthAttr().Get() / camera.GetVerticalApertureAttr().Get()
    assert np.max(np.abs(np.array([fx, fy]) - d["K"][:2, :2].diagonal())) < 0.001
    pts = UsdGeom.Mesh.Get(stage, "/World/RePHO_Skin").GetPointsAttr()
    seat = UsdGeom.Xform.Get(stage, "/World/TrackedBlueChair")
    assert pts.GetTimeSamples() == tick
    err = []
    diff = []
    for i, t in enumerate(tick):
        assert np.array_equal(np.asarray(pts.Get(t)), v[i])
        p = ch[i]
        m = (
            Gf.Matrix4d(1)
            .SetRotate(Gf.Rotation(Gf.Quatd(float(p[6]), Gf.Vec3d(*map(float, p[3:6])))))
            .SetTranslateOnly(Gf.Vec3d(*map(float, p[:3])))
        )
        diff.append(np.max(abs(np.asarray(seat.ComputeLocalToWorldTransform(t)) - np.asarray(m))))
        matrix = np.asarray(camera.ComputeLocalToWorldTransform(t)).T @ cv
        err.append(np.max(np.abs(matrix - d["camera_to_room_cv"][i])))

    assert max(err) < 1e-8 and max(diff) < 2.0e-6
    stats[arm] = dict(
        default_camera=view,
        frames=len(tick),
        fps=30,
        start=tick[0],
        end=tick[-1],
        vertices_checked_per_frame=v.shape[1],
        skin_exact=True,
        max_abs_camera_matrix_error=max(err),
        max_abs_chair_matrix_error=max(diff),
        fx=fx,
        fy=fy,
    )
    print(arm, stats[arm])
(w / "usd_check.json").write_text(json.dumps(stats, indent=2))
