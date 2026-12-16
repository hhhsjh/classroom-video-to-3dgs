"""Use the Isaac Sim 5 Kit Python interpreter with the local USD 25.5 bindings."""

import os, shutil, json
from pathlib import Path
from pxr import Usd, UsdGeom, UsdRender, Gf, Vt
import numpy as np

w = Path(__file__).resolve().parent
root = w / "Room03_002"
orig = Path(os.environ["ROOM03_USD"])
assets = root / "assets"
assets.mkdir(parents=True, exist_ok=True)
shutil.copyfile(orig / "Classroom.usdc", assets / "Classroom.usdc")
view = "/World/Camera002"
cv = np.diag([1, -1, -1, 1])
stats = {}
for arm in ["simulation"]:
    filename = root / "Room03_002.usdc"
    d = np.load(w / (arm + ".npz"))
    tick = np.rint(d["timestamp_s"] * 30).astype(int).tolist()
    arrays = np.load(w / (arm + "_surf.npz"))
    v, faces, rgb = arrays["v"], arrays["faces"], arrays["rgb"]
    ch = d["ottoman_poses"]
    stage = Usd.Stage.CreateNew(str(filename))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    cls = UsdGeom.Xform.Define(stage, "/World/Classroom/SourceMesh")
    cls.GetPrim().GetReferences().AddReference("./assets/Classroom.usdc")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetTimeCodesPerSecond(30)
    stage.SetFramesPerSecond(30)
    stage.SetStartTimeCode(tick[0])
    stage.SetEndTimeCode(tick[-1])
    cam = UsdGeom.Camera.Define(stage, view)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(20.955 * 1280 / 720)
    cam.CreateFocalLengthAttr(20.955 * float(d["K"][0, 0]) / 720)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.025, 100))
    op = cam.AddTransformOp()
    for i, t in enumerate(tick):
        m = Gf.Matrix4d((d["camera_to_room_cv"][i] @ cv).T.tolist())
        op.Set(m, t)
        if i == 0:
            op.Set(m)
    settings = UsdRender.Settings.Define(stage, "/World/Render/Settings")
    product = UsdRender.Product.Define(stage, "/World/Render/Product")
    for prim in [settings, product]:
        prim.CreateCameraRel().SetTargets([view])
        prim.CreateResolutionAttr(Gf.Vec2i(720, 1280))
    settings.CreateProductsRel().SetTargets([product.GetPath()])
    stage.SetMetadata("renderSettingsPrimPath", "/World/Render/Settings")
    stage.GetRootLayer().customLayerData = {
        "cameraSettings": {"boundCamera": view},
        "source": "phone_002 | RePHO four-state | Room03 COLMAP door | recorded PhysX rollout",
    }
    chair = UsdGeom.Xform.Define(stage, "/World/Ottoman")
    obj = UsdGeom.Mesh.Define(stage, "/World/Ottoman/Upholstery")
    m = np.load(w / "ottoman_mesh.npz")
    obj.CreateSubdivisionSchemeAttr("none")
    obj.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(m["faces"].astype("i4").ravel()))
    obj.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(m["faces"]), 3, "i4")))
    obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(m["v"].astype("f4")))
    obj.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
        Vt.Vec3fArray.FromNumpy((m["rgb"] ** 2.2).astype("f4"))
    )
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
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1
    for prim in [
        UsdRender.Settings.Get(stage, "/World/Render/Settings"),
        UsdRender.Product.Get(stage, "/World/Render/Product"),
    ]:
        assert str(prim.GetCameraRel().GetTargets()[0]) == view
    for node in ["/World/Classroom/SourceMesh", "/World/Ottoman"]:
        assert any(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(stage.GetPrimAtPath(node)))
    camera = UsdGeom.Camera.Get(stage, view)
    fx = 720 * camera.GetFocalLengthAttr().Get() / camera.GetHorizontalApertureAttr().Get()
    fy = 1280 * camera.GetFocalLengthAttr().Get() / camera.GetVerticalApertureAttr().Get()
    assert np.max(np.abs(np.array([fx, fy]) - d["K"][:2, :2].diagonal())) < 0.001
    pts = UsdGeom.Mesh.Get(stage, "/World/RePHO_Skin").GetPointsAttr()
    seat = UsdGeom.Xform.Get(stage, "/World/Ottoman")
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
        max_abs_ottoman_matrix_error=max(diff),
        fx=fx,
        fy=fy,
    )
    print(arm, stats[arm])
(w / "usd_check.json").write_text(json.dumps(stats, indent=2))
