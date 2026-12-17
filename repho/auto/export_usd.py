"""Export either the reference or a continuous passing PhysX rollout, using MJCF geometry."""

import argparse
from pathlib import Path
from xml.etree import ElementTree
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, Gf


def animate(node, pos, quat):
    move = node.AddTranslateOp()
    turn = node.AddOrientOp()
    for i, (p, q) in enumerate(zip(pos, quat)):
        v = Gf.Vec3d(*p.astype(float).tolist())
        rot = Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3].astype(float).tolist()))
        if i == 0:
            move.Set(v)
            turn.Set(rot)
        move.Set(v, i)
        turn.Set(rot, i)


def cuboid(stage, path, dims, color):
    box = UsdGeom.Cube.Define(stage, path)
    box.CreateSizeAttr(1.0)
    box.CreateDisplayColorAttr([color])
    box.AddScaleOp().Set(Gf.Vec3f(*dims.astype(float).tolist()))
    return box


def body_geom(stage, path, geom, color):
    kind = geom.get("type")
    size = np.fromstring(geom.get("size"), sep=" ")
    local = UsdGeom.Xform.Define(stage, path)
    pos = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
    quat = np.fromstring(geom.get("quat", "1 0 0 0"), sep=" ")
    path += "/Shape"
    if kind == "capsule":
        start, end = np.fromstring(geom.get("fromto"), sep=" ").reshape(2, 3)
        pos = (start + end) / 2
        capsule = UsdGeom.Capsule.Define(stage, path)
        capsule.CreateRadiusAttr(float(size[0]))
        capsule.CreateHeightAttr(float(np.linalg.norm(end - start)))
        capsule.CreateAxisAttr("Z")
        capsule.CreateDisplayColorAttr([color])
        q = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*(end - start).tolist())).GetQuat()
        quat = np.array([q.GetReal(), *q.GetImaginary()])
    elif kind == "box":
        cuboid(stage, path, 2 * size, color)
    elif kind == "sphere":
        sphere = UsdGeom.Sphere.Define(stage, path)
        sphere.CreateRadiusAttr(float(size[0]))
        sphere.CreateDisplayColorAttr([color])
    else:
        raise ValueError("Unsupported MJCF geometry")
    local.AddTranslateOp().Set(Gf.Vec3d(*pos.tolist()))
    local.AddOrientOp().Set(Gf.Quatf(float(quat[0]), Gf.Vec3f(*quat[1:].tolist())))


def export(base, reference):
    with np.load(base / "states.npz") as st:
        dims = st["dims"]
        n = len(st["mode"])
    if reference:
        data = np.load(base / "target.npy")[18:]
        x = data[:, 162:318].reshape(n, 52, 3)
        q = data[:, 383:].reshape(n, 52, 4)
        obj = data[:, 318:325]
    else:
        with np.load(base / "search/roll.npz") as roll:
            x, q, obj = roll["x"], roll["q"], roll["obj"]
    if len(x) != n:
        raise ValueError("Incomplete recording")
    name = "reference" if reference else "physics"
    output = base / (name + ".usdc")
    stage = Usd.Stage.CreateNew(str(output))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    stage.SetTimeCodesPerSecond(30)
    stage.SetFramesPerSecond(30)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(n - 1)
    nodes = list(ElementTree.parse(base / "body.xml").find(".//worldbody/body").iter("body"))
    UsdGeom.Xform.Define(stage, "/World/Human")
    for j, node in enumerate(nodes):
        path = "/World/Human/Link_%02d" % j
        link = UsdGeom.Xform.Define(stage, path)
        animate(link, x[:, j], q[:, j])
        for i, geom in enumerate(node.findall("geom")):
            color = (0.08, 0.32, 0.59) if j < 14 else (0.19, 0.6, 0.61)
            body_geom(stage, path + "/Geom_%d" % i, geom, color)
    load = UsdGeom.Xform.Define(stage, "/World/Load")
    animate(load, obj[:, :3], obj[:, 3:7])
    cuboid(stage, "/World/Load/Box", dims, (0.87, 0.39, 0.08))
    floor = UsdGeom.Xform.Define(stage, "/World/Ground")
    mid = x[:, 0, :2].mean(0)
    floor.AddTranslateOp().Set(Gf.Vec3d(float(mid[0]), float(mid[1]), -0.015))
    cuboid(stage, "/World/Ground/Surface", np.array([10.0, 10.0, 0.03]), (0.45, 0.48, 0.5))
    with np.load(base / "camera.npz") as c:
        K = c["K"]
        pose = c["world_from_camera"] @ np.diag([1, -1, -1, 1])
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.CreateFocalLengthAttr(float(K[0, 0] * 0.025))
    camera.CreateHorizontalApertureAttr(float(K[0, 2] * 0.05))
    camera.CreateVerticalApertureAttr(float(K[1, 2] * 0.05 * K[0, 0] / K[1, 1]))
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100))
    animate(camera, pose[:, :3, 3], Rotation.from_matrix(pose[:, :3, :3]).as_quat())
    stage.GetRootLayer().customLayerData = {
        "source": name,
        "cameraSettings": {"boundCamera": "/World/Camera"},
    }
    stage.GetRootLayer().Save()
    print(output, n, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--job", type=Path, default=Path.cwd())
    args = parser.parse_args()
    export(args.job.resolve(), args.reference)
