import numpy as np, torch, trimesh, shutil
from pathlib import Path


def prepare(suffix):
    root = Path(f"input{suffix}/phone_002_ottoman")
    h = root / "intermimic_vistracker"
    o = root / "ottoman"
    for d in [h, o]:
        d.mkdir(exist_ok=True, parents=True)
    z = np.load(f"target{suffix}.npy")
    shutil.copyfile("body.xml", h / "intermimic_humanoid.xml")
    torch.save(torch.tensor(z), h / "intermimic.pt")
    np.save(h / "penetration.npy", np.zeros(len(z), bool))
    dims = np.load("agent_track.npz")["dims"]
    size = " ".join(str(x) for x in dims)
    mass = 5.0
    i = (np.sum(dims**2) - dims**2) * mass / 12
    trimesh.creation.box(dims).export(str(o / "ottoman.obj"))
    (o / "ottoman.urdf").write_text(f"""<?xml version="1.0"?>
<robot name="ottoman">
<link name="base">
<inertial><mass value="{mass}"/><inertia ixx="{i[0]}" iyy="{i[1]}" izz="{i[2]}" ixy="0" ixz="0" iyz="0"/></inertial>
<visual><geometry><box size="{size}"/></geometry></visual>
<collision><geometry><box size="{size}"/></geometry></collision>
</link></robot>""")


if __name__ == "__main__":
    for suffix in ("", "B", "C", "D"):
        prepare(suffix)
