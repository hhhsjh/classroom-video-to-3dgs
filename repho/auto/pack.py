"""Create motion tensors and a rigid object asset from an audited job."""

import json
import shutil
from pathlib import Path
import numpy as np


def prepare(folder):
    import torch

    folder = Path(folder)
    root = folder / "input" / "phone_auto_object"
    h = root / "intermimic_vistracker"
    o = root / "object"
    z = np.load(folder / "target.npy")
    with np.load(folder / "states.npz") as st:
        dims = st["dims"]
        if z.shape != (len(st["mode"]) + 18, 591) or not np.isfinite(z).all():
            raise ValueError("Motion does not match the contact plan")
    mass = float(json.loads((folder / "physical.json").read_text())["mass_kg"])
    if not 0.01 <= mass <= 200 or dims.shape != (3,) or not np.all((dims > 0) & (dims < 4)):
        raise ValueError("Invalid box")
    for directory in (h, o):
        directory.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(folder / "body.xml", h / "intermimic_humanoid.xml")
    torch.save(torch.from_numpy(z.astype("f4")), h / "intermimic.pt")
    # Upstream reset mask. No frames are manually excluded.
    np.save(h / "penetration.npy", np.zeros(len(z), bool))
    # Eight vertices and twelve outward-facing triangles, in the same frame as the URDF.
    signs = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ]
    )
    faces = [(1, 4, 3, 2), (5, 6, 7, 8), (1, 2, 6, 5), (2, 3, 7, 6), (3, 4, 8, 7), (4, 1, 5, 8)]
    with (o / "object.obj").open("w", encoding="ascii") as dst:
        for point in signs * (dims / 2):
            print("v", *point, file=dst)
        for a, b, c, d in faces:
            print("f", a, b, c, file=dst)
            print("f", a, c, d, file=dst)
    size = " ".join(map(str, dims))
    inertia = (np.sum(dims**2) - dims**2) * mass / 12
    (o / "object.urdf").write_text(f"""<?xml version="1.0"?>
<robot name="object">
<link name="base">
<inertial><mass value="{mass}"/><inertia ixx="{inertia[0]}" iyy="{inertia[1]}" izz="{inertia[2]}" ixy="0" ixz="0" iyz="0"/></inertial>
<visual><geometry><box size="{size}"/></geometry></visual>
<collision><geometry><box size="{size}"/></geometry></collision>
</link></robot>
""")
    print("Prepared", root, z.shape)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("job", nargs="?", type=Path, default=Path.cwd())
    prepare(parser.parse_args().job)
