"""Extract both pairs of collision boxes from a 52-body RePHO MJCF file."""

from itertools import product
from pathlib import Path
from xml.etree import ElementTree
import numpy as np
from scipy.spatial.transform import Rotation


def boxes(xml):
    bodies = list(ElementTree.parse(xml).find(".//worldbody/body").iter("body"))
    corners = []
    for idx, expected in zip((3, 4, 7, 8), ("L_Ankle", "L_Toe", "R_Ankle", "R_Toe")):
        body = bodies[idx]
        geom = body.find("geom[@type='box']")
        if len(bodies) != 52 or body.get("name") != expected or geom is None:
            raise ValueError("Expected a RePHO 52-body MJCF with ankle and toe collision boxes")
        pos = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
        half = np.fromstring(geom.attrib["size"], sep=" ")
        quat = np.fromstring(geom.get("quat", "1 0 0 0"), sep=" ")
        vertices = np.array(list(product((-1, 1), repeat=3))) * half
        corners.append(pos + Rotation.from_quat(np.roll(quat, -1)).apply(vertices))
    return np.stack(corners)


if __name__ == "__main__":
    np.savez("geometry.npz", corners=boxes(Path("body.xml")))
