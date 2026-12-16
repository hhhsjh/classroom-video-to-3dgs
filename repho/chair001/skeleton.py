from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
import xml.etree.ElementTree as ET

nodes = list(ET.parse(here / "body.xml").find(".//worldbody/body").iter("body"))
off = np.stack([np.fromstring(x.get("pos"), sep=" ") for x in nodes])
par = [next((i for i, m in enumerate(nodes) if n in list(m)), -1) for n in nodes]
