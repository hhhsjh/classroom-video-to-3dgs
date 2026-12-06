"""Regressions for metric scale, alternative credentials and Gaussian exports."""

import base64
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from metric import fit_floor
from pipeline import measurements
from train_worker import check_ply
from vision import Vision


class Contracts(unittest.TestCase):
    def test_floor_rejects_one_view_and_selects_horizontal(self):
        gen = np.random.default_rng(9)
        pts = gen.normal(size=(100, 3))
        pts[:, 2] = 0.5 + gen.normal(0, 0.001, 100)
        with self.assertRaises(ValueError):
            fit_floor([("a", pts)], np.array([0, 0, 1]), 0.01)
        normal, origin, n, support = fit_floor(
            [("a", pts[:50]), ("b", pts[50:])], np.array([0, 0, 1]), 0.01
        )
        self.assertGreater(normal[2], 0.999)
        self.assertAlmostEqual(origin[2], 0.5, places=2)
        self.assertEqual(n, 100)
        self.assertEqual(len(support), 2)

    def test_measurements_and_truncated_point_cloud(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.json"
            p.write_text('{"desk_height_m":0.76}')
            self.assertEqual(measurements(p)["desk_height_m"], 0.76)
            for bad in [
                '{"chair_height_m":0.83}',
                '{"desk_height_m":true}',
                '{"floor_tile_m":NaN}',
            ]:
                p.write_text(bad)
                with self.assertRaises(ValueError):
                    measurements(p)
            props = "x y z opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3 f_dc_0 f_dc_1 f_dc_2".split()
            header = "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
            header += (
                "".join("property float " + name + "\n" for name in props)
                + "end_header\n"
            )
            p.write_bytes(header.encode())
            with self.assertRaises(ValueError):
                check_ply(p)
            p.write_bytes(header.encode() + struct.pack("<14f", *range(14)))
            self.assertEqual(check_ply(p), 1)

    def test_compatible_image_payload_without_deepseek_fields(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"CLASSROOM_API_KEY": "unit-test-placeholder"}),
        ):
            client = Vision("compatible", "vision-model", "https://example.invalid/v1")
            p = Path(tmp) / "input.jpg"
            p.write_bytes(b"fixture")
            receipt = Path(tmp) / "receipt.json"
            with patch("vision.request.build_opener") as opener:
                opener.return_value.open.return_value = io.BytesIO(
                    json.dumps(
                        {
                            "choices": [
                                {
                                    "message": {"content": '{"ok":true}'},
                                    "finish_reason": "stop",
                                }
                            ]
                        }
                    ).encode()
                )
                self.assertTrue(client.ask("JSON", [p], receipt)["ok"])
                req = opener.return_value.open.call_args.args[0]
                self.assertEqual(
                    req.full_url, "https://example.invalid/v1/chat/completions"
                )
                data = json.loads(req.data)
                self.assertNotIn("thinking", data)
                self.assertIn(
                    base64.b64encode(b"fixture").decode(), str(data["messages"])
                )
                self.assertNotIn("unit-test-placeholder", receipt.read_text())
            with self.assertRaises(ValueError):
                Vision("compatible", "m", "https://example.invalid", use_dsh=True)
