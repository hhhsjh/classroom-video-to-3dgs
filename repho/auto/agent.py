"""One opt-in request to DeepSeek. No media, user prompts, paths or global locations."""

import hashlib
import json
import os
from pathlib import Path
from urllib import request, error
import numpy as np

ENDPOINT = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"
GAINS = ("swing_pd", "hold_pd", "arm_pd", "finger_pd")
PROMPT = """Tune a 30 Hz humanoid two-handed box carry for physical tracking. Return a flat JSON object of numeric changes only, e.g. {"swing_pd":0.4,"steps":[{"index":0,"lift":0.09}]}. No explanation. Do not repeat unchanged fields. Events are grasp, airborne start, airborne end, release (exclusive ends). Step columns are index, foot (0 left), off, down, travel metres, lift metres, mean ankle confidence. Sample columns are frame, floor clearance of load, horizontal load speed m/s, hip height, left and right ankle confidence. Ignore unreliable observations. Give priority to reliable support and hand tracking while walking under load. PD values are fractions blending reference targets into policy actions. Choose moderate absolute swing_pd [0.05,0.65], hold_pd [0,0.30], arm_pd [0.05,0.60], finger_pd [0.05,0.85]. Only if needed adjust grip_y [-0.85,0.85] (fraction of half depth toward body), grip_z [-0.75,0.75] (fraction of half height), hand_gap [0.008,0.055] m, lean [0.72,1.20] multiplier, grasp or release frames within 8 of initial, or steps (list of objects with index and optional absolute lift [0.045,0.17] m, absolute off/down within 5 frames, never overlap). Use {} when no changes are justified. Numeric observations follow.
"""


def summary(z, p, metrics):
    prev = np.array(p["initial"], float)
    steps = []
    for j, s in enumerate(p["steps"]):
        k, l, h = s["foot"], s["off"], s["down"]
        steps.append(
            [
                j,
                k,
                l,
                h,
                float(np.linalg.norm(s["xy"] - prev[k])),
                s["lift"],
                float(z.visibility[l:h, 27 + k].mean()),
            ]
        )
        prev[k] = s["xy"]
    speed = np.linalg.norm(np.gradient(z.obj[:, :2, 3], axis=0), axis=1) * 30
    rows = np.c_[np.arange(z.n), z.height, speed, z.root[:, 2], z.visibility[:, 27:29]]
    ix = np.unique(np.r_[np.linspace(0, z.n - 1, min(24, z.n)).round().astype(int), p["events"]])
    return dict(
        frames=z.n,
        events=p["events"],
        box_m=z.dims.round(3).tolist(),
        steps=np.round(steps, 3).tolist(),
        samples=rows[ix].round(3).tolist(),
        current={k: p[k] for k in (*GAINS, "grip_y", "grip_z", "hand_gap", "lean")},
        kinematics={k: round(v, 4) for k, v in metrics.items()},
    )


def payload(summary):
    content = PROMPT + json.dumps(summary, separators=(",", ":"), allow_nan=False)
    return json.dumps(
        dict(
            model=MODEL,
            messages=[dict(role="user", content=content)],
            response_format={"type": "json_object"},
            thinking={"type": "disabled"},
            max_tokens=800,
            temperature=0.1,
        ),
        allow_nan=False,
    ).encode("utf8")


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def credential(use_dsh):
    if use_dsh:
        try:
            import yaml
        except ImportError:
            raise ValueError("Install PyYAML for DSH support") from None

        path = Path(os.environ.get("DSH_HOME", Path.home() / ".dsh")) / ".credentials.yaml"
        try:
            key = yaml.safe_load(path.read_text(encoding="utf-8-sig"))["refs"]["DEEPSEEK_API_KEY"]
        except (OSError, KeyError, TypeError, yaml.YAMLError):
            key = None
    else:
        key = os.getenv("DEEPSEEK_API_KEY")
    if (
        not isinstance(key, str)
        or not key.strip()
        or not key.strip().isascii()
        or not key.strip().isprintable()
    ):
        raise ValueError("DeepSeek credential unavailable")
    return key.strip()


def ask(body, use_dsh):
    req = request.Request(
        ENDPOINT,
        data=body,
        method="POST",
        headers={"Authorization": "Bearer " + credential(use_dsh), "Content-Type": "application/json"},
    )
    # No SDK retries or redirects. Never persist the response, request headers or server error text.
    try:
        with request.build_opener(NoRedirect()).open(req, timeout=70) as response:
            result = json.loads(response.read(65536))
    except error.HTTPError as exc:
        raise ValueError(f"DeepSeek HTTP {exc.code}") from None
    except (OSError, ValueError):
        raise ValueError("DeepSeek transport or JSON error") from None
    try:
        choice = result["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError()
        edits = json.loads(choice["message"]["content"])
        usage = {
            k: int(result["usage"][k]) for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        return edits, usage
    except (KeyError, TypeError, ValueError, IndexError):
        raise ValueError("Invalid or incomplete DeepSeek output") from None


def fingerprint(body):
    return hashlib.sha256(body).hexdigest()


def motion_id(z):
    # A replay remains bound to the input observations even if the solver changes.
    digest = hashlib.sha256()
    for a in (z.times, z.source_times, z.dims, z.obj, z.camera, z.uv, z.rel, z.visibility, z.K):
        digest.update(np.rint(a * 1e5).astype("<i8").tobytes())
    return digest.hexdigest()
