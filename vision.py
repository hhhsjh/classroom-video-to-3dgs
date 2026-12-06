"""JSON/image chat adapter for DeepSeek and compatible HTTPS endpoints."""

import base64
import json
import os
import time
from pathlib import Path
from urllib import request, error, parse


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class Vision:
    def __init__(self, provider, model=None, base=None, use_dsh=False):
        self.provider = provider
        if provider == "deepseek":
            if base:
                raise ValueError("--base-url is for the compatible provider")
            self.url = "https://api.deepseek.com"
            self.model = model or "deepseek-flash"
            self.key = os.getenv("DEEPSEEK_API_KEY", "")
            if use_dsh and not self.key:
                import yaml

                path = (
                    Path(os.environ.get("DSH_HOME", Path.home() / ".dsh"))
                    / ".credentials.yaml"
                )
                self.key = (
                    yaml.safe_load(path.read_text(encoding="utf-8-sig"))
                    .get("refs", {})
                    .get("DEEPSEEK_API_KEY")
                    or ""
                )
        else:
            self.url = (base or os.getenv("CLASSROOM_BASE_URL", "")).rstrip("/")
            self.model = model or os.getenv("CLASSROOM_MODEL", "")
            self.key = os.getenv("CLASSROOM_API_KEY", "")
            u = parse.urlsplit(self.url)
            if (
                u.scheme != "https"
                or not u.hostname
                or u.username
                or u.password
                or u.query
                or u.fragment
                or not self.model
            ):
                raise ValueError(
                    "Compatible mode needs an HTTPS base URL and a vision model ID"
                )
            if use_dsh:
                raise ValueError(
                    "The dsh credential is scoped to the official DeepSeek endpoint."
                )
        if not self.key.strip():
            raise ValueError(
                "Set the provider's API key locally before running the vision stage."
            )

    def ask(self, prompt, images, receipt):
        parts = [{"type": "text", "text": prompt}]
        for p in images:
            parts.append({"type": "text", "text": p.name})
            data = base64.b64encode(p.read_bytes()).decode("ascii")
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64," + data},
                }
            )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": parts}],
            "response_format": {"type": "json_object"},
        }
        if self.provider == "deepseek":
            payload.update(thinking={"type": "disabled"}, max_tokens=16000)
        req = request.Request(
            self.url + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": "Bearer " + self.key,
                "Content-Type": "application/json",
            },
        )
        for attempt in range(3):
            try:
                with request.build_opener(NoRedirect()).open(req, timeout=240) as res:
                    reply = json.load(res)
                choice = reply["choices"][0]
                if choice.get("finish_reason") not in ("stop", None):
                    raise RuntimeError("Incomplete or refused model response")
                try:
                    value = json.loads(choice["message"]["content"])
                except json.JSONDecodeError:
                    if attempt < 2:
                        continue
                    raise ValueError(
                        "Model repeatedly returned malformed JSON"
                    ) from None
                break
            except error.HTTPError as exc:
                if exc.code in (429, 502, 503, 504) and attempt < 2:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise RuntimeError(
                    f"Model request returned HTTP {exc.code}. Check provider, model, quota and image support."
                ) from None
        receipt.write_text(
            json.dumps(
                {
                    "provider": self.provider,
                    "model": reply.get("model", self.model),
                    "usage": reply.get("usage", {}),
                },
                indent=2,
            )
        )
        return value
