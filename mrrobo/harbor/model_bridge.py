"""One fixed upstream per console trial. Credentials never enter Harbor."""

import base64
import io
import json
import secrets
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
from PIL import Image

from . import account_models
from .models import KEYS


def completion(profile, key, body):
    messages = body["messages"]
    tools = body.get("tools") or []
    if profile.provider in ("google", "chatgpt"):
        reply = account_models.complete(profile, messages, tools)
    else:
        # Never forward worker-supplied routing, auth, or provider options.
        payload = {"model": profile.model, "messages": messages}
        if tools:
            payload["tools"] = tools
        response = httpx.post(
            profile.url + "/chat/completions",
            headers={"Authorization": "Bearer " + key} if key else {},
            json=payload,
            trust_env=False,
            timeout=150,
        )
        response.raise_for_status()
        reply = response.json()
    choice = reply["choices"][0]
    msg = choice["message"]
    if msg["role"] != "assistant" or not (msg.get("content") or msg.get("tool_calls")):
        raise ValueError("Model returned no assistant response")
    # Return only public output to the worker. Discard provider metadata.
    message = {"role": "assistant", "content": msg.get("content")}
    if msg.get("tool_calls"):
        message["tool_calls"] = [
            {
                "type": "function",
                "id": c["id"],
                "function": {
                    "name": c["function"]["name"],
                    "arguments": c["function"]["arguments"],
                },
            }
            for c in msg["tool_calls"]
        ]
    return {
        "id": "chatcmpl-" + secrets.token_hex(10),
        "object": "chat.completion",
        "model": "mrrobo",
        "created": int(time.time()),
        "choices": [
            {
                "message": message,
                "index": 0,
                "finish_reason": choice.get("finish_reason") or "stop",
            }
        ],
    }


def probe(profile):
    key = profile.key()
    completion(
        profile, key, {"messages": [{"role": "user", "content": "Reply with OK."}]}
    )
    color = secrets.choice(["red", "blue", "green", "yellow"])
    out = io.BytesIO()
    Image.new("RGB", (128, 128), color).save(out, "PNG")
    url = "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()
    try:
        result = completion(
            profile,
            key,
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Call report with the color of the square. Use one English word.",
                            },
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    }
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "report",
                            "description": "Report the color",
                            "parameters": {
                                "type": "object",
                                "properties": {"color": {"type": "string"}},
                                "required": ["color"],
                            },
                        },
                    }
                ],
            },
        )
        call = result["choices"][0]["message"]["tool_calls"][0]["function"]
        if (
            call["name"] == "report"
            and json.loads(call["arguments"])["color"].lower() == color
        ):
            return "Connected · text, vision and tool call passed"
    except (
        httpx.HTTPError,
        ValueError,
        LookupError,
        TypeError,
        AttributeError,
        OSError,
        TimeoutError,
    ):
        pass
    return "Text connected · vision + tool test failed. Avoid Inspect until it passes."


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        bridge = self.server
        if self.path != bridge.route + "/v1/chat/completions":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "-1"))
            if not 0 < size <= 128 * 1024 * 1024:
                self.send_error(413)
                return
            self.connection.settimeout(30)
            body = json.loads(self.rfile.read(size))
            scope = account_models.current_clients.set(bridge.clients)
            try:
                result = completion(bridge.profile, bridge.key, body)
            finally:
                account_models.current_clients.reset(scope)
            data = json.dumps(result, allow_nan=False).encode()
        except (
            ValueError,
            OSError,
            LookupError,
            TypeError,
            AttributeError,
            subprocess.SubprocessError,
            httpx.HTTPError,
        ) as exc:
            status = (
                exc.response.status_code
                if isinstance(exc, httpx.HTTPStatusError)
                else 400
            )
            bridge.error(
                f"Model request failed · {bridge.profile.name} · HTTP {status} · check M → T"
            )
            self.send_error(status, "Model request failed")
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class Bridge(ThreadingHTTPServer):
    def __init__(self, profile, error):
        profile.validate()
        self.clients = account_models.Clients()
        self.profile = profile
        self.error = error
        self.key = profile.key()
        self.route = "/" + secrets.token_urlsafe(32)
        super().__init__(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server_port}{self.route}/v1"
        threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True).start()

    def configure(self, mode, env, args):
        for name in (
            *KEYS.values(),
            "GOOGLE_API_KEY",
            "OPENAI_API_BASE",
            "OPENAI_BASE_URL",
        ):
            env.pop(name, None)
        if mode in ("inspect-real", "inspect-robots"):
            env["MRROBO_BASE_URL"] = self.url
            return args
        env.update(OPENAI_BASE_URL=self.url, OPENAI_API_KEY="local-only")
        return [*args, "-m", "openai/mrrobo"]

    def close(self):
        self.clients.close()
        self.shutdown()
        self.server_close()
