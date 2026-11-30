#!/usr/bin/env python3
"""Stands in for llama-server so the whole run can be tested without a GPU."""

import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if "--version" in sys.argv:
    print("version: fake (build 1, commit abc)")
    raise SystemExit
if "--fail" in sys.argv:
    print("error: failed to allocate buffer")
    raise SystemExit(1)

SPECULATIVE = "--spec-type" in sys.argv
ALIAS = sys.argv[sys.argv.index("--alias") + 1] if "--alias" in sys.argv else "unnamed"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, content_type="application/json"):
        data = body.encode()
        self.send_response(200)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            return self.reply(json.dumps({"data": [{"id": ALIAS}]}))
        self.reply(json.dumps({"status": "ok"}))

    def do_POST(self):
        if "--slow" in sys.argv:
            time.sleep(30)
        payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path == "/tokenize":
            return self.reply(json.dumps({"tokens": [0] * (len(payload["content"]) // 4)}))
        if payload["cache_prompt"] or payload["temperature"] != 0:
            return self.reply("data: " + json.dumps({"error": "unexpected sampling settings"}) + "\n\n")
        timings = {"predicted_per_second": 200.0 if SPECULATIVE else 100.0, "prompt_per_second": 1000.0}
        if SPECULATIVE:
            timings.update(draft_n=10, draft_n_accepted=7)
        chunks = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"reasoning_content": "thinking"}}]},
            {"choices": [{"delta": {"content": "ANSWER: 18"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"completion_tokens": 20, "prompt_tokens": 10}, "timings": timings},
        ]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        self.reply(body, "text/event-stream")


port = int(sys.argv[sys.argv.index("--port") + 1])
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
