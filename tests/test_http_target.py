import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from evalgate.targets import make_target


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        out = {"data": {"reply": f"echo: {body['message']}"},
               "sources": [{"doc_id": "refunds", "chunk_id": "refunds#2", "text": "30 days", "score": 0.9}]}
        payload = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *a):
        pass


def test_http_target_maps_answer_and_sources():
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        t = make_target({"type": "http", "url": f"http://127.0.0.1:{srv.server_port}/chat",
                         "request_template": {"message": "{question}"}, "answer_path": "data.reply", "contexts_path": "sources"})
        r = t.answer('Is "this" ok?')
        assert r.answer == 'echo: Is "this" ok?'
        assert r.contexts[0].doc_id == "refunds" and r.latency_ms > 0
    finally:
        srv.shutdown()
