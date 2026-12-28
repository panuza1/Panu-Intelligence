"""Exercise the actual urllib client over a local HTTP socket, without model weights."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from panu.backend import LocalChat


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))
        ct = 9 if body["model"] == "over-budget" else 3
        payload = {"choices":[{"message":{"content":"FINAL: 8","reasoning_content":"fixture"},
                               "finish_reason":"stop"}],
                   "usage":{"prompt_tokens":12,"completion_tokens":ct}}
        if body["model"] == "missing-usage":
            del payload["usage"]
        data=json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class HTTPTests(unittest.TestCase):
    def test_local_api_contract(self):
        with HTTPServer(("127.0.0.1",0),Handler) as server:
            server.requests=[]
            thread=threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            try:
                url=f"http://127.0.0.1:{server.server_port}/v1"
                r=LocalChat(url,"test","no_think",5).ask("Problem",4,123,.7)
                self.assertEqual(r.text,"FINAL: 8")
                self.assertEqual(r.completion_tokens,3)
                path,body=server.requests[0]
                self.assertEqual(path,"/v1/chat/completions")
                self.assertTrue(body["messages"][0]["content"].endswith("/no_think"))
                self.assertEqual(body["max_tokens"],4)
                self.assertEqual(body["seed"],123)
                with self.assertRaises(RuntimeError):
                    LocalChat(url,"over-budget","default",5).ask("Problem",4,123,.7)
                with self.assertRaises(KeyError):
                    LocalChat(url,"missing-usage","default",5).ask("Problem",4,123,.7)
                with self.assertRaises(ValueError): LocalChat("https://example.com/v1","x","default",5)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
