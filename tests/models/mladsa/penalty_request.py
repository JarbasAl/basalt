"""mladsa under penalties: nemotronh's penalty_request.py over a tiny pack, and the server over a pack whose own sampling
default is repetition_penalty 1.05 (Xing4.1's), which answers a request that names no sampling field.

    python3 penalty_request.py BUILD/penalty_window BUILD/bin/basalt
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "convert"))
try:
    import mladsa_tiny_gguf
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

TEMPLATE = "{% for m in messages %}<_user>{{ m.content }}{% endfor %}{% if add_generation_prompt %}<_bot>{% endif %}"


def serve(basalt: str, pack: Path, env: dict, log: Path) -> int:
    for port in range(18700, 19000):   # the first free one
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                break
            except OSError:
                continue
    url = f"http://127.0.0.1:{port}"
    with log.open("w") as out:
        server = subprocess.Popen([sys.executable, "-m", "serve.server", "--model", str(pack), "--engine-bin", basalt,
                                   "--host", "127.0.0.1", "--port", str(port)], cwd=ROOT, env=env, stdout=out, stderr=out)
        try:
            body = json.dumps({"messages": [{"role": "user", "content": "a b a b"}], "max_tokens": 8}).encode()
            request = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
            for _ in range(240):
                try:
                    with urllib.request.urlopen(request, timeout=120) as reply:
                        tokens = json.load(reply)["usage"]["completion_tokens"]
                    print(f"a request with no sampling fields: {tokens} tokens ok")
                    return 0 if tokens > 0 else 1
                except urllib.error.HTTPError as e:
                    if e.code != 503:
                        print(f"a request with no sampling fields: FAIL, HTTP {e.code} {e.read()[:300]!r}")
                        return 1
                except (urllib.error.URLError, ConnectionError):
                    if server.poll() is not None:
                        break
                time.sleep(0.5)
            print(f"a request with no sampling fields: FAIL, no server\n{log.read_text()[-1500:]}")
            return 1
        finally:
            server.terminate()
            try:
                server.wait(60)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def main() -> int:
    window_bin, basalt = sys.argv[1], str(Path(sys.argv[2]).resolve())
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/tools:{ROOT}/tools/convert", PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory() as d:
        template = Path(d, "t.jinja")
        template.write_text(TEMPLATE)
        gguf, pack = Path(d, "m.gguf"), Path(d, "m.basalt")
        mladsa_tiny_gguf.build(gguf, template=template, penalty_repeat=1.05)
        subprocess.run([sys.executable, str(ROOT / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        status = subprocess.run([sys.executable, str(ROOT / "tests/models/nemotronh/penalty_request.py"), window_bin,
                                 str(pack)], env=env).returncode
        if status == 77:
            return 77
        status |= serve(basalt, pack, env, Path(d, "server.log"))
    print("FAILED" if status else "PASSED")
    return status


if __name__ == "__main__":
    sys.exit(main())
