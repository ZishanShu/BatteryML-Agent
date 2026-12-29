import http.client
import http.server
import json
import os
import sys
import threading
from pathlib import Path

from streamlit.testing.v1 import AppTest

os.chdir(Path(__file__).resolve().parent / "agent")
project = Path("runs/web_projects/np01_local")
project.mkdir(parents=True, exist_ok=True)
out = Path("../evidence")
model = "Qwen2.5-1.5B-Instruct-Q4_K_M"
page = AppTest.from_file(str(Path.cwd() / "batteryml_web/app.py"), default_timeout=150)
for key, value in {
    "project_root": str(project),
    "project_name": project.name,
    "current_step": "run_model",
    "llm_provider_preset": "Custom OpenAI-compatible",
    "llm_base_url": "http://127.0.0.1:18763/v1",
    "llm_api_key": "local-placeholder-for-validator",
    "llm_model": model,
    "last_run_log_path": str(Path("../failed.log").resolve()),
    "last_run_code": int(Path("../failed.exit").read_text()),
    "last_run_status": "failed",
    "last_run_command": Path("../failed.args").read_text().strip(),
}.items():
    page.session_state[key] = value
page.run()
print("Buttons", [b.key for b in page.button])
print("Exceptions", [str(e.value) for e in page.exception])
page.selectbox(key="run_model_select").set_value("xgb").run()
print("Errors", [str(e.value) for e in page.error])
print("Commands", [c.value for c in page.code if "run_batteryml_cli" in c.value])
print(
    "Summary",
    [
        m.value
        for m in page.markdown
        if "Config path" in m.value or "Error summary" in m.value
    ],
)
assert (
    not page.exception
    and "matr_1.yaml" in " ".join(c.value for c in page.code)
    and "--config" in " ".join(m.value for m in page.markdown)
)
assert page.session_state["llm_base_url"] == "http://127.0.0.1:18763/v1"
if len(sys.argv) == 1:
    sys.exit(0)


class Audit(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        body = self.rfile.read(int(self.headers["Content-Length"]))
        assert b"local-placeholder-for-validator" not in body
        assert json.loads(body)["model"] == model
        (out / (button + "_body.json")).open("xb").write(body)
        conn = http.client.HTTPConnection("127.0.0.1", 18764, timeout=85)
        conn.request("POST", self.path, body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        (out / (button + "_response.json")).open("xb").write(data)
        self.send_response(response.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        conn.close()


server = http.server.HTTPServer(("127.0.0.1", 18763), Audit)
threading.Thread(target=server.serve_forever, daemon=True).start()
for button in sys.argv[1:]:
    panel = "debug" if button == "explain_error" else "config"
    page.button(key="run_model_" + button).click().run()
    assert not page.exception
    print("ACTION", button, page.session_state[f"run_model_{panel}_llm_output"])
    raw = page.session_state[f"run_model_{panel}_llm_output_exchange"]
    (out / (button + ".json")).open("x").write(raw + "\n")
    exchange = json.loads(raw)
    assert (
        exchange["messages"]
        == json.loads((out / (button + "_body.json")).read_text())["messages"]
    )
    result = json.loads((out / (button + "_response.json")).read_text())
    print(
        "MATCH",
        exchange["answer"] == result["choices"][0]["message"]["content"].strip(),
        result["usage"],
        result["choices"][0]["finish_reason"],
    )
server.shutdown()
