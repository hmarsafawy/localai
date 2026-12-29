"""Stand-ins for llama-server and what the app runs it with, shared by the
tests in this folder.

`FAKE_SERVER` stands in for llama-server, behaving as the real one did when
tested: `/health` answers 503 while the model loads and 200 once it's ready, and
a load failure logs `E` lines and exits with code 1. It counts a token a word,
at `/tokenize` and in a reply's usage, and refuses a prompt longer than its
context with the real one's error. With `tool_rounds` in its file, it asks for
tools as the real one does: each round is what it says and its calls, and it
goes on to its reply after the last, or when it isn't sent any tools. What each fake does is read
from its "model" file, and it records the arguments and environment it got, and
every request it was sent (`last_request`). The fixtures that run it are in
`conftest.py`."""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import uvicorn

from main import app
from models.downloads import LocalModelOption
from models.hardware import GpuInfo
from models.runtime import RuntimeDevice
from models.servers import ModelServer
from services.inference_proxy import InferenceProxy
from services.llama_runtime import LaunchableRuntime, RuntimeNotFoundError
from services.llama_servers import LlamaServerService
from services.model_downloads import LocalModelNotFoundError, LocalSelection

# The venv's python.exe on Windows is a launcher that runs the real one as a
# child, so stopping it would leave the fake server running.
PYTHON = getattr(sys, "_base_executable", sys.executable)
REPO = "unsloth/Qwen3.8-27B-GGUF"
RUNTIME_ID = "llama-b11960-bin-win-rocm-10.0-x64"


FAKE_SERVER = r'''
import json, os, select, socket, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
def value(flag):
    return args[args.index(flag) + 1] if flag in args else None

model = value("--model")
context = int(value("--ctx-size") or 262144)
with open(model, encoding="utf-8") as file:
    behaviour = json.loads(file.read() or "{}")
with open(model + ".launch.json", "w", encoding="utf-8") as record:
    json.dump({"args": args, "env": dict(os.environ), "cwd": os.getcwd()}, record)

print("0.00.000.001 I srv  llama_server: initializing ...", flush=True)
if "fail" in behaviour:
    print("0.00.000.002 E llama_model_load: error loading model: " + behaviour["fail"], flush=True)
    print("0.00.000.003 E srv  llama_server: exiting due to model loading error", flush=True)
    sys.exit(1)
started = time.monotonic()

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *ignored):
        pass

    def send(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def event(self, chunk):
        chunk["object"] = "chat.completion.chunk"
        self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
        self.wfile.flush()

    def do_GET(self):
        loading = behaviour.get("hang") or time.monotonic() - started < behaviour.get("load_seconds", 0.1)
        if self.path == "/health":
            if loading:
                self.send(503, {"error": {"message": "Loading model", "code": 503}})
            else:
                self.send(200, {"status": "ok"})
        elif self.path == "/props":
            self.send(200, {
                "default_generation_settings": {"n_ctx": context},
                "total_slots": 4,
                "modalities": {"vision": "--mmproj" in args},
                "build_info": "b11960-fake",
                **({"chat_template_caps": {"supports_tools": True, "supports_tool_calls": True}} if "tool_rounds" in behaviour else {}),
            })
        elif self.path == "/slots":
            # Mid-reply for as long as the test keeps this file.
            self.send(200, [{"id": 0, "is_processing": os.path.exists(model + ".replying")}])
        else:
            self.send(404, {})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        with open(model + ".requests.jsonl", "a", encoding="utf-8") as record:
            record.write(json.dumps({"path": self.path, "headers": dict(self.headers), "body": body.decode()}) + "\n")
        if self.path in ("/apply-template", "/tokenize") and not behaviour.get("no_counting"):
            request = json.loads(body)
            if self.path == "/apply-template":
                # No template: the messages' text, so that a token a word
                # counts a prompt as the reply's usage does.
                return self.send(200, {"prompt": " ".join(m["content"] for m in request["messages"])})
            return self.send(200, {"tokens": list(range(len(request["content"].split())))})
        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            return self.send(404, {"error": {"code": 404, "message": "File Not Found", "type": "not_found_error"}})
        if "reply_error" in behaviour:
            return self.send(400, {"error": {"code": 400, "message": behaviour["reply_error"], "type": "exceed_context_size_error"}})
        if "raw_reply" in behaviour:
            data = behaviour["raw_reply"].encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        if behaviour.get("cut_reply"):
            # As if it died partway through sending the reply.
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "1000")
            self.end_headers()
            return self.wfile.write(b'{"choices": [')
        request = json.loads(body)
        words = behaviour.get("reply", "Hello from the fake").split()
        calls = []
        if request.get("tools"):
            # How many rounds this turn has had: the calls since the user's message.
            had = 0
            for m in request["messages"]:
                had = 0 if m["role"] == "user" else had + ("tool_calls" in m)
            if any(request.get(name) for name in ("grammar", "json_schema", "response_format")):
                return self.send(400, {"error": {"code": 400, "message": "Cannot use custom grammar constraints with tools."}})
            if had and "error_after_tools" in behaviour:
                return self.send(400, {"error": {"code": 400, "message": behaviour["error_after_tools"]}})
            rounds = behaviour.get("tool_rounds", [])
            if had < len(rounds):
                words = rounds[had]["say"].split()
                calls = [
                    {"type": "function", "id": "call-%d-%d" % (had, i), "function": {"name": name, "arguments": arguments}}
                    for i, (name, arguments) in enumerate(rounds[had]["calls"])
                ]
        thoughts = behaviour.get("reasoning", "").split()
        finish_reason = behaviour.get("finish_reason", "tool_calls" if calls else "stop")
        # A token a word, for counts that are easy to check.
        prompt = request.get("prompt") or " ".join(m["content"] for m in request.get("messages", []))
        usage = {"prompt_tokens": len(prompt.split()), "completion_tokens": len(thoughts) + len(words)}
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        if usage["prompt_tokens"] > context:
            message = "request (%d tokens) exceeds the available context size (%d tokens), try increasing it"
            return self.send(400, {"error": {
                "code": 400,
                "message": message % (usage["prompt_tokens"], context),
                "type": "exceed_context_size_error",
                "n_prompt_tokens": usage["prompt_tokens"],
                "n_ctx": context,
            }})
        if not request.get("stream"):
            time.sleep(behaviour.get("word_seconds", 0) * len(words))
            if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                # The client has gone, which the real one checks for as it writes.
                return open(model + ".cancelled", "w").close()
            message = {"role": "assistant", "content": " ".join(words)}
            if thoughts:
                message["reasoning_content"] = " ".join(thoughts)
            if calls:
                message["tool_calls"] = calls
            choice = {"index": 0, "finish_reason": finish_reason, "message": message}
            return self.send(200, {"object": "chat.completion", "choices": [choice], "usage": usage})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        # As the real one streams: a word a chunk, the thinking first, then a
        # chunk with the finish_reason and timings, and usage only if asked for.
        deltas = [{"reasoning_content": word + " "} for word in thoughts] + [{"content": word + " "} for word in words]
        for i, call in enumerate(calls):
            # The name first, then the arguments in two pieces.
            text = call["function"]["arguments"]
            deltas.append({"tool_calls": [{**call, "index": i, "function": {**call["function"], "arguments": ""}}]})
            deltas += [{"tool_calls": [{"index": i, "function": {"arguments": part}}]} for part in (text[:3], text[3:])]
        # As if one token of the prompt was in its cache.
        cached = min(1, usage["prompt_tokens"])
        timings = {"cache_n": cached, "prompt_n": usage["prompt_tokens"] - cached, "predicted_n": len(deltas)}
        try:
            time.sleep(behaviour.get("think_seconds", 0))
            for delta in deltas:
                self.event({"choices": [{"index": 0, "finish_reason": None, "delta": delta}]})
                time.sleep(behaviour.get("word_seconds", 0))
            self.event({"choices": [{"index": 0, "finish_reason": finish_reason, "delta": {}}], "timings": timings})
            if (request.get("stream_options") or {}).get("include_usage"):
                self.event({"choices": [], "usage": usage, "timings": timings})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except OSError:
            # The client went away, which is how llama-server knows to stop generating.
            open(model + ".cancelled", "w").close()

time.sleep(behaviour.get("listen_after", 0))
server = ThreadingHTTPServer((value("--host"), int(value("--port"))), Handler)
if behaviour.get("crashes"):
    def crash():
        # When the test says, by creating this file.
        while not os.path.exists(model + ".crash"):
            time.sleep(0.02)
        if behaviour.get("crash_message"):
            print("0.00.010.000 E " + behaviour["crash_message"], flush=True)
        os._exit(3)
    threading.Thread(target=crash, daemon=True).start()
print("0.00.000.004 I srv  server_on_li: listening on http://%s:%s" % (value("--host"), value("--port")), flush=True)
server.serve_forever()
'''


class FakeRuntimes:
    def __init__(self, runtime: LaunchableRuntime) -> None:
        self.runtime = runtime
        self.checks: list = []
        # What `--list-devices` says now. None: it couldn't be asked.
        self.devices: tuple[list[RuntimeDevice], dict[str, int]] | None = None

    def add_busy_check(self, check) -> None:
        self.checks.append(check)

    def launchable(self, runtime_id: str | None = None) -> LaunchableRuntime:
        if runtime_id not in (None, self.runtime.id):
            raise RuntimeNotFoundError(f"No installed runtime called {runtime_id}")
        return self.runtime

    def current_devices(self, runtime: LaunchableRuntime) -> tuple[list[RuntimeDevice], dict[str, int]] | None:
        return self.devices


class FakeHardware:
    def __init__(self) -> None:
        self.gpus: list[GpuInfo] = []
        self.memory: tuple[int, int] | None = None
        self.memory_asked: list[tuple[int, str]] = []

    def get_hardware(self) -> SimpleNamespace:
        return SimpleNamespace(gpus=self.gpus)

    def process_gpu_memory(self, pid: int, gpu_name: str) -> tuple[int, int] | None:
        self.memory_asked.append((pid, gpu_name))
        return self.memory


class FakeFitParams:
    """Stands in for llama-fit-params. `gate` holds a launch in its planning."""

    def __init__(self) -> None:
        self.answer: str | None = None
        self.calls: list[list[str]] = []
        self.called = threading.Event()
        self.gate: threading.Event | None = None

    def __call__(self, runtime: LaunchableRuntime, arguments: list[str]) -> str | None:
        self.calls.append(arguments)
        self.called.set()
        if self.gate is not None:
            self.gate.wait(10)
        return self.answer


class FakeLibrary:
    """Downloaded models as files whose content tells the fake server what to do."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.selections: dict[str, LocalSelection] = {}
        self.checks: list = []
        self.error: Exception | None = None

    def add_busy_check(self, check) -> None:
        self.checks.append(check)

    def add(self, repo_id: str = REPO, quantization: str = "Q4_K_M", vision: bool = False, **behaviour) -> Path:
        folder = self.folder / repo_id.replace("/", "--")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"model-{quantization}.gguf"
        path.write_text(json.dumps(behaviour), encoding="utf-8")
        encoder = None
        if vision:
            (folder / "mmproj-F16.gguf").write_bytes(b"mmproj")
            encoder = LocalModelOption(id="F16", label="F16", status="complete", path=str(folder / "mmproj-F16.gguf"))
        selection = LocalSelection(
            repo_id=repo_id,
            model=LocalModelOption(id=quantization, label=quantization, status="complete", path=str(path)),
            vision=encoder,
        )
        # The last one added is what `auto` runs. The others are there by name.
        self.selections[repo_id] = self.selections[f"{repo_id}:{quantization}"] = selection
        return path

    def local_selection(self, repo_id: str, quantization: str = "auto", vision_encoder: str = "auto") -> LocalSelection:
        if self.error is not None:
            raise self.error
        selection = self.selections.get(f"{repo_id}:{quantization}") or self.selections.get(repo_id)
        if selection is None:
            raise LocalModelNotFoundError(f"{repo_id} isn't in the library")
        if vision_encoder == "none":
            return LocalSelection(repo_id=selection.repo_id, model=selection.model, vision=None)
        return selection


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait_until_settled(service: LlamaServerService, server: ModelServer, timeout: float = 20) -> ModelServer:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = service.get(server.id)
        if current.status not in ("starting", "stopping"):
            return current
        time.sleep(0.02)
    raise AssertionError(f"server didn't settle: {service.get(server.id)}")


def running(service: LlamaServerService, **launch) -> ModelServer:
    server = wait_until_settled(service, service.launch(launch.pop("repo_id", REPO), **launch))
    assert server.status == "ready", server.error
    return server


def local_proxy() -> InferenceProxy:
    """Without keep-alive: each test request runs in an event loop of its own,
    and a connection can't be used from another."""
    return InferenceProxy(httpx.AsyncClient(trust_env=False, limits=httpx.Limits(max_keepalive_connections=0)))


@contextmanager
def app_served() -> Iterator[str]:
    """The app at a real address, for tests of a client that leaves: only a
    real server sees it go. Yields the app's URL."""
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off", log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)


def last_request(model_path: Path) -> dict:
    lines = Path(f"{model_path}.requests.jsonl").read_text(encoding="utf-8").splitlines()
    return json.loads(lines[-1])
