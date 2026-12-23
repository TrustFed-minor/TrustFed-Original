"""Local authenticated operator console for the public ULB demo."""
import csv
import hmac
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
from contextlib import asynccontextmanager
from itertools import islice
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from dashboard.control import BANKS
from trustfed.demo import free_port, public_data

key = secrets.token_urlsafe(32)
lock = threading.Lock()
root = None
job = None
total = 20


@asynccontextmanager
async def lifespan(app):
    yield
    if job and job.poll() is None:
        (root / "stop").touch()
        job.wait()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


@app.middleware("http")
async def authorize(request: Request, call_next):
    if request.url.path != "/" and not hmac.compare_digest(
        request.headers.get("authorization", "").encode(), ("Bearer " + key).encode()
    ):
        return JSONResponse({"detail": "Open the private link printed in PowerShell"}, 401)
    response = await call_next(request)
    response.headers.update({"Cache-Control": "no-store", "X-Frame-Options": "DENY",
                             "Referrer-Policy": "no-referrer"})
    return response


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("console.html"))


@app.post("/command/{action}")
def command(action: str, bank: str = "", rounds: int = 20):
    global job, root, total
    with lock:
        busy = job and job.poll() is None
        if action == "start" and not busy and 1 <= rounds <= 100:
            total = rounds
            root = Path(tempfile.mkdtemp(prefix="operator-", dir=Path.cwd()))
            env = dict(os.environ, TRUSTFED_PANEL=str(root), PYTHONUTF8="1")
            job = subprocess.Popen([
                sys.executable, "-m", "trustfed.demo", "--check", "--creditcard",
                "--runtime", "wasm", "--rounds", str(total), "--web-port", str(free_port())
            ], env=env)
        elif busy and action in ("pause", "resume", "stop"):
            if action == "resume":
                (root / "pause").unlink(missing_ok=True)
            else:
                (root / action).touch()
        elif busy and bank in BANKS and action in ("block", "restore"):
            marker = root / bank
            if action == "restore":
                if marker.exists() and marker.read_text() == "Automatic block":
                    raise HTTPException(409, "Restart after investigating this invalid worker")
                marker.unlink(missing_ok=True)
            else:
                marker.touch()
        else:
            raise HTTPException(409, "Command unavailable")
    return {"ok": True}


@app.get("/state")
def state():
    with lock:
        if job is None:
            return {"phase": "Ready", "total": total}
        code = job.poll()
        live = root / "live"
        data = json.loads(live.read_text(encoding="utf8")) if live.exists() else {}
        blocked = [b for b in BANKS if (root / b).exists()]
        phase = data.get("phase", "Preparing data")
        if code is not None:
            phase = "Failed" if code else "Completed" if (root / "reports").exists() else "Stopped"
        elif (root / "stop").exists():
            phase = "Stopping"
        elif (root / "pause").exists() and phase != "Paused":
            phase = "Pausing"
        return dict(data, phase=phase, total=total, busy=code is None, blocked=blocked,
                    paused=(root / "pause").exists(), reports=(root / "reports").exists())


@app.get("/source")
def source(start: int = 0):
    if not 0 <= start < 284807 or not Path("data/creditcard.csv").exists():
        raise HTTPException(409, "Start training to download the verified dataset first")
    with public_data().open(newline="") as stream:
        reader = csv.reader(stream)
        return [next(reader), *islice(reader, start, start + 10)]


@app.get("/report/{fmt}")
def report(fmt: str):
    with lock:
        if not root or not (root / "reports").exists() or fmt not in ("json", "csv"):
            raise HTTPException(404)
        folder = Path((root / "reports").read_text(encoding="utf8"))
        name = "report.json" if fmt == "json" else "rounds.csv"
        return FileResponse(folder / name, filename=name)


if __name__ == "__main__":
    print(f"Private TrustFed console: http://127.0.0.1:8080/#{key}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=8080, access_log=False)
