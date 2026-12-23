"""
FastAPI orchestrator — the central TrustFed server.

Responsibilities
----------------
- Client registration & authentication (shared API secret in header).
- Global model broadcast (GET /model/weights).
- Client update reception (POST /model/update).
- Round synchronisation & FedAvg aggregation on deadline.
- Global evaluation after each round.
- Metrics persistence in SQLite via SQLAlchemy.
- REST endpoints for dashboard / monitoring.
"""
from __future__ import annotations

import base64
import datetime
import io
import hmac
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Optional

import torch
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from trustfed.config import DP_CONFIG, FL_CONFIG, SERVER_CONFIG
from trustfed.data.partitioner import FederatedDataPartitioner
from trustfed.evaluation import evaluate
from trustfed.server.aggregator import FedAvgAggregator
from trustfed.server.database import (
    Checkpoint,
    ClientNode,
    ClientUpdate,
    FLSession,
    RoundLog,
    get_db,
    init_db,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# ---------------------------------------------------------------------------
# Application-level state (shared across request handlers)
# ---------------------------------------------------------------------------

class AppState:
    """Mutable server-side state shared across rounds."""

    def __init__(self) -> None:
        self.aggregator = FedAvgAggregator()
        bundle = os.environ.get("TRUSTFED_EVALUATION")
        if bundle:
            evaluation = torch.load(bundle, map_location="cpu", weights_only=True)
            self.validation = torch.utils.data.TensorDataset(*evaluation["validation"])
            self.test_data = torch.utils.data.TensorDataset(*evaluation["test"])
            self.features = evaluation["features"]
            self.shards = []
        else:
            if os.environ.get("TRUSTFED_DEMO_SOURCE"):
                raise RuntimeError("Demo server requires an evaluation bundle")
            self.partitioner = FederatedDataPartitioner()
            self.validation = self.partitioner.validation
            self.test_data = self.partitioner.get_global_test_dataset()
            self.features = list(self.partitioner._df.drop(columns="Class").columns)
            self.shards = self.partitioner.client_data_summary()
        self.failed = False

        self.session_id: Optional[int] = None
        self.session_name: str = "default"
        self.current_round: int = 0
        self.total_rounds: int = FL_CONFIG.num_rounds
        self.round_start_time: Optional[float] = None
        self.latest_checkpoint: Optional[str] = None

        # Pending updates for the current round: {client_id: update_dict}
        self._updates: dict[str, dict] = {}
        self._registered_clients: set[str] = set()
        self.roster = None
        self._dropped_clients: set[str] = set()
        self._lock = threading.Lock()
        self._agg_lock = threading.RLock()

        self.bank_eps = {}
        self.latest_metrics = {}
        self.cumulative_epsilon: float = 0.0

        # How many clients the session was started with (set at session start)
        self.expected_clients: int = 0

    def register_client(self, client_id: str) -> None:
        with self._lock:
            self._registered_clients.add(client_id)
            self._dropped_clients.discard(client_id)

    def add_update(self, client_id: str, update: dict) -> None:
        with self._lock:
            self._updates[client_id] = update

    def get_updates(self) -> list[dict]:
        with self._lock:
            return list(self._updates.values())

    def clear_updates(self) -> None:
        with self._lock:
            self._updates.clear()

    def num_registered(self) -> int:
        with self._lock:
            return len(self._registered_clients)

    def num_dropped(self) -> int:
        with self._lock:
            return len(self._dropped_clients)

    def active_client_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._registered_clients)

    def dropped_client_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._dropped_clients)

    def mark_stragglers_dropped(self, responded_ids: set[str]) -> list[str]:
        """Move active clients that missed the round deadline to dropped set."""
        with self._lock:
            missing = sorted(self._registered_clients - responded_ids)
            for cid in missing:
                self._registered_clients.discard(cid)
                self._dropped_clients.add(cid)
            return missing

    def num_responded(self) -> int:
        with self._lock:
            return len(self._updates)

    def has_quorum(self) -> bool:
        with self._lock:
            total_known = len(self._registered_clients) + len(self._dropped_clients)
            responded = len(self._updates)
        return self.aggregator.has_quorum(responded, max(FL_CONFIG.num_clients, total_known))

    def all_clients_responded(self) -> bool:
        """
        True when at least FL_CONFIG.num_clients - len(self._dropped_clients) clients are registered
        and every active registered client has submitted an update this round.
        """
        with self._lock:
            if self.roster is not None:
                return set(self._updates) == self.roster
            min_required = FL_CONFIG.num_clients - len(self._dropped_clients)
            if len(self._registered_clients) < min_required:
                return False
            return len(self._updates) >= len(self._registered_clients)

    def is_training_active(self) -> bool:
        return (
            self.session_id is not None
            and not self.failed and self.current_round < self.total_rounds
        )


APP_STATE = AppState()


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise DB and global state on startup."""
    init_db()
    logger.info("TrustFed orchestrator started — DB initialised.")
    yield
    logger.info("TrustFed orchestrator shutting down.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="TrustFed Orchestrator",
    description="Privacy-preserving Federated Learning for financial fraud detection.",
    version="2.0.0",
    lifespan=lifespan,
)

def verify_auth(x_api_key: str = Header("")) -> None:
    if not x_api_key or not hmac.compare_digest(x_api_key.encode(), SERVER_CONFIG.api_secret.encode()):
        logger.warning("Security alert: rejected unauthorized API request")
        raise HTTPException(status_code=401, detail="Invalid API key")


def verify_monitor(x_api_key: str = Header("")) -> None:
    key = os.environ.get("TRUSTFED_MONITOR_KEY")
    if not key or not hmac.compare_digest(x_api_key.encode(), key.encode()):
        verify_auth(x_api_key)


class RegisterRequest(BaseModel):
    client_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    name: Optional[str] = None


class UpdateRequest(BaseModel):
    client_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    round_number: int
    state_dict_b64: str          # base64-encoded torch state dict bytes
    n_samples: int = Field(gt=0)
    epsilon_total: float = Field(gt=0, allow_inf_nan=False)
    delta: float = Field(gt=0, lt=1)


class SessionStartRequest(BaseModel):
    name: str = "default"
    num_rounds: Optional[int] = Field(default=None, gt=0)


# ---------------------------------------------------------------------------
# Helper: global evaluation
# ---------------------------------------------------------------------------

def _try_aggregate(db: Session, round_start: float, timed_out: bool = False) -> None:
    """
    Attempt FedAvg aggregation.  Called after each client update and
    also by the straggler-timeout background task.
    """
    with APP_STATE._agg_lock:
        if not APP_STATE.is_training_active():
            return

        updates = APP_STATE.get_updates()
        if not updates or not APP_STATE.has_quorum():
            return  # wait for more clients

        target_round = APP_STATE.current_round + 1
        if timed_out:
            responded_ids = {u["client_id"] for u in updates}
            dropped = APP_STATE.mark_stragglers_dropped(responded_ids)
            if dropped:
                logger.warning(
                    "Client(s) %s missed round %d deadline — marked dropped; continuing with %d active client(s).",
                    dropped, target_round, APP_STATE.num_registered(),
                )
                for cid in dropped:
                    node = db.query(ClientNode).filter_by(client_id=cid).first()
                    if node:
                        node.is_active = False

        # Aggregate
        round_wall_start = APP_STATE.round_start_time or round_start
        APP_STATE.aggregator.aggregate(updates)
        duration = time.time() - round_wall_start

        # Evaluate
        metrics = evaluate(APP_STATE.aggregator.global_model, APP_STATE.validation)
        if target_round == APP_STATE.total_rounds:
            metrics["test"] = evaluate(
                APP_STATE.aggregator.global_model,
                APP_STATE.test_data, metrics["threshold"]
            )
        metrics["strategy"] = FL_CONFIG.strategy
        metrics["features"] = APP_STATE.features
        APP_STATE.latest_metrics = metrics

        ckpt_path = APP_STATE.aggregator.save_checkpoint(metadata=metrics)
        APP_STATE.latest_checkpoint = ckpt_path

        # Persist to DB
        round_log = RoundLog(
            session_id=APP_STATE.session_id,
            round_number=target_round,
            global_loss=metrics["loss"],
            global_accuracy=metrics["accuracy"],
            global_f1=metrics["f1"],
            global_precision=metrics["precision"],
            global_recall=metrics["recall"],
            auc_roc=metrics.get("auc_roc"),
            num_clients_participated=len(updates),
            cumulative_epsilon=APP_STATE.cumulative_epsilon,
            duration_seconds=round(duration, 3),
            checkpoint_path=ckpt_path,
        )
        db.add(round_log)
        db.flush()

        for u in updates:
            db.add(ClientUpdate(
                round_log_id=round_log.id,
                client_id_fk=u["client_id"],
                n_samples=u["n_samples"],
                local_loss=u.get("local_loss"),
                local_accuracy=u.get("local_accuracy"),
                epsilon_spent=u.get("epsilon_spent"),
            ))

        # Update session
        session_obj = db.query(FLSession).filter_by(id=APP_STATE.session_id).first()
        if session_obj:
            session_obj.current_round = target_round
            if target_round >= APP_STATE.total_rounds:
                session_obj.status = "completed"

        db.add(Checkpoint(
            session_id=APP_STATE.session_id,
            round_number=target_round,
            file_path=ckpt_path,
        ))

        db.commit()

        # Advance state
        APP_STATE.current_round = target_round
        APP_STATE.roster = None
        APP_STATE.clear_updates()
        APP_STATE.round_start_time = time.time()

        logger.info(
            "Round %d complete | loss=%.4f acc=%.4f f1=%.4f ε=%.4f",
            target_round, metrics["loss"], metrics["accuracy"],
            metrics["f1"], APP_STATE.cumulative_epsilon,
        )


# ---------------------------------------------------------------------------
# Background straggler watchdog
# ---------------------------------------------------------------------------

def _straggler_watchdog() -> None:
    """
    Background thread: checks every 2 s and forces aggregation (or marks a
    stalled session failed if quorum cannot be met) once the round timeout elapses.
    """
    import time

    from trustfed.server.database import get_engine, get_session_factory
    Session = get_session_factory(get_engine())

    while True:
        time.sleep(2)
        if not APP_STATE.is_training_active():
            continue
        if os.getenv("TRUSTFED_PANEL") and not APP_STATE.num_responded():
            continue  # Operator may be paused between rounds.
        if APP_STATE.round_start_time is None:
            continue
        elapsed = time.time() - APP_STATE.round_start_time
        if elapsed >= FL_CONFIG.round_timeout_seconds:
            responded = APP_STATE.num_responded()
            registered = APP_STATE.num_registered()
            if responded > 0 and APP_STATE.has_quorum():
                logger.warning(
                    "Round timeout (%.1fs elapsed) — aggregating %d/%d clients.",
                    elapsed, responded, registered,
                )
                db = Session()
                try:
                    _try_aggregate(db, APP_STATE.round_start_time, timed_out=True)
                finally:
                    db.close()
            else:
                with APP_STATE._agg_lock, Session() as db:
                    if (APP_STATE.is_training_active() and not APP_STATE.has_quorum()
                            and time.time() - APP_STATE.round_start_time >= FL_CONFIG.round_timeout_seconds):
                        session = db.get(FLSession, APP_STATE.session_id)
                        session.status = "failed"
                        db.commit()
                        APP_STATE.failed = True


threading.Thread(target=_straggler_watchdog, daemon=True).start()


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health_check() -> dict:
    """Liveness probe."""
    return {"status": "ok", "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()}


# -- Session management -----------------------------------------------------

@app.post("/session/start", dependencies=[Depends(verify_auth)])
def start_session(req: SessionStartRequest, db: Session = Depends(get_db)) -> dict:
    """Start a new federated learning session."""
    with APP_STATE._agg_lock:
        num_rounds = req.num_rounds or FL_CONFIG.num_rounds
        if APP_STATE.is_training_active():
            raise HTTPException(409, "Session already running")
        session = FLSession(name=req.name, status="running", total_rounds=num_rounds)
        db.add(session)
        db.commit()
        db.refresh(session)

        APP_STATE.session_id = session.id
        APP_STATE.session_name = req.name
        APP_STATE.current_round = 0
        APP_STATE.roster = None
        APP_STATE.total_rounds = num_rounds
        APP_STATE.failed = False
        APP_STATE.bank_eps = {}
        APP_STATE.latest_metrics = {}
        APP_STATE.cumulative_epsilon = 0.0
        APP_STATE.latest_checkpoint = None
        APP_STATE.clear_updates()
        APP_STATE.round_start_time = time.time()
        with APP_STATE._lock:
            # Restore any previously dropped clients into active pool if they reconnect
            APP_STATE._dropped_clients.clear()

        # Reset global model for this new session (preserve already-registered clients)
        folder = Path(SERVER_CONFIG.checkpoint_dir) / f"session_{session.id}"
        APP_STATE.aggregator = FedAvgAggregator(srv_cfg=replace(SERVER_CONFIG, checkpoint_dir=str(folder)))

        # Set expected clients from config (can be overridden per-session)
        APP_STATE.expected_clients = FL_CONFIG.num_clients

        logger.info("Session %d started: %s (%d rounds)", session.id, req.name, num_rounds)
        return {"session_id": session.id, "name": req.name, "num_rounds": num_rounds}


@app.get("/session/status", dependencies=[Depends(verify_auth)])
def session_status(db: Session = Depends(get_db)) -> dict:
    """Return current session status."""
    if APP_STATE.session_id is None:
        return {
            "status": "no_active_session",
            "num_registered_clients": APP_STATE.num_registered(),
        }
    session = db.query(FLSession).filter_by(id=APP_STATE.session_id).first()
    return {
        "session_id": APP_STATE.session_id,
        "status": session.status if session else "unknown",
        "current_round": APP_STATE.current_round,
        "total_rounds": APP_STATE.total_rounds,
        "num_registered_clients": APP_STATE.num_registered(),
        "num_responded_this_round": APP_STATE.num_responded(),
        "cumulative_epsilon": APP_STATE.cumulative_epsilon,
    }


# -- Client registration ----------------------------------------------------

@app.post("/client/register", dependencies=[Depends(verify_auth)])
def register_client(req: RegisterRequest, db: Session = Depends(get_db)) -> dict:
    """Register a bank node with the orchestrator."""
    existing = db.query(ClientNode).filter_by(client_id=req.client_id).first()
    if existing:
        existing.last_seen = datetime.datetime.now(datetime.timezone.utc)
        existing.is_active = True
        db.commit()
    else:
        node = ClientNode(
            client_id=req.client_id,
            name=req.name or req.client_id,
            last_seen=datetime.datetime.now(datetime.timezone.utc),
        )
        db.add(node)
        db.commit()

    APP_STATE.register_client(req.client_id)
    # Start the round clock the moment the first client registers
    if APP_STATE.round_start_time is None:
        APP_STATE.round_start_time = time.time()
    logger.info("Client registered: %s (total registered: %d)", req.client_id, APP_STATE.num_registered())
    return {"message": "registered", "client_id": req.client_id}


@app.get("/clients", dependencies=[Depends(verify_auth)])
def list_clients(db: Session = Depends(get_db)) -> dict:
    """List all registered clients."""
    nodes = db.query(ClientNode).filter_by(is_active=True).all()
    return {
        "clients": [
            {
                "client_id": n.client_id,
                "name": n.name,
                "last_seen": n.last_seen.isoformat() if n.last_seen else None,
            }
            for n in nodes
        ]
    }


# -- Model distribution -----------------------------------------------------

@app.get("/model/weights", dependencies=[Depends(verify_auth)])
def get_global_weights() -> dict:
    """
    Broadcast current global model weights to clients.
    Returns base64-encoded PyTorch state dict bytes.
    """
    with APP_STATE._agg_lock:
        weights_bytes = APP_STATE.aggregator.get_global_weights_bytes()
        current_round = APP_STATE.current_round
    return {
        "round": current_round,
        "state_dict_b64": base64.b64encode(weights_bytes).decode("utf-8"),
        "is_training_active": APP_STATE.is_training_active(),
    }


# -- Client update reception ------------------------------------------------

@app.post("/session/roster", dependencies=[Depends(verify_auth)])
def set_roster(banks: list[str], step: int):
    with APP_STATE._agg_lock:
        selected = set(banks)
        if (not os.getenv("TRUSTFED_PANEL") or not APP_STATE.is_training_active()
                or step != APP_STATE.current_round + 1 or APP_STATE.num_responded()
                or not 2 <= len(selected) <= 3 or not selected.issubset(APP_STATE.active_client_ids())):
            raise HTTPException(409, "Invalid round roster")
        APP_STATE.roster = selected
        APP_STATE.round_start_time = time.time()
        return {"banks": sorted(selected)}


@app.post("/model/update", dependencies=[Depends(verify_auth)])
def receive_update(
    req: UpdateRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> dict:
    """Validate and store one update per registered bank and round."""
    with APP_STATE._agg_lock:
        if not APP_STATE.is_training_active():
            raise HTTPException(status_code=400, detail="No active training session.")

        if req.round_number != APP_STATE.current_round + 1:
            raise HTTPException(
                status_code=400,
                detail=f"Stale update: expected round {APP_STATE.current_round + 1}, got {req.round_number}",
            )

        if os.getenv("TRUSTFED_PANEL") and req.client_id not in (APP_STATE.roster or set()):
            raise HTTPException(403, "Bank outside round roster")
        if req.client_id not in APP_STATE.active_client_ids():
            raise HTTPException(403, "Register before submitting an update")
        if any(u["client_id"] == req.client_id for u in APP_STATE.get_updates()):
            raise HTTPException(409, "Duplicate update")
        if (req.delta != DP_CONFIG.delta or req.epsilon_total > DP_CONFIG.max_epsilon
                or req.epsilon_total <= APP_STATE.bank_eps.get(req.client_id, 0.)):
            raise HTTPException(422, "Invalid cumulative privacy report")
        try:
            raw = base64.b64decode(req.state_dict_b64, validate=True)
            sd = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            expected = APP_STATE.aggregator.global_model.state_dict()
            if sd.keys() != expected.keys() or any(
                t.shape != expected[k].shape or t.dtype != expected[k].dtype
                or not torch.isfinite(t).all() for k, t in sd.items()
            ):
                raise ValueError
        except Exception as exc:
            raise HTTPException(422, "Invalid model state") from exc
        APP_STATE.bank_eps[req.client_id] = req.epsilon_total
        APP_STATE.cumulative_epsilon = max(APP_STATE.bank_eps.values())
        APP_STATE.add_update(req.client_id, {
            "client_id": req.client_id, "state_dict": sd, "n_samples": req.n_samples,
            "epsilon_spent": req.epsilon_total,
        })

        # Update client last_seen
        node = db.query(ClientNode).filter_by(client_id=req.client_id).first()
        if node:
            node.last_seen = datetime.datetime.now(datetime.timezone.utc)
            db.commit()

        logger.info(
            "Update received from %s (round %d, %d samples, ε=%.4f)",
            req.client_id, req.round_number, req.n_samples,
            req.epsilon_total,
        )

        # Aggregate only when ALL registered clients have responded.
        # This prevents early aggregation that would lock out slower clients.
        if APP_STATE.all_clients_responded():
            logger.info(
                "All %d clients responded — triggering aggregation for round %d.",
                APP_STATE.num_registered(), req.round_number,
            )
            _try_aggregate(db, APP_STATE.round_start_time or time.time())

        return {
            "message": "update received",
            "responded": APP_STATE.num_responded(),
            "registered": APP_STATE.num_registered(),
            "quorum_met": APP_STATE.has_quorum(),
        }


# -- Metrics / monitoring ---------------------------------------------------

@app.get("/metrics/rounds", dependencies=[Depends(verify_monitor)])
def get_round_metrics(db: Session = Depends(get_db)) -> dict:
    """Return per-round metrics for the current session."""
    if APP_STATE.session_id is None:
        return {"rounds": []}
    logs = (
        db.query(RoundLog)
        .filter_by(session_id=APP_STATE.session_id)
        .order_by(RoundLog.round_number)
        .all()
    )
    return {
        "session_id": APP_STATE.session_id,
        "rounds": [
            {
                "round": r.round_number,
                "loss": r.global_loss,
                "accuracy": r.global_accuracy,
                "f1": r.global_f1,
                "precision": r.global_precision,
                "recall": r.global_recall,
                "auc_roc": r.auc_roc,
                "clients": r.num_clients_participated,
                "cumulative_epsilon": r.cumulative_epsilon,
                "duration_s": r.duration_seconds,
                "checkpoint_path": r.checkpoint_path,
            }
            for r in logs
        ],
    }


@app.get("/metrics/summary", dependencies=[Depends(verify_monitor)])
def get_summary(db: Session = Depends(get_db)) -> dict:
    """High-level dashboard summary."""
    status = "idle"
    if APP_STATE.session_id is not None:
        session = db.query(FLSession).filter_by(id=APP_STATE.session_id).first()
        if session and session.status in ("running", "completed", "failed", "idle"):
            status = session.status
        else:
            status = "running" if APP_STATE.is_training_active() else "completed"
    return {
        "session_id": APP_STATE.session_id,
        "session_name": APP_STATE.session_name,
        "strategy": FL_CONFIG.strategy,
        "dataset": os.getenv("TRUSTFED_DEMO_SOURCE", "Configured dataset"),
        "isolated_demo": bool(os.getenv("TRUSTFED_DEMO_SOURCE")),
        "runtime": os.getenv("TRUSTFED_RUNTIME"),
        "status": status,
        "current_round": APP_STATE.current_round,
        "total_rounds": APP_STATE.total_rounds,
        "cumulative_epsilon": APP_STATE.cumulative_epsilon,
        "delta": DP_CONFIG.delta,
        "max_epsilon": DP_CONFIG.max_epsilon,
        "epsilon_by_bank": APP_STATE.bank_eps.copy(),
        "validation": {k:v for k,v in APP_STATE.latest_metrics.items() if k != "test"},
        "test": APP_STATE.latest_metrics.get("test"),
        "mechanism": DP_CONFIG.mechanism,
        "registered_clients": APP_STATE.num_registered(),
        "dropped_clients": APP_STATE.num_dropped(),
        "active_client_ids": APP_STATE.active_client_ids(),
        "dropped_client_ids": APP_STATE.dropped_client_ids(),
        "responded_this_round": APP_STATE.num_responded(),
        "is_training_active": APP_STATE.is_training_active(),
        "latest_checkpoint": APP_STATE.latest_checkpoint,
        "non_iid_partitions": APP_STATE.shards,
    }


@app.get("/metrics/clients", dependencies=[Depends(verify_monitor)])
def get_client_metrics(db: Session = Depends(get_db)) -> dict:
    """Return per-client update history."""
    if APP_STATE.session_id is None:
        return {"clients": []}
    updates = (
        db.query(ClientUpdate)
        .join(RoundLog)
        .filter(RoundLog.session_id == APP_STATE.session_id)
        .all()
    )
    return {
        "clients": [
            {
                "client_id": u.client_id_fk,
                "round": u.round_log.round_number,
                "n_samples": u.n_samples,
                "local_loss": u.local_loss,
                "local_accuracy": u.local_accuracy,
                "epsilon_spent": u.epsilon_spent,
            }
            for u in updates
        ]
    }


@app.get("/metrics/export", dependencies=[Depends(verify_monitor)])
def export_session_report(
    format: str = Query("json", pattern="^(json|csv)$"),
    db: Session = Depends(get_db),
) -> Response:
    """
    Export complete session report (metadata, round metrics, per-client logs,
    checkpoints, and non-IID partition stats) as downloadable JSON or CSV.
    """
    import csv
    import json as json_lib

    summary = get_summary(db)
    rounds = get_round_metrics(db).get("rounds", [])
    client_logs = get_client_metrics(db).get("clients", [])

    if format == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "session_id", "session_name", "status", "round",
            "global_loss", "global_accuracy", "global_f1",
            "global_precision", "global_recall", "auc_roc",
            "clients_participated", "cumulative_epsilon", "duration_s",
            "checkpoint_path",
        ])
        for r in rounds:
            writer.writerow([
                summary.get("session_id"),
                summary.get("session_name"),
                summary.get("status"),
                r.get("round"),
                r.get("loss"),
                r.get("accuracy"),
                r.get("f1"),
                r.get("precision"),
                r.get("recall"),
                r.get("auc_roc"),
                r.get("clients"),
                r.get("cumulative_epsilon"),
                r.get("duration_s"),
                r.get("checkpoint_path"),
            ])
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename=trustfed_session_{summary.get('session_id') or 'latest'}.csv"
            },
        )

    report = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "summary": summary,
        "rounds": rounds,
        "client_updates": client_logs,
    }
    return Response(
        content=json_lib.dumps(report, indent=2),
        media_type="application/json",
        headers={
            "Content-Disposition": f"attachment; filename=trustfed_session_{summary.get('session_id') or 'latest'}.json"
        },
    )
