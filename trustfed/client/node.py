"""
Client Node Engine — independent bank node worker.

Each invocation of this module represents one isolated financial institution
that:
  1. Registers with the TrustFed orchestrator.
  2. Fetches the current global model.
  3. Trains on its private (non-IID) local shard.
  4. Applies Local Differential Privacy (gradient clipping + calibrated noise).
  5. Uploads only the privacy-protected parameter update.
  6. Repeats for each federated round until training completes.
"""
from __future__ import annotations

import base64
import io
import logging
import os
import time
from typing import Optional

import requests
import torch

from trustfed.config import FL_CONFIG, SERVER_CONFIG
from trustfed.data.partitioner import FederatedDataPartitioner
from trustfed.models.fraud_net import FraudNet, build_model
from trustfed.privacy.dp_engine import BudgetExceeded, DPEngine
from trustfed.prototype import fit_prototype
from trustfed.training import train_local

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s — %(message)s",
)


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _headers() -> dict[str, str]:
    return {"X-API-Key": SERVER_CONFIG.api_secret}


def _server_url(path: str) -> str:
    return f"http://{SERVER_CONFIG.host}:{SERVER_CONFIG.port}{path}"


# ---------------------------------------------------------------------------
# Client Node
# ---------------------------------------------------------------------------

class ClientNode:
    """
    TrustFed bank node — trains locally and uploads DP-protected updates.

    Parameters
    ----------
    client_id  : Unique identifier (e.g., "bank_A").
    client_idx : Integer index used to slice the federated data partition.
    name       : Human-readable institution name.
    """

    def __init__(
        self,
        client_id: str,
        client_idx: int,
        name: Optional[str] = None,
    ) -> None:
        if not 0 <= client_idx < FL_CONFIG.num_clients:
            raise ValueError("Invalid bank shard index")
        self.client_id = client_id
        self.client_idx = client_idx
        self.name = name or client_id

        # Local model (cloned per round from global weights)
        self.model: FraudNet = build_model()

        # DP engine with per-client budget tracker
        self.dp_engine = DPEngine(ledger=os.getenv("DP_LEDGER", "privacy.sqlite"), shard=client_idx)

        # Data partitioner (each client loads its own shard)
        partitioner = FederatedDataPartitioner()
        self.train_ds, self.val_ds = partitioner.get_client_datasets(client_idx)
        self.train_loader = partitioner.get_dataloader(
            self.train_ds,
            batch_size=FL_CONFIG.batch_size,
            use_weighted_sampler=False,
            shuffle=True,
        )

        logger.info(
            "[%s] Loaded %d train / %d val samples (fraud ratio: %.2f%%)",
            self.client_id,
            len(self.train_ds),
            len(self.val_ds),
            self.train_ds.class_counts().get(1, 0) / max(len(self.train_ds), 1) * 100,
        )

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self) -> None:
        """Register this node with the orchestrator (retries on failure)."""
        for attempt in range(5):
            try:
                resp = requests.post(
                    _server_url("/client/register"),
                    json={"client_id": self.client_id, "name": self.name},
                    headers=_headers(),
                    timeout=10,
                )
                resp.raise_for_status()
                logger.info("[%s] Registered with orchestrator.", self.client_id)
                return
            except Exception as exc:
                logger.warning(
                    "[%s] Registration attempt %d failed: %s", self.client_id, attempt + 1, exc
                )
                time.sleep(3)
        raise RuntimeError(f"[{self.client_id}] Could not register after 5 attempts.")

    # ------------------------------------------------------------------
    # Fetch global weights
    # ------------------------------------------------------------------

    def fetch_global_weights(self) -> dict:
        """Download the current global model weights from the orchestrator."""
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                resp = requests.get(
                    _server_url("/model/weights"),
                    headers=_headers(),
                    timeout=30,
                )
                resp.raise_for_status()
                payload = resp.json()
                raw = base64.b64decode(payload["state_dict_b64"])
                buf = io.BytesIO(raw)
                state_dict = torch.load(buf, map_location="cpu", weights_only=True)
                self.model.load_state_dict(state_dict)
                logger.info(
                    "[%s] Fetched global weights for round %d.",
                    self.client_id, payload.get("round", "?")
                )
                return payload
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "[%s] Fetch global weights attempt %d failed: %s",
                    self.client_id, attempt + 1, exc,
                )
                time.sleep(2)
        raise RuntimeError(f"[{self.client_id}] Failed to fetch weights: {last_exc}")

    # ------------------------------------------------------------------
    # Upload update
    def _upload_update(
        self,
        round_number: int,
    ) -> bool:
        """
        Serialise local model and POST it to the orchestrator.
        Returns True if accepted, False if stale / rejected.
        """
        weights_bytes = self.model.get_state_bytes()
        state_dict_b64 = base64.b64encode(weights_bytes).decode("utf-8")

        payload = {
            "client_id": self.client_id,
            "round_number": round_number,
            "state_dict_b64": state_dict_b64,
            "n_samples": len(self.train_ds),
            "epsilon_total": self.dp_engine.total,
            "delta": self.dp_engine.cfg.delta,
        }
        try:
            resp = requests.post(
                _server_url("/model/update"),
                json=payload,
                headers=_headers(),
                timeout=60,
            )
            resp.raise_for_status()
            result = resp.json()
            logger.info(
                "[%s] Update uploaded for round %d — %d/%d clients responded.",
                self.client_id,
                round_number,
                result.get("responded", "?"),
                result.get("registered", "?"),
            )
            return True
        except requests.HTTPError as err:
            err_resp = err.response
            if err_resp is not None and err_resp.status_code == 400 and "Stale update" in err_resp.text:
                logger.warning(
                    "[%s] Update for round %d was rejected by server as stale.",
                    self.client_id, round_number,
                )
                return False
            raise

    # ------------------------------------------------------------------
    # Round participation
    # ------------------------------------------------------------------

    def participate_in_round(self, round_number: int) -> bool:
        """
        Execute one full federated round:
        fetch → train → DP → upload.
        """
        logger.info("[%s] === Round %d start ===", self.client_id, round_number)

        # 1. Fetch global weights
        payload = self.fetch_global_weights()
        if payload["round"] != round_number - 1:
            return False
        if FL_CONFIG.strategy == "prototype":
            fit_prototype(self.model, self.train_ds, self.dp_engine)
        else:
            train_local(self.model, self.train_loader, FL_CONFIG.local_epochs,
                        self.dp_engine, FL_CONFIG.prox_mu)
        return self._upload_update(round_number)

    # ------------------------------------------------------------------
    # Full training loop
    # ------------------------------------------------------------------

    def run(
        self,
        num_rounds: Optional[int] = None,
        drop_after_round: Optional[int] = None,
    ) -> None:
        """
        Register and participate in all federated rounds.
        Polls session status to know when rounds advance.
        """
        self.register()
        num_rounds = num_rounds or FL_CONFIG.num_rounds
        last_round_participated = 0

        logger.info("[%s] Starting FL participation (%d rounds).", self.client_id, num_rounds)

        registered_session_id: Optional[int] = None
        target_round = 1
        while target_round <= num_rounds:
            # ----------------------------------------------------------------
            # Wait until the server has advanced to current_round == target_round - 1
            # i.e. it's ready to receive updates for target_round
            # ----------------------------------------------------------------
            while True:
                try:
                    resp = requests.get(
                        _server_url("/session/status"),
                        headers=_headers(),
                        timeout=10,
                    )
                    resp.raise_for_status()
                    status = resp.json()
                    srv_round = status.get("current_round", 0)
                    srv_status = status.get("status", "unknown")
                    srv_session_id = status.get("session_id")
                    srv_reg_count = status.get("num_registered_clients", 0)

                    # Re-register automatically if server restarted or a new session started
                    if srv_reg_count == 0 or (
                        srv_session_id is not None and srv_session_id != registered_session_id
                    ):
                        if (
                            registered_session_id is not None
                            and srv_session_id is not None
                            and srv_session_id != registered_session_id
                        ):
                            logger.info(
                                "[%s] New session %s detected — resetting round state.",
                                self.client_id, srv_session_id,
                            )
                            target_round = 1
                            last_round_participated = 0

                        self.register()
                        if srv_session_id is not None:
                            registered_session_id = srv_session_id

                    if srv_status == "failed":
                        raise SystemExit("Session failed to reach quorum")
                    if srv_status == "completed":
                        if last_round_participated > 0:
                            logger.info("[%s] Session completed by server.", self.client_id)
                            return
                        logger.info("[%s] Previous session completed; waiting for new session…", self.client_id)
                        time.sleep(3)
                        continue

                    if srv_status in ("no_active_session", "unknown"):
                        logger.info("[%s] Waiting for session to start…", self.client_id)
                        time.sleep(3)
                        continue

                    # Server hasn't reached the round before our target yet — wait
                    if srv_round < target_round - 1:
                        time.sleep(1.5)
                        continue

                    # Server has already moved PAST our target (we were slow).
                    # Skip ahead so we don't send a stale update.
                    if srv_round >= target_round:
                        skipped = srv_round - target_round + 1
                        logger.warning(
                            "[%s] Server already at round %d; skipping %d round(s).",
                            self.client_id, srv_round, skipped,
                        )
                        target_round = srv_round + 1
                        if target_round > num_rounds:
                            logger.info("[%s] No more rounds to participate in.", self.client_id)
                            return
                        continue

                    # srv_round == target_round - 1 → we're right on time
                    break

                except Exception as exc:
                    logger.warning("[%s] Status poll error: %s", self.client_id, exc)
                    time.sleep(3)

            if target_round > num_rounds:
                break

            try:
                success = self.participate_in_round(target_round)
            except BudgetExceeded as exc:
                logger.warning("[%s] Stopping before training: %s", self.client_id, exc)
                break
            if success:
                last_round_participated = target_round

            if drop_after_round is not None and last_round_participated >= drop_after_round:
                logger.warning(
                    "[%s] Simulating node dropout after round %d (--drop-after-round=%d).",
                    self.client_id, last_round_participated, drop_after_round,
                )
                return

            target_round += 1

            # Small pause before polling for next round
            time.sleep(0.5)

        logger.info(
            "[%s] Training complete. Participated in %d rounds. Final ε=%.4f",
            self.client_id,
            last_round_participated,
            self.dp_engine.total,
        )
