"""Round boundary commands for the local operator console."""
import json
import struct
import time

BANKS = ("bank_A", "bank_B", "bank_C")


class RoundControl:
    def __init__(self, root, validation):
        self.root = root
        self.validation = validation
        self.snapshot = {"events": [], "rounds": [], "banks": {}, "summary": {}}

    def event(self, name, status, step):
        if name in BANKS:
            self.snapshot["banks"][name] = status
        events = self.snapshot["events"]
        events.insert(0, [time.strftime("%H:%M:%S"), step, name, status])
        del events[60:]
        self.save()

    def save(self):
        tmp = self.root / "next"
        tmp.write_text(json.dumps(self.snapshot), encoding="utf8")
        for attempt in range(20):
            try:
                tmp.replace(self.root / "live")
                return
            except PermissionError:
                time.sleep(.02)
        raise RuntimeError("Cannot publish live state")

    def ready(self, step):
        self.snapshot["step"] = step
        while not (self.root / "stop").exists():
            self.selected = [b for b in BANKS if not (self.root / b).exists()]
            if not (self.root / "pause").exists() and len(self.selected) >= 2:
                self.snapshot["phase"] = "Training"
                self.snapshot["banks"] = {b: "Queued" for b in self.selected}
                self.save()
                return True
            self.snapshot["phase"] = "Paused" if len(self.selected) >= 2 else "Waiting for 2 banks"
            self.save()
            time.sleep(.35)
        return False

    def collect(self, banks, state, step):
        import torch
        from trustfed.evaluation import evaluate
        updates = {}
        for bank in banks:
            if bank.bank not in self.selected:
                continue
            self.event(bank.bank, "Training locally", step)
            time.sleep(.35)
            try:
                update = bank.update(state)
                # The prototype sums unit vectors and scales the mean by 10.
                # Allow margin for DP noise, reject extreme or malformed output.
                vector = torch.nn.utils.parameters_to_vector(bank.model.parameters()).detach()
                if (len(vector) != 31 or not torch.isfinite(vector).all()
                        or not 0 < vector.norm().item() <= 15 or vector[-1].item() != 0):
                    raise ValueError("Outside prototype limits")
                auc = evaluate(bank.model, self.validation)["auc_roc"]
                if auc is None or auc < .35:
                    (self.root / bank.bank).write_text("Automatic block")
                    self.event(bank.bank, "Poor validation ranking blocked", step)
                    continue
            except (ValueError, BrokenPipeError, EOFError, struct.error):
                (self.root / bank.bank).write_text("Automatic block")
                self.event(bank.bank, "Invalid update blocked", step)
                continue
            updates[bank.bank] = update
            self.event(bank.bank, "Validated", step)
        if len(updates) < 2:
            self.event("Relay", "Stopped • insufficient valid updates", step)
            raise RuntimeError("Insufficient valid updates")
        return updates

    def finish(self, metrics, rounds):
        self.snapshot.update(summary=metrics, rounds=rounds, phase="Round complete")
        self.event("Server", "Aggregated", metrics["current_round"])
