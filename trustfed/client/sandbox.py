"""Import-free WebAssembly prototype. Every bank owns a separate store and memory."""

import random
import struct

import wasmtime


# One fixed 64 KiB page. The first 240 bytes hold the accumulated f64
# direction. Model weights, noise and batches occupy disjoint regions.
WEIGHTS = 256
NOISE = 384
ROWS = 1024
BATCH = 512

MODULE = """
(module
  (memory (export "memory") 1 1)
  (func $feature (param $row i32) (param $i i32) (result f64)
    (f64.promote_f32 (f32.load (i32.add (local.get $row) (i32.mul (local.get $i) (i32.const 4))))))

  ;; Each training row contains 30 transformed features and a binary label.
  (func $accumulate (param $row i32)
    (local $i i32) (local $value f64) (local $norm f64) (local $dest i32)
    (if (f32.eq (f32.load offset=120 (local.get $row)) (f32.const 0)) (then return))
    (loop $squares
      (local.set $value (call $feature (local.get $row) (local.get $i)))
      (local.set $norm (f64.add (local.get $norm) (f64.mul (local.get $value) (local.get $value))))
      (br_if $squares (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (i32.const 30))))
    (if (f64.eq (local.get $norm) (f64.const 0)) (then return))
    (local.set $norm (f64.sqrt (local.get $norm)))
    (local.set $i (i32.const 0))
    (loop $normalize
      (local.set $dest (i32.mul (local.get $i) (i32.const 8)))
      (local.set $value (call $feature (local.get $row) (local.get $i)))
      (f64.store (local.get $dest)
        (f64.add (f64.load (local.get $dest)) (f64.div (local.get $value) (local.get $norm))))
      (br_if $normalize (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (i32.const 30)))))

  (func (export "ingest") (param $row i32) (param $count i32)
    (loop $rows
      (call $accumulate (local.get $row))
      (local.set $row (i32.add (local.get $row) (i32.const 124)))
      (br_if $rows (local.tee $count (i32.sub (local.get $count) (i32.const 1))))))

  ;; Match worker.refine, including the zero bias.
  (func (export "refine") (param $model i32) (param $noise i32) (param $scale f64) (param $step f64)
    (local $offset i32) (local $old f64) (local $estimate f64)
    (loop $features
      (local.set $old (f64.promote_f32 (f32.load (local.get $model))))
      (local.set $estimate (f64.mul (local.get $scale)
        (f64.add (f64.load (local.get $offset)) (f64.load (i32.add (local.get $noise) (local.get $offset))))))
      (f32.store (local.get $model) (f32.demote_f64 (f64.add (local.get $old)
        (f64.div (f64.sub (local.get $estimate) (local.get $old)) (local.get $step)))))
      (local.set $model (i32.add (local.get $model) (i32.const 4)))
      (local.set $offset (i32.add (local.get $offset) (i32.const 8)))
      (br_if $features (i32.lt_u (local.get $offset) (i32.const 240))))
    (f32.store (local.get $model) (f32.const 0))))
"""


class PrototypeBank:
    def __init__(self, rows, sigma):
        self.store = wasmtime.Store()
        module = wasmtime.Module(self.store.engine, MODULE)
        # No WASI or host callbacks. The guest has no filesystem or socket APIs.
        exports = wasmtime.Instance(self.store, module, []).exports(self.store)
        self.memory = exports["memory"]
        self.refine = exports["refine"]
        self.sigma = sigma
        self.rng = random.SystemRandom()
        self.step = 0
        self.scale = 10.0 / len(rows)
        for start in range(0, len(rows), BATCH):
            chunk = rows[start:start + BATCH]
            self.memory.write(self.store, chunk.tobytes(), ROWS)
            exports["ingest"](self.store, ROWS, len(chunk))
        self.memory.write(self.store, bytes(BATCH * 124), ROWS)

    def update(self, packet):
        self.step += 1
        noise = [self.rng.gauss(0, self.sigma) for _ in range(30)]
        self.memory.write(self.store, packet, WEIGHTS)
        self.memory.write(self.store, struct.pack("<30d", *noise), NOISE)
        self.refine(self.store, WEIGHTS, NOISE, self.scale, float(self.step))
        return self.memory.read(self.store, WEIGHTS, WEIGHTS + 124)

    def close(self):
        self.store.close()


def serve():
    import json
    import sys

    import numpy as np

    source, sink = sys.stdin.buffer, sys.stdout.buffer
    config = json.loads(source.readline(4096))
    count = config["n"]
    if count <= 0 or config["size"] != 31 or config["neural"]:
        raise ValueError("Invalid prototype configuration")
    rows = np.frombuffer(source.read(count * 124), dtype="<f4").reshape(count, 31)
    bank = PrototypeBank(rows, config["sigma"])
    del rows
    try:
        sink.write(b"READY")
        sink.flush()
        for _ in range(config["rounds"]):
            packet = source.read(124)
            if not packet:
                break
            if len(packet) != 124:
                raise ValueError("Incomplete model")
            sink.write(bank.update(packet))
            sink.flush()
    finally:
        bank.close()


if __name__ == "__main__":
    serve()
