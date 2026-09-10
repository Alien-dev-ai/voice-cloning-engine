"""A persistent local voice-synthesis server.

Loads the model once, caches the reference speaker's conditioning latents,
and serves text-to-speech requests over a local Unix domain socket using a
tiny newline-delimited JSON protocol -- so a calling process never needs to
import torch or any ML library itself, and no network port is exposed.

Protocol (one JSON object per line):
    Request:  {"text": "..."}     -> synthesize this text
    Request:  {"cmd": "ping"}     -> health check
    Request:  {"cmd": "shutdown"} -> graceful shutdown
    Response: {"status": "ok", "wav_path": "..."}
    Response: {"status": "error", "message": "..."}

Every path here is resolved through `EngineConfig` (constructor arguments or
`VOICE_ENGINE_*` environment variables) -- nothing is hardcoded to a
particular machine, checkpoint, or reference voice.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Optional

from .audio import save_audio
from .config import EngineConfig
from .engine import VoiceCloningEngine

import utils.transport
import utils.session
# If the parent process disappears without sending "shutdown", the worker
# notices (its parent PID changes once reparented to init/launchd) and exits
# on its own rather than lingering as an orphan.
_PARENT_PID_AT_START = os.getppid()
_shutdown_requested = False


def log(msg: str) -> None:
    print(f"[voice-engine worker] {msg}", flush=True)


def _handle_signal(signum, frame) -> None:
    global _shutdown_requested
    log(f"Received signal {signum}, shutting down gracefully.")
    _shutdown_requested = True


def _recv_line(conn: socket.socket, timeout: float = 10.0) -> str:
    conn.settimeout(timeout)
    buf = b""
    while b"\n" not in buf:
        chunk = conn.recv(4096)
        if not chunk:
            break
        buf += chunk
    return buf.decode("utf-8", errors="replace").strip()


def serve(config: EngineConfig, runtime_output_dir: Optional[Path] = None) -> None:
    """Load the model and block, serving requests until shutdown."""
    global _shutdown_requested

    runtime_output_dir = Path(runtime_output_dir or config.output_dir / "worker_runtime")
    runtime_output_dir.mkdir(parents=True, exist_ok=True)
    # Clean slate: anything left over here is orphaned debris from a
    # previous (possibly crashed) run -- callers are responsible for
    # deleting each response file after they've read it.
    for f in runtime_output_dir.glob("resp_*.wav"):
        try:
            f.unlink()
        except OSError:
            pass

    if os.path.exists(config.socket_path):
        os.unlink(config.socket_path)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    log("Loading model...")
    engine = VoiceCloningEngine(config).load()
    engine.condition_speaker()
    log("Model loaded and reference voice conditioned. Ready to serve requests.")

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(config.socket_path)
    sock.listen(1)
    sock.settimeout(2.0)  # periodic wake-up so we can check for shutdown / orphan status
    log(f"Listening on {config.socket_path}")
    log("READY")  # explicit marker a supervisor process can watch for in the log

    try:
        while not _shutdown_requested:
            if os.getppid() != _PARENT_PID_AT_START:
                log("Parent process no longer present (would become an orphan) -- exiting.")
                break

            try:
                conn, _ = sock.accept()
            except socket.timeout:
                continue

            with conn:
                try:
                    line = _recv_line(conn)
                    if not line:
                        continue
                    request = json.loads(line)

                    if request.get("cmd") == "ping":
                        conn.sendall((json.dumps({"status": "ok"}) + "\n").encode("utf-8"))
                        continue

                    if request.get("cmd") == "shutdown":
                        conn.sendall((json.dumps({"status": "ok"}) + "\n").encode("utf-8"))
                        _shutdown_requested = True
                        break

                    text = request.get("text")
                    if not text:
                        conn.sendall((json.dumps({
                            "status": "error", "message": "no text provided"
                        }) + "\n").encode("utf-8"))
                        continue

                    t0 = time.time()
                    wav, _ = engine.synthesize(text)
                    out_path = runtime_output_dir / f"resp_{uuid.uuid4().hex}.wav"
                    save_audio(wav, out_path, config.sample_rate)
                    log(f"Synthesized {len(text)} chars in {time.time()-t0:.2f}s -> {out_path}")
                    conn.sendall((json.dumps({
                        "status": "ok", "wav_path": str(out_path)
                    }) + "\n").encode("utf-8"))

                except Exception as e:
                    log(f"Synthesis error: {type(e).__name__}: {e}")
                    traceback.print_exc()
                    try:
                        conn.sendall((json.dumps({
                            "status": "error", "message": str(e)
                        }) + "\n").encode("utf-8"))
                    except OSError:
                        pass
    finally:
        log("Shutting down.")
        try:
            sock.close()
        except OSError:
            pass
        if os.path.exists(config.socket_path):
            try:
                os.unlink(config.socket_path)
            except OSError:
                pass
        log("Shutdown complete.")


def main() -> None:
    try:
        config = EngineConfig.from_env()
        if config.reference_audio is None:
            log("VOICE_ENGINE_REFERENCE_AUDIO is not set -- cannot condition a speaker.")
            sys.exit(1)
        serve(config)
    except Exception:
        log("Fatal error during worker startup/serving:")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
