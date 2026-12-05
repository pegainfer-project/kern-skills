#!/usr/bin/env python3
"""Sandbox-safe exclusive GPU lease via read-only flock(2) and telemetry helper.

Why read-only flock:
  Sandboxed coding agents often cannot write to the main repository's `.kern/`
  directory, which causes naive lock scripts to fall back to `/tmp` and split
  orchestrator and workers onto two different lockfiles. Linux `flock(2)` works
  on `O_RDONLY` file descriptors, so pre-creating `.kern/optimize/gpu<id>.lock`
  once during `init` lets every process (sandboxed or not) synchronize on the
  exact same inode.

Features:
  - Reentrancy via `KERN_OPT_GPU_LEASE` env var (nested calls pass through).
  - Process-group timeout (`SIGTERM` -> grace -> `SIGKILL` to `-pgid`) so hung
    GPU commands never leak orphan CUDA processes.
  - `nvidia-smi` telemetry query for thermal/clock drift verification.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any, Iterator

LEASE_ENV = "KERN_OPT_GPU_LEASE"


def ensure_lockfile(lock_path: Path) -> None:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if not lock_path.exists():
        lock_path.touch(exist_ok=True)


@contextmanager
def gpu_lease(
    lock_path: Path,
    gpu: str = "0",
    *,
    set_cuda_visible: bool = False,
    heartbeat_s: float = 30.0,
) -> Iterator[None]:
    """Acquire exclusive flock on `lock_path` (reentrant for the same lock).

    Does NOT override `CUDA_VISIBLE_DEVICES` by default, because `kern --gpu N`
    selects physical ordinals directly (setting `CUDA_VISIBLE_DEVICES=1` while
    passing `--gpu 1` would double-index and fail with invalid device). Pass
    `set_cuda_visible=True` only for tools that lack a `--gpu` flag.
    """
    resolved = str(lock_path.resolve())
    if os.environ.get(LEASE_ENV) == resolved:
        yield
        return

    if not lock_path.exists():
        try:
            ensure_lockfile(lock_path)
        except OSError as exc:
            raise RuntimeError(
                f"GPU lockfile {lock_path} does not exist and cannot be created "
                f"(run `optctl.py init` from main repo first): {exc}"
            ) from exc

    fd = os.open(str(lock_path), os.O_RDONLY)
    prev_lease = os.environ.get(LEASE_ENV)
    prev_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        wait_start = time.monotonic()
        last_beat = wait_start
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                now = time.monotonic()
                if heartbeat_s > 0 and (now - last_beat) >= heartbeat_s:
                    elapsed = int(now - wait_start)
                    print(
                        f"[gpu_lock] waiting for {lock_path.name} ({elapsed}s elapsed)...",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_beat = now
                time.sleep(0.25)
        os.environ[LEASE_ENV] = resolved
        if set_cuda_visible and gpu and "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        yield
    finally:
        if prev_lease is None:
            os.environ.pop(LEASE_ENV, None)
        else:
            os.environ[LEASE_ENV] = prev_lease
        if set_cuda_visible and prev_vis is None and gpu:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def run_with_timeout(
    cmd: list[str],
    *,
    timeout_s: int = 3600,
    grace_s: int = 30,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    stdout: Any = None,
    stderr: Any = None,
) -> int:
    """Run command in its own process group; kill entire group on timeout."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=stdout,
        stderr=stderr,
        start_new_session=True,
    )
    try:
        return proc.wait(timeout=timeout_s if timeout_s > 0 else None)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return 124
            time.sleep(0.5)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        return 124


def query_compute_apps(gpu: str = "0") -> list[str]:
    """Return active external compute processes on `gpu` via nvidia-smi."""
    gpu_ids = [g.strip() for g in gpu.split(",") if g.strip()] or ["0"]
    self_pid = str(os.getpid())
    found: list[str] = []
    for gid in gpu_ids:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "-i",
                    gid,
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError:
            return []
        if proc.returncode != 0 or not proc.stdout.strip():
            continue
        for line in proc.stdout.splitlines():
            s = line.strip()
            if not s or "[Not Supported]" in s:
                continue
            pid_tok = s.split(",", 1)[0].strip()
            if pid_tok == self_pid:
                continue
            found.append(f"gpu{gid}: {s}")
    return found


def wait_gpu_idle(gpu: str = "0", *, timeout_s: int = 120, poll_s: float = 5.0) -> None:
    """Wait until no external compute process is running on `gpu`."""
    deadline = time.monotonic() + max(0, timeout_s)
    while True:
        procs = query_compute_apps(gpu)
        if not procs:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"GPU {gpu} busy with external compute process(es) after {timeout_s}s: {procs}"
            )
        print(
            f"[gpu_lock] waiting for GPU {gpu} to become idle (external: {procs})",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(poll_s)


def query_gpu_telemetry(gpu: str = "0") -> dict[str, Any]:
    """Return current SM clock, mem clock, temp, power draw via nvidia-smi."""
    gpu_id = gpu.split(",")[0].strip() or "0"
    fields = "clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit,memory.used"
    proc = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            gpu_id,
            f"--query-gpu={fields}",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    parts = [p.strip() for p in proc.stdout.splitlines()[0].split(",")]
    names = ("sm_mhz", "mem_mhz", "temp_c", "power_w", "power_limit_w", "mem_used_mib")
    out: dict[str, Any] = {"gpu": gpu_id}
    for k, v in zip(names, parts):
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lock", required=True, help="Path to shared GPU lockfile")
    ap.add_argument("--gpu", default="0", help="GPU index or comma list")
    ap.add_argument("--set-cuda-visible", action="store_true", help="Export CUDA_VISIBLE_DEVICES=<gpu> (only for tools without --gpu)")
    ap.add_argument("--timeout", type=int, default=3600, help="Hard timeout in seconds")
    ap.add_argument("--telemetry", action="store_true", help="Print GPU telemetry JSON and exit")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    if args.telemetry:
        print(json.dumps(query_gpu_telemetry(args.gpu), indent=2))
        return

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("provide command after --")

    with gpu_lease(Path(args.lock), gpu=args.gpu, set_cuda_visible=args.set_cuda_visible):
        rc = run_with_timeout(cmd, timeout_s=args.timeout)
    sys.exit(rc)


if __name__ == "__main__":
    main()
