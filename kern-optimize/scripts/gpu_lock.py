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
LOCK_BUSY_EXIT_CODE = 75  # EX_TEMPFAIL: lock busy / wait-timeout exceeded


class LockTimeoutError(TimeoutError):
    """Raised when `gpu_lease` cannot acquire the lock within `wait_timeout_s`."""


def ensure_lockfile(lock_path: Path) -> None:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if not lock_path.exists():
        lock_path.touch(exist_ok=True)


def peek_lock(lock_path: Path) -> bool:
    """Return True if `lock_path` is currently held by another process (non-blocking)."""
    if not lock_path.exists():
        return False
    fd = os.open(str(lock_path), os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
    finally:
        os.close(fd)


@contextmanager
def gpu_lease(
    lock_path: Path,
    gpu: str = "0",
    *,
    set_cuda_visible: bool = False,
    heartbeat_s: float = 30.0,
    wait_timeout_s: float | None = None,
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
                waited = time.monotonic() - wait_start
                if waited >= 1.0:
                    print(
                        f"[gpu_lock] acquired {lock_path.name} after {waited:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                break
            except BlockingIOError:
                now = time.monotonic()
                elapsed = now - wait_start
                if wait_timeout_s is not None and elapsed >= wait_timeout_s:
                    raise LockTimeoutError(
                        f"[gpu_lock] timed out waiting for {lock_path.name} after {elapsed:.1f}s "
                        "(GPU busy; pivot to CPU work and retry later)"
                    )
                if heartbeat_s > 0 and (now - last_beat) >= heartbeat_s:
                    print(
                        f"[gpu_lock] waiting for {lock_path.name} ({int(elapsed)}s elapsed)...",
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


def query_host_memory() -> dict[str, Any]:
    """Read Linux MemAvailable, Cached, SwapUsed, and Normal-zone 2 MiB+ contiguous pages.

    Adapts to the host kernel page size (4 KiB / 16 KiB / 64 KiB). Useful on
    unified-memory hosts (e.g., GB10 / Grace-Hopper / Grace-Blackwell) to detect
    page-cache pressure or 2 MiB huge-page fragmentation before large-KV benchmarks.
    """
    info: dict[str, Any] = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        kv: dict[str, int] = {}
        for line in meminfo.read_text(errors="replace").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                kv[parts[0].rstrip(":")] = int(parts[1])  # KiB
        if "MemTotal" in kv:
            info["mem_total_gib"] = round(kv["MemTotal"] / (1024 * 1024), 2)
        if "MemAvailable" in kv:
            info["mem_available_gib"] = round(kv["MemAvailable"] / (1024 * 1024), 2)
        if "Cached" in kv:
            info["page_cache_gib"] = round(kv["Cached"] / (1024 * 1024), 2)
        if "SwapTotal" in kv and "SwapFree" in kv:
            info["swap_used_gib"] = round((kv["SwapTotal"] - kv["SwapFree"]) / (1024 * 1024), 2)

    buddy = Path("/proc/buddyinfo")
    if buddy.is_file():
        try:
            page_kib = max(4, os.sysconf("SC_PAGESIZE") // 1024)
        except (AttributeError, ValueError, OSError):
            page_kib = 4
        info["page_size_kib"] = page_kib
        # Minimum buddy order whose block size is >= 2 MiB (2048 KiB):
        # 4 KiB pages -> order 9, 16 KiB -> order 7, 64 KiB -> order 5.
        min_order_2m = 0
        while (page_kib << min_order_2m) < 2048:
            min_order_2m += 1
        order2m_plus_mib = 0.0
        for line in buddy.read_text(errors="replace").splitlines():
            if "Normal" not in line:
                continue
            nums = [int(t) for t in line.split() if t.isdigit()]
            for order in range(min_order_2m, len(nums)):
                order2m_plus_mib += nums[order] * (page_kib * (1 << order) / 1024.0)
        info["normal_2m_plus_gib"] = round(order2m_plus_mib / 1024.0, 2)
    return info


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
    host_mem = query_host_memory()
    if host_mem:
        out["host_memory"] = host_mem
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lock", required=True, help="Path to shared GPU lockfile")
    ap.add_argument("--gpu", default="0", help="GPU index or comma list")
    ap.add_argument("--set-cuda-visible", action="store_true", help="Export CUDA_VISIBLE_DEVICES=<gpu> (only for tools without --gpu)")
    ap.add_argument("--timeout", type=int, default=3600, help="Hard command timeout in seconds")
    ap.add_argument(
        "--wait-timeout",
        type=float,
        default=None,
        help=f"Max seconds to wait for lock acquisition before exiting {LOCK_BUSY_EXIT_CODE} (default: wait indefinitely)",
    )
    ap.add_argument(
        "--peek",
        action="store_true",
        help=f"Non-blocking check whether the lock is currently held (exits 0 if free, {LOCK_BUSY_EXIT_CODE} if busy)",
    )
    ap.add_argument("--telemetry", action="store_true", help="Print GPU & host memory telemetry JSON and exit")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    if args.telemetry:
        print(json.dumps(query_gpu_telemetry(args.gpu), indent=2))
        return

    if args.peek:
        busy = peek_lock(Path(args.lock))
        print(json.dumps({"lock": args.lock, "busy": busy}))
        sys.exit(LOCK_BUSY_EXIT_CODE if busy else 0)

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("provide command after --")

    try:
        with gpu_lease(
            Path(args.lock),
            gpu=args.gpu,
            set_cuda_visible=args.set_cuda_visible,
            wait_timeout_s=args.wait_timeout,
        ):
            rc = run_with_timeout(cmd, timeout_s=args.timeout)
    except LockTimeoutError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(LOCK_BUSY_EXIT_CODE)
    sys.exit(rc)


if __name__ == "__main__":
    main()
