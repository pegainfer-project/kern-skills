#!/usr/bin/env python3
"""Thin supervisor wrapping `hmz exec -f ralph_loop` for a single optimization lane.

Fixes three failure modes observed in raw tmux + hmz loops:
  1. Frozen prompts: passes a static bootstrap prompt instructing the worker to
     re-read `brief.md`, `.kern-notes.md`, and `inbox.jsonl` from disk on every turn.
  2. Orphan GPU subprocesses: launches `hmz` in its own process group and kills
     the full group on SIGTERM/SIGINT or lane retirement.
  3. Quota vs. completion confusion: inspects exit code and `.session.log` tail
     for 429/quota/auth failures and records `paused_quota` in `.kern/optimize/state.json`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import time

SCRIPT_DIR = Path(__file__).resolve().parent
OPTCTL = SCRIPT_DIR / "optctl.py"
SKILL_DIR = SCRIPT_DIR.parent

QUOTA_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b429\b",
        r"resource_exhausted",
        r"insufficient_quota",
        r"quota\s+exceeded",
        r"rate\s*limit",
        r"usage\s+limit",
        r"credit\s+balance\s+is\s+too\s+low",
        r"billing\s+hard\s+limit",
        r"authentication_error",
        r"invalid_api_key",
        r"token\s+expired",
        r"unauthorized",
    )
]


def read_control(lane_dir: Path) -> str:
    ctrl = lane_dir / "control.json"
    if not ctrl.is_file():
        return "run"
    try:
        return str(json.loads(ctrl.read_text()).get("desired", "run"))
    except Exception:
        return "run"


def detect_quota_error(log_path: Path, offset: int) -> str | None:
    if not log_path.is_file():
        return None
    try:
        with log_path.open("rb") as f:
            f.seek(max(0, offset))
            tail = f.read()[-65536:].decode("utf-8", errors="replace")
    except OSError:
        return None
    for pat in QUOTA_PATTERNS:
        m = pat.search(tail)
        if m:
            # Return the matching line for diagnostics.
            for line in reversed(tail.splitlines()):
                if pat.search(line):
                    return line.strip()[:240]
            return m.group(0)
    return None


def mark_lane(repo: Path, lane: str, status: str, detail: str) -> None:
    subprocess.run(
        [
            sys.executable,
            str(OPTCTL),
            "--repo",
            str(repo),
            "_mark-lane",
            "--lane",
            lane,
            "--status",
            status,
            "--detail",
            detail,
        ],
        check=False,
    )


def build_bootstrap_prompt(
    *,
    lane: str,
    lane_dir: Path,
    main_repo: Path,
    task_file: Path,
    gpu: str,
) -> str:
    """Short static bootstrap prompt that forces dynamic disk reads each turn."""
    gpu_id = gpu.split(",")[0].strip() or "0"
    lock_path = main_repo / ".kern" / "optimize" / f"gpu{gpu_id}.lock"
    return (
        f"You are optimization worker lane `{lane}`.\n"
        f"Your isolated git repository is the current working directory (`{lane_dir / 'repo'}`).\n"
        f"CRITICAL - AT THE START OF EVERY TURN, READ THESE FILES FRESH FROM DISK BEFORE ACTING:\n"
        f"1. Worker protocol: `{task_file}`\n"
        f"2. Lane brief & target ops: `{lane_dir / 'brief.md'}`\n"
        f"3. Orchestrator inbox (land/reject/rebase notices): `{lane_dir / 'inbox.jsonl'}`\n"
        f"4. Your persistent experiment log (writable inside repo, git-excluded): `{lane_dir / 'repo' / '.kern-notes.md'}`\n"
        f"5. Incremental pitfall log (append non-trivial bugs/gotchas as you solve them): `{lane_dir / 'repo' / '.kern-pitfalls.md'}`\n"
        f"6. Shared optimization config: `{main_repo / '.kern' / 'optimize' / 'config.toml'}`\n\n"
        f"Tooling:\n"
        f"- Submit a verified commit: `python3 {OPTCTL} submit --lane {lane} --title \"<summary>\" --quick-delta <pct>`\n"
        f"- Signal roofline saturation: `python3 {OPTCTL} close-lane --lane {lane} --reason \"<why CLOSED>\"`\n"
        f"- Evaluation helpers (check / ab / score): `python3 {SCRIPT_DIR / 'eval_gate.py'} --help`\n"
        f"- Exclusive GPU lock wrapper (use `--wait-timeout 300` or `--peek` so you never stall idle on a 25m land): "
        f"`python3 {SCRIPT_DIR / 'gpu_lock.py'} --lock {lock_path} --gpu {gpu} --wait-timeout 300 -- <cmd>`\n"
        f"Follow `{task_file}` strictly. Stop immediately if `{lane_dir / 'control.json'}` no longer says `run`."
    )


def _sandbox_closed(work_repo: Path) -> bool:
    return (work_repo / ".kern-closed.json").is_file()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, help="Main repository root")
    ap.add_argument("--lane", required=True, help="Lane name")
    ap.add_argument("--agent", required=True, help="hmz agent spec (e.g. claude/..., codex/..., agy/...)")
    ap.add_argument("--duration", type=int, required=True, help="Budget duration in seconds")
    ap.add_argument("--gpu", default="0", help="GPU index or comma list (matches config.toml)")
    ap.add_argument("--hmz-bin", default=os.environ.get("HMZ_BIN", "hmz"))
    ap.add_argument("--task-file", default=str(SKILL_DIR / "prompts" / "WORKER_TASK.md"))
    args = ap.parse_args()

    main_repo = Path(args.repo).resolve()
    lane_dir = main_repo / ".kern" / "optimize" / "lanes" / args.lane
    work_repo = lane_dir / "repo"
    log_path = lane_dir / ".session.log"
    sup_pid_path = lane_dir / ".supervisor.pid"
    hmz_pid_path = lane_dir / ".hmz.pid"

    if read_control(lane_dir) != "run":
        print(f"[supervisor:{args.lane}] control.json is not 'run'; exiting.")
        return

    sup_pid_path.write_text(f"{os.getpid()}\n")
    try:
        prompt = build_bootstrap_prompt(
            lane=args.lane,
            lane_dir=lane_dir,
            main_repo=main_repo,
            task_file=Path(args.task_file).resolve(),
            gpu=args.gpu,
        )

        cmd = [
            args.hmz_bin,
            "exec",
            "-f",
            "ralph_loop",
            "-a",
            f"agent={args.agent}",
            "-p",
            f"budget.duration={args.duration},budget.graceful=false",
            prompt,
        ]

        log_offset = log_path.stat().st_size if log_path.is_file() else 0
        proc: subprocess.Popen[bytes] | None = None
        terminated_by_signal = False

        def _handle_sig(signum: int, _frame: object) -> None:
            nonlocal terminated_by_signal
            terminated_by_signal = True
            if proc and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

        signal.signal(signal.SIGTERM, _handle_sig)
        signal.signal(signal.SIGINT, _handle_sig)

        print(f"[supervisor:{args.lane}] launching hmz ({args.agent}) for {args.duration}s in {work_repo}")
        with log_path.open("ab") as logf:
            header = f"\n=== supervisor start pid={os.getpid()} ts={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ===\n"
            logf.write(header.encode())
            logf.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=str(work_repo),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            hmz_pid_path.write_text(f"{proc.pid}\n")
            assert proc.stdout is not None
            stdout_fd = proc.stdout.fileno()
            try:
                while True:
                    if terminated_by_signal:
                        break
                    if (read_control(lane_dir) != "run" or _sandbox_closed(work_repo)) and proc.poll() is None:
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        break
                    try:
                        ready, _, _ = select.select([stdout_fd], [], [], 2.0)
                    except InterruptedError:
                        if terminated_by_signal:
                            break
                        continue
                    if not ready:
                        if proc.poll() is not None:
                            break
                        continue
                    try:
                        chunk = os.read(stdout_fd, 4096)
                    except InterruptedError:
                        if terminated_by_signal:
                            break
                        continue
                    if not chunk:
                        break
                    logf.write(chunk)
                    logf.flush()
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
            finally:
                try:
                    rc = proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    rc = proc.wait()
    finally:
        hmz_pid_path.unlink(missing_ok=True)
        sup_pid_path.unlink(missing_ok=True)

    desired = read_control(lane_dir)
    if (lane_dir / "closed.json").is_file() or _sandbox_closed(work_repo) or desired == "closed":
        reason = "worker marked lane closed"
        closed_drop = work_repo / ".kern-closed.json"
        if closed_drop.is_file():
            try:
                cdata = json.loads(closed_drop.read_text())
                reason = str(cdata.get("reason") or reason)
            except Exception:
                pass
            try:
                closed_drop.unlink(missing_ok=True)
            except OSError:
                pass
        mark_lane(main_repo, args.lane, "closed", reason)
        return
    if desired == "retire":
        mark_lane(main_repo, args.lane, "retired", "retired by orchestrator")
        return
    if desired == "pause" or terminated_by_signal:
        mark_lane(main_repo, args.lane, "interrupted", f"stopped (rc={rc})")
        return

    quota_hit = detect_quota_error(log_path, log_offset)
    if quota_hit:
        print(f"[supervisor:{args.lane}] quota/auth error detected: {quota_hit}", file=sys.stderr)
        mark_lane(main_repo, args.lane, "paused_quota", quota_hit)
        return

    if rc == 0:
        mark_lane(main_repo, args.lane, "budget_done", "hmz budget completed")
    else:
        mark_lane(main_repo, args.lane, "interrupted", f"hmz exited rc={rc}")


if __name__ == "__main__":
    main()
