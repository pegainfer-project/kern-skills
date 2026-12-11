#!/usr/bin/env python3
"""Deterministic multi-harness trace & efficiency analyzer for kern-bringup / kern-optimize.

Extracts exact wall-clock, tool-call time attribution, token accounting, rework cost,
and pipeline serialization metrics from on-disk logs without burning LLM context on
raw multi-megabyte transcripts.

Supported data sources (auto-detected, stdlib-only):
  1. Harness-agnostic campaign state:
     - `.kern/optimize/{events.jsonl,state.json,queue.jsonl,HISTORY.md,logs/*}`
     - `git log` commit timeline
  2. Coding-agent harness transcripts (main session + subagents):
     - Antigravity CLI (`agy`): `~/.gemini/antigravity-cli/{conversation_summaries.db,brain/*/transcript.jsonl}`
     - Claude Code (`claude`): `~/.claude/projects/<repo-slug>/{*.jsonl,*/subagents/**/*.jsonl}`
     - OpenAI Codex CLI (`codex`): `~/.codex/{sessions,archived_sessions}/**/rollout-*.jsonl`
  3. Multi-lane `hmz` worker epics:
     - `~/.hmz/epics/<lane-repo-slug>/*/{epic.jsonl,sessions/<backend>/...}`
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import dataclasses
import datetime as dt
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import subprocess
import sys
from typing import Any

if hasattr(signal, "SIGPIPE"):
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class TurnRec:
    ts: float
    duration_s: float
    uncached_input: int
    cache_read: int
    output: int
    is_compaction: bool = False
    trigger_summary: str = ""


@dataclasses.dataclass
class ToolRec:
    start_ts: float
    end_ts: float
    duration_s: float
    tool_name: str
    category: str
    summary: str
    failed: bool = False
    exit_code: int | None = None
    is_daemon: bool = False
    gpu_lock_wait_s: float = 0.0


@dataclasses.dataclass
class SessionTrace:
    key: str
    role: str  # "main" | "subagent" | "lane:<name>"
    backend: str  # "agy" | "claude" | "codex"
    session_id: str
    log_path: str
    parent_key: str | None = None
    model: str = ""
    start_ts: float = 0.0
    end_ts: float = 0.0
    turns: list[TurnRec] = dataclasses.field(default_factory=list)
    tools: list[ToolRec] = dataclasses.field(default_factory=list)
    compactions: int = 0
    api_errors: int = 0


# ---------------------------------------------------------------------------
# Time & formatting helpers
# ---------------------------------------------------------------------------

def parse_iso(ts: str | None) -> float | None:
    if not ts or not isinstance(ts, str):
        return None
    s = ts.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        d = dt.datetime.fromisoformat(s)
        if d.tzinfo is None:
            d = d.replace(tzinfo=dt.timezone.utc)
        return d.timestamp()
    except ValueError:
        return None


def fmt_ts(epoch: float) -> str:
    if epoch <= 0:
        return "-"
    return dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")


def fmt_dur(sec: float) -> str:
    if sec < 0:
        sec = 0.0
    if sec < 60:
        return f"{sec:.1f}s"
    if sec < 3600:
        m = int(sec // 60)
        s = int(sec % 60)
        return f"{m}m {s:02d}s"
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    return f"{h}h {m:02d}m"


def fmt_tok(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def repo_slug(path: Path) -> str:
    return re.sub(r"[^a-zA-Z0-9]", "-", str(path.resolve()))


def clip(text: str, limit: int = 96) -> str:
    one = " ".join(str(text or "").split())
    return one if len(one) <= limit else one[: limit - 1] + "…"


def unquote_agy_arg(val: Any) -> str:
    if val is None:
        return ""
    if not isinstance(val, str):
        return str(val)
    s = val.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            decoded = json.loads(s)
            if isinstance(decoded, str):
                return decoded
        except json.JSONDecodeError:
            pass
    elif s.startswith('"'):
        # AGY compact transcript may truncate long string args before the closing quote.
        return s[1:].replace('\\"', '"').replace("\\n", " ")
    return s


# ---------------------------------------------------------------------------
# Tool categorization
# ---------------------------------------------------------------------------

CATEGORY_LABELS: dict[str, str] = {
    "llm_reasoning": "LLM Reasoning & Gen",
    "optctl_land": "Optctl Land (Gate)",
    "e2e_accuracy": "E2E Eval & e2e-logits",
    "bench_profile": "Bench, ABBA & Profile",
    "unit_sanitizer": "Unit Tests & Sanitizer",
    "invariants_gate": "Invariants & Fast Gate",
    "build_verify": "Build, Gen & Verify",
    "orchestration_wait": "Orchestration & Wait",
    "code_io": "Read, Search & Edit",
    "other_tools": "Other Tools & Shell",
}


def classify_tool(tool_name: str, summary: str) -> str:
    tn = (tool_name or "").lower()
    cmd = (summary or "").lower()

    # Pure file/code inspection & editing tools
    if tn in (
        "read_file", "edit_file", "write_file",
        "read", "edit", "write", "multiedit", "glob", "grep", "apply_patch",
        "notebookedit", "ls", "view_file",
    ):
        return "code_io"

    # Strip gpu_lock / gpu_gate wrapper prefix (including multi-line commands) so we classify
    # the actual workload running underneath.
    inner = cmd
    if "gpu_lock.py" in inner or "gpu_gate.py" in inner:
        parts = re.split(r"\s+--\s+", inner, maxsplit=1)
        if len(parts) == 2:
            inner = parts[1]

    # Orchestrator landing transaction (bundles build + check + ABBA + e2e)
    if re.search(r"(?:optctl\.py\b.*\bland\b|\.kern/optimize/land[a-z0-9_]*\.py)", inner):
        return "optctl_land"

    # Orchestration & wait commands
    if re.search(r"optctl\.py\b.*\b(wait|status|spawn|resume-lanes|tell|submit|close-lane|retire|stop|init|trace)\b", inner):
        return "orchestration_wait"
    if tn in (
        "schedule", "manage_task", "manage_subagents", "update_steps", "send_message",
        "invoke_subagent", "define_subagent",
        "agent", "task", "taskoutput", "taskstop", "todowrite",
        "spawn_agent", "wait", "wait_agent", "send_input", "close_agent",
    ):
        return "orchestration_wait"
    if ("gpu_lock.py" in cmd or "gpu_gate.py" in cmd) and ("--peek" in cmd or " idle" in cmd or " telemetry" in cmd):
        return "orchestration_wait"

    # E2E accuracy & anti-drift anchor
    if any(k in inner for k in ("e2e-logits", "e2e-smoke", "lm_eval", "run_eval.py", "gsm8k")):
        return "e2e_accuracy"

    # Benchmarking, ABBA, roofline & Nsight profiling
    if any(k in inner for k in (
        "kern bench", "eval_gate.py ab", "eval_gate.py score",
        "gpu_gate.py ab", "gpu_gate.py score",
        "roofline_report.py", "calibrate.py", "static_audit.py",
        "ncu ", "nsys ", "ncu-report",
    )):
        return "bench_profile"

    # Unit tests & compute-sanitizer
    if any(k in inner for k in ("compute-sanitizer", "tests/unit", "test_ops.py")):
        return "unit_sanitizer"

    # Invariants & fast runtime checks
    if any(k in inner for k in (
        "tests/invariants", "test_invariants.py", "eval_gate.py check",
        "kern test", "kern run", "kern-serve", "kern server", "kern dump",
    )):
        return "invariants_gate"

    # Build, manifest generation & static checks
    if any(k in inner for k in (
        "build.py", "gen.py", "check.py", "emit_op_specs.py", "kern verify",
        "nvcc", "ptxas", "cuobjdump", "cargo build", "uv sync",
    )):
        return "build_verify"

    # Lightweight shell file inspection / git ops (exclude heredoc / embedded python runners)
    if tn in ("run_command", "bash", "shell", "exec_command", "shell_command"):
        first_tok = inner.strip().split(" ", 1)[0] if inner.strip() else ""
        if (
            first_tok in ("ls", "cat", "head", "tail", "find", "grep", "rg", "sed", "awk", "wc", "git", "diff", "stat")
            and "<<" not in inner
            and "python" not in inner
        ):
            return "code_io"

    return "other_tools"


_GPU_WAIT_RE = re.compile(
    r"\[gpu_(?:lock|gate)\]\s+(?:waiting for [^\(]+\((\d+)s elapsed\)|(?:acquired|timed out waiting for) \S+ after (\d+(?:\.\d+)?)s)"
)


def extract_gpu_lock_wait(text: str) -> float:
    if not text or ("[gpu_lock]" not in text and "[gpu_gate]" not in text):
        return 0.0
    best = 0.0
    for m in _GPU_WAIT_RE.finditer(text):
        v = float(m.group(1) or m.group(2) or 0.0)
        if v > best:
            best = v
    return best


def detect_exit_code(text: str) -> tuple[bool, int | None]:
    if not text:
        return False, None
    m = re.search(r"(?:Command exited with code|Exit code:?|Process exited with code)\s+(-?\d+)", text)
    if m:
        rc = int(m.group(1))
        return rc != 0, rc
    return False, None


# ---------------------------------------------------------------------------
# Wall-clock conserved interval attribution
# ---------------------------------------------------------------------------

def attribute_session_time(sess: SessionTrace) -> tuple[float, dict[str, float]]:
    """Compute non-overlapping active wall-clock time and per-category shares.

    When multiple tools execute in parallel within a turn, each overlapping second
    is split equally among concurrent active items so category totals sum exactly
    to active wall-clock time (no double-counting).
    """
    spans: list[tuple[float, float, str]] = []
    for t in sess.turns:
        if t.duration_s > 0:
            spans.append((t.ts, t.ts + t.duration_s, "llm_reasoning"))
    for tc in sess.tools:
        if tc.is_daemon:
            continue
        if tc.end_ts > tc.start_ts:
            spans.append((tc.start_ts, tc.end_ts, tc.category))

    if not spans:
        return 0.0, {}

    points: set[float] = set()
    for s, e, _ in spans:
        points.add(s)
        points.add(e)
    ordered = sorted(points)

    by_cat: dict[str, float] = defaultdict(float)
    active_total = 0.0
    for i in range(len(ordered) - 1):
        a, b = ordered[i], ordered[i + 1]
        dt_s = b - a
        if dt_s <= 0:
            continue
        mid = 0.5 * (a + b)
        active_cats = [cat for s, e, cat in spans if s <= mid <= e]
        if not active_cats:
            continue
        active_total += dt_s
        share = dt_s / len(active_cats)
        for cat in active_cats:
            by_cat[cat] += share

    return active_total, dict(by_cat)


# ---------------------------------------------------------------------------
# Harness Collector 1: Antigravity CLI (`agy`)
# ---------------------------------------------------------------------------

_CREATED_RE = re.compile(r"^Created At:\s*(.+)$", re.MULTILINE)
_COMPLETED_RE = re.compile(r"^Completed At:\s*(.+)$", re.MULTILINE)
_BG_TASK_RE = re.compile(r"background task with task id:\s*(\S+)", re.IGNORECASE)
_TASK_CANCELLED_RE = re.compile(r'Task "([^"]+)" cancelled', re.IGNORECASE)
_SYS_SENDER_RE = re.compile(r"sender=(\S+)")
_SYS_TASK_FINISHED_RE = re.compile(r'Task id "([^"]+)" finished', re.IGNORECASE)


def parse_agy_transcript(
    path: Path,
    *,
    role: str,
    session_id: str,
    parent_key: str | None = None,
    window: tuple[float | None, float | None] = (None, None),
) -> SessionTrace | None:
    if not path.is_file():
        return None
    recs: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            d = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict):
            recs.append(d)
    if not recs:
        return None

    w_start, w_end = window
    sess = SessionTrace(
        key=f"agy:{session_id}",
        role=role,
        backend="agy",
        session_id=session_id,
        log_path=str(path),
        parent_key=parent_key,
    )

    timestamps: list[float] = []
    last_trigger = ""
    bg_tasks: dict[str, ToolRec] = {}
    i = 0
    n = len(recs)
    while i < n:
        r = recs[i]
        rtype = r.get("type", "")
        ts = parse_iso(r.get("created_at"))
        if ts is not None:
            if w_start is not None and ts < w_start:
                i += 1
                continue
            if w_end is not None and ts > w_end:
                i += 1
                continue
            timestamps.append(ts)

        if rtype == "USER_INPUT":
            last_trigger = "user_input: " + clip(r.get("content", ""), 70)
            i += 1
            continue

        if rtype == "SYSTEM_MESSAGE":
            content = str(r.get("content") or "")
            # Update running/completed background tasks (`run_command`, `schedule`, etc.),
            # supporting multiple `[Message]` blocks inside one SYSTEM_MESSAGE.
            chunks = re.split(r"(?=\[Message\]\s+timestamp=)", content)
            for chunk in chunks:
                if not chunk.strip():
                    continue
                tid = None
                m_fin = _SYS_TASK_FINISHED_RE.search(chunk)
                if m_fin:
                    tid = m_fin.group(1)
                else:
                    m_snd = _SYS_SENDER_RE.search(chunk)
                    if m_snd:
                        tid = m_snd.group(1)
                if tid and tid in bg_tasks and ts is not None:
                    tr = bg_tasks[tid]
                    if ts > tr.end_ts:
                        tr.end_ts = ts
                        tr.duration_s = max(0.0, tr.end_ts - tr.start_ts)
                    low = chunk.lower()
                    if m_fin or any(k in low for k in ("finished with result", "cancelled", "was killed", "terminated")):
                        f2, rc = detect_exit_code(chunk)
                        if rc is not None:
                            tr.failed = f2
                            tr.exit_code = rc
                        elif "failed" in low or "error:" in low:
                            tr.failed = True
                        tr.gpu_lock_wait_s = max(tr.gpu_lock_wait_s, extract_gpu_lock_wait(chunk))
                        bg_tasks.pop(tid, None)
                        last_trigger = f"bg_done:{tr.tool_name}({clip(tr.summary, 45)})"
                    elif tr.tool_name == "schedule" and "still running after" not in low:
                        last_trigger = f"timer:{clip(tr.summary, 45)}"
                        if "cron" not in tr.summary.lower():
                            bg_tasks.pop(tid, None)
                    else:
                        tr.gpu_lock_wait_s = max(tr.gpu_lock_wait_s, extract_gpu_lock_wait(chunk))
            i += 1
            continue

        if rtype == "ERROR_MESSAGE":
            sess.api_errors += 1
            i += 1
            continue

        if rtype == "CHECKPOINT":
            sess.compactions += 1
            if ts is not None:
                next_ts = parse_iso(recs[i + 1].get("created_at")) if i + 1 < n else None
                dur = max(0.0, min(120.0, (next_ts - ts))) if next_ts else 0.0
                sess.turns.append(
                    TurnRec(
                        ts=ts,
                        duration_s=dur,
                        uncached_input=int(r.get("input_tokens") or 0),
                        cache_read=int(r.get("cache_read_tokens") or 0),
                        output=int(r.get("output_tokens") or 0),
                        is_compaction=True,
                        trigger_summary="compaction",
                    )
                )
            i += 1
            continue

        if rtype == "PLANNER_RESPONSE":
            if not sess.model and r.get("model"):
                sess.model = str(r["model"])
            tcalls = r.get("tool_calls") or []
            if not isinstance(tcalls, list):
                tcalls = []

            # Match following GENERIC steps to this response's tool_calls
            j = i + 1
            matched_generics: list[dict[str, Any]] = []
            while j < n and len(matched_generics) < len(tcalls) and recs[j].get("type") == "GENERIC":
                matched_generics.append(recs[j])
                j += 1

            # In AGY, parallel tool_calls emit their `Created At:` as each call is parsed
            # during streaming, while execution begins once the whole tool batch finishes
            # streaming (`batch_exec_start = max(created_at)`).
            raw_starts: list[float | None] = []
            raw_ends: list[float | None] = []
            for g in matched_generics:
                content = g.get("content") or ""
                mc = _CREATED_RE.search(content)
                me = _COMPLETED_RE.search(content)
                gs = parse_iso(mc.group(1)) if mc else parse_iso(g.get("created_at"))
                ge = parse_iso(me.group(1)) if me else None
                raw_starts.append(gs)
                raw_ends.append(ge)

            valid_starts = [s for s in raw_starts if s is not None and (ts is None or s >= ts)]
            batch_exec_start = max(valid_starts) if valid_starts else None

            out_tok = int(r.get("output_tokens") or 0)
            llm_dur = 0.0
            if ts is not None:
                if batch_exec_start is not None:
                    llm_dur = max(0.0, batch_exec_start - ts)
                else:
                    # Text-only response (no tool_calls): next step is typically USER_INPUT
                    # or a SYSTEM_MESSAGE arriving minutes/hours later when a background task finishes.
                    # Never attribute idle/background wait time to LLM generation.
                    next_ts = parse_iso(recs[i + 1].get("created_at")) if i + 1 < n else None
                    est = max(1.0, out_tok / 60.0) if out_tok > 0 else 1.0
                    if next_ts is not None and next_ts >= ts:
                        llm_dur = min(next_ts - ts, max(est, 5.0) if (next_ts - ts) <= 30.0 else est)
                    else:
                        llm_dur = est

                sess.turns.append(
                    TurnRec(
                        ts=ts,
                        duration_s=max(0.0, llm_dur),
                        uncached_input=int(r.get("input_tokens") or 0),
                        cache_read=int(r.get("cache_read_tokens") or 0),
                        output=out_tok,
                        trigger_summary=last_trigger,
                    )
                )

            batch_triggers: list[str] = []
            for idx, tc in enumerate(tcalls):
                tname = str(tc.get("name") or "tool")
                targs = tc.get("args") or {}
                if isinstance(targs, dict):
                    if tname == "schedule":
                        cron_expr = unquote_agy_arg(targs.get("CronExpression"))
                        dur_arg = unquote_agy_arg(targs.get("DurationSeconds"))
                        pr_arg = unquote_agy_arg(targs.get("Prompt"))
                        tag = f"cron({cron_expr})" if cron_expr else (f"{dur_arg}s" if dur_arg else "timer")
                        raw_summary = f"{tag}: {pr_arg}" if pr_arg else tag
                    else:
                        raw_summary = (
                            unquote_agy_arg(targs.get("CommandLine"))
                            or unquote_agy_arg(targs.get("Path"))
                            or unquote_agy_arg(targs.get("toolSummary"))
                            or unquote_agy_arg(targs.get("Role"))
                            or unquote_agy_arg(targs.get("Action"))
                            or unquote_agy_arg(targs.get("Prompt"))
                            or clip(json.dumps(targs, ensure_ascii=False), 80)
                        )
                else:
                    raw_summary = clip(str(targs), 80)
                batch_triggers.append(f"{tname}({clip(raw_summary, 50)})")

                g = matched_generics[idx] if idx < len(matched_generics) else None
                content = (g.get("content") or "") if g else ""
                gs = raw_starts[idx] if idx < len(raw_starts) else ts
                ge = raw_ends[idx] if idx < len(raw_ends) else None

                # Effective execution start: align earlier streamed calls to batch_exec_start
                # when that does not exceed their Completed At timestamp.
                if batch_exec_start is not None and (ge is None or batch_exec_start <= ge):
                    eff_start = batch_exec_start
                else:
                    eff_start = gs if gs is not None else (ts or 0.0)

                m_bg = _BG_TASK_RE.search(content)
                is_daemon = False
                if isinstance(targs, dict):
                    raw_d = targs.get("IsDaemon")
                    is_daemon = str(raw_d).strip().lower() == "true"
                if not is_daemon and m_bg and any(k in raw_summary.lower() for k in ("kern-serve", "kern server")):
                    is_daemon = True

                eff_end = ge if (ge is not None and ge >= eff_start) else eff_start

                # Close background task when cancelled via manage_task(Action="kill")
                m_can = _TASK_CANCELLED_RE.search(content)
                if m_can and m_can.group(1) in bg_tasks:
                    btr = bg_tasks.pop(m_can.group(1))
                    close_ts = ge or eff_end or eff_start
                    if close_ts > btr.end_ts:
                        btr.end_ts = close_ts
                        btr.duration_s = max(0.0, btr.end_ts - btr.start_ts)
                elif tname == "manage_task" and isinstance(targs, dict):
                    act = unquote_agy_arg(targs.get("Action")).lower()
                    mtid = unquote_agy_arg(targs.get("TaskId"))
                    if mtid in bg_tasks:
                        btr = bg_tasks[mtid]
                        close_ts = ge or eff_end or eff_start
                        if close_ts > btr.end_ts:
                            btr.end_ts = close_ts
                            btr.duration_s = max(0.0, btr.end_ts - btr.start_ts)
                        if act == "kill" or re.search(r"Status:\s*(DONE|COMPLETED|FAILED|CANCELLED|KILLED|EXITED)", content, re.I):
                            bg_tasks.pop(mtid, None)

                if eff_start > 0:
                    timestamps.append(eff_start)
                if eff_end > 0:
                    timestamps.append(eff_end)
                dur = max(0.0, eff_end - eff_start)
                failed, rc = detect_exit_code(content)
                cat = classify_tool(tname, raw_summary)
                tr = ToolRec(
                    start_ts=eff_start,
                    end_ts=eff_end,
                    duration_s=dur,
                    tool_name=tname,
                    category=cat,
                    summary=clip(raw_summary, 110),
                    failed=failed,
                    exit_code=rc,
                    is_daemon=is_daemon,
                    gpu_lock_wait_s=0.0 if tname == "manage_task" else extract_gpu_lock_wait(content),
                )
                sess.tools.append(tr)
                if m_bg:
                    bg_tasks[m_bg.group(1)] = tr

            if batch_triggers:
                last_trigger = "; ".join(batch_triggers[:2])
            i = j
            continue

        i += 1

    if not timestamps or (not sess.turns and not sess.tools):
        return None
    sess.start_ts = min(timestamps)
    sess.end_ts = max(timestamps)
    return sess


def collect_agy_sessions(
    agy_home: Path,
    repo: Path | None,
    *,
    role_prefix: str = "main",
    session_ids: set[str] | None = None,
    window: tuple[float | None, float | None] = (None, None),
) -> list[SessionTrace]:
    brain_dir = agy_home / "brain"
    if not brain_dir.is_dir():
        return []

    summaries: dict[str, dict[str, Any]] = {}
    db_path = agy_home / "conversation_summaries.db"
    if db_path.is_file():
        try:
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            con.row_factory = sqlite3.Row
            for row in con.execute(
                "SELECT conversation_id, workspace_uris, parent_conversation_id, title FROM conversation_summaries"
            ):
                summaries[str(row["conversation_id"])] = dict(row)
            con.close()
        except sqlite3.Error:
            pass

    target_real = str(repo.resolve()) if repo is not None else None
    matched_ids: set[str] = set()
    if session_ids:
        all_cids = set(summaries.keys())
        for child in brain_dir.iterdir():
            if child.is_dir():
                all_cids.add(child.name)
        for full_cid in all_cids:
            if any(full_cid.startswith(pref) for pref in session_ids):
                matched_ids.add(full_cid)
    elif target_real is not None:
        for cid, meta in summaries.items():
            raw_uris = meta.get("workspace_uris") or ""
            try:
                uris = json.loads(raw_uris) if isinstance(raw_uris, str) else []
            except json.JSONDecodeError:
                uris = []
            for u in uris:
                if not isinstance(u, str):
                    continue
                upath = u[7:] if u.startswith("file://") else u
                if upath.rstrip("/") == target_real or os.path.realpath(upath) == target_real:
                    matched_ids.add(cid)
                    break
        # Fallback if db didn't record it: check cache/last_conversations.json
        last_map = agy_home / "cache" / "last_conversations.json"
        if last_map.is_file():
            try:
                m = json.loads(last_map.read_text(encoding="utf-8"))
                if isinstance(m, dict):
                    for k, v in m.items():
                        if k.rstrip("/") == target_real or os.path.realpath(k) == target_real:
                            matched_ids.add(str(v))
            except (OSError, ValueError):
                pass
    else:
        # Collect every brain directory (e.g. inside an hmz isolated epic)
        for child in brain_dir.iterdir():
            if child.is_dir() and (child / ".system_generated" / "logs" / "transcript.jsonl").is_file():
                matched_ids.add(child.name)

    # Pull in descendant subagents linked via parent_conversation_id
    frontier = set(matched_ids)
    while frontier:
        nxt = {
            cid
            for cid, meta in summaries.items()
            if (meta.get("parent_conversation_id") or "") in frontier and cid not in matched_ids
        }
        matched_ids |= nxt
        frontier = nxt

    out: list[SessionTrace] = []
    for cid in sorted(matched_ids):
        tf = brain_dir / cid / ".system_generated" / "logs" / "transcript.jsonl"
        if not tf.is_file():
            continue
        parent = (summaries.get(cid, {}).get("parent_conversation_id") or "").strip()
        role = role_prefix if not parent else (f"{role_prefix}:subagent" if role_prefix != "main" else "subagent")
        st = parse_agy_transcript(
            tf,
            role=role,
            session_id=cid,
            parent_key=f"agy:{parent}" if parent else None,
            window=window,
        )
        if st is not None:
            out.append(st)
    return out


# ---------------------------------------------------------------------------
# Harness Collector 2: Claude Code (`claude`)
# ---------------------------------------------------------------------------

def _claude_tool_summary(name: str, inp: Any) -> str:
    if isinstance(inp, dict):
        for k in ("command", "file_path", "path", "pattern", "description", "prompt", "query"):
            if inp.get(k):
                return str(inp[k])
        return json.dumps(inp, ensure_ascii=False)
    return str(inp or "")


def _claude_content_text(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts: list[str] = []
        for item in val:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(val or "")


def parse_claude_transcript(
    path: Path,
    *,
    role: str,
    session_id: str,
    parent_key: str | None = None,
    window: tuple[float | None, float | None] = (None, None),
) -> SessionTrace | None:
    if not path.is_file():
        return None
    w_start, w_end = window
    sess = SessionTrace(
        key=f"claude:{session_id}",
        role=role,
        backend="claude",
        session_id=session_id,
        log_path=str(path),
        parent_key=parent_key,
    )

    timestamps: list[float] = []
    prev_ts: float | None = None
    last_trigger = ""
    # Deduplicate assistant usage by message.id / requestId / requestRef
    seen_req_turns: dict[str, TurnRec] = {}
    pending_tools: dict[str, ToolRec] = {}

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            r = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(r, dict):
            continue

        ts = parse_iso(r.get("timestamp"))
        if ts is None:
            continue
        if w_start is not None and ts < w_start:
            continue
        if w_end is not None and ts > w_end:
            continue
        timestamps.append(ts)
        kind = r.get("type", "")

        if kind == "system":
            sub = str(r.get("subtype") or "")
            if "compact" in sub.lower() or r.get("compactMetadata"):
                sess.compactions += 1
            prev_ts = ts
            continue

        msg = r.get("message") if isinstance(r.get("message"), dict) else {}
        content = msg.get("content")
        blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []

        if kind == "user":
            has_tool_res = any(b.get("type") == "tool_result" for b in blocks)
            tur = r.get("toolUseResult") if isinstance(r.get("toolUseResult"), dict) else {}
            tur_extra = "\n".join(
                str(tur.get(k) or "") for k in ("stderr", "stdout") if tur.get(k)
            )
            tur_interrupted = bool(tur.get("interrupted"))
            if has_tool_res:
                trig_parts: list[str] = []
                for b in blocks:
                    if b.get("type") != "tool_result":
                        continue
                    tid = str(b.get("tool_use_id") or "")
                    tr = pending_tools.pop(tid, None)
                    if tr is not None:
                        tr.end_ts = max(tr.start_ts, ts)
                        tr.duration_s = tr.end_ts - tr.start_ts
                        is_err = bool(b.get("is_error")) or tur_interrupted
                        res_text = _claude_content_text(b.get("content"))
                        combined = f"{res_text}\n{tur_extra}" if tur_extra else res_text
                        f2, rc = detect_exit_code(combined)
                        tr.failed = is_err or f2
                        tr.exit_code = rc
                        tr.gpu_lock_wait_s = max(tr.gpu_lock_wait_s, extract_gpu_lock_wait(combined))
                        trig_parts.append(f"{tr.tool_name}({clip(tr.summary, 45)})")
                if trig_parts:
                    last_trigger = "; ".join(trig_parts[:2])
            else:
                txt = _claude_content_text(content)
                last_trigger = "user_input: " + clip(txt, 70)
            prev_ts = ts
            continue

        if kind == "assistant":
            model = msg.get("model")
            if not sess.model and isinstance(model, str) and not model.startswith("<"):
                sess.model = model
            req_id = str(r.get("requestId") or msg.get("id") or r.get("requestRef") or r.get("uuid") or ts)
            usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
            uncached = int(usage.get("input_tokens") or 0) + int(usage.get("cache_creation_input_tokens") or 0)
            cache_rd = int(usage.get("cache_read_input_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)

            think_ms = r.get("thinkingDurationMs")
            if req_id not in seen_req_turns:
                dur = 0.0
                if isinstance(think_ms, (int, float)) and think_ms > 0:
                    dur = float(think_ms) / 1000.0
                elif prev_ts is not None and ts >= prev_ts and (ts - prev_ts) <= 600.0:
                    dur = ts - prev_ts
                turn = TurnRec(
                    ts=prev_ts if (prev_ts is not None and dur > 0 and ts >= prev_ts) else ts,
                    duration_s=dur,
                    uncached_input=uncached,
                    cache_read=cache_rd,
                    output=out_tok,
                    trigger_summary=last_trigger,
                )
                seen_req_turns[req_id] = turn
                sess.turns.append(turn)
            else:
                # Update with final usage counts & end timestamp as multi-block assistant items stream
                turn = seen_req_turns[req_id]
                turn.uncached_input = max(turn.uncached_input, uncached)
                turn.cache_read = max(turn.cache_read, cache_rd)
                turn.output = max(turn.output, out_tok)
                if isinstance(think_ms, (int, float)) and think_ms > 0:
                    turn.duration_s = max(turn.duration_s, float(think_ms) / 1000.0)
                elif ts >= turn.ts and (ts - turn.ts) <= 600.0:
                    turn.duration_s = max(turn.duration_s, ts - turn.ts)

            for b in blocks:
                if b.get("type") == "tool_use":
                    tid = str(b.get("id") or "")
                    tname = str(b.get("name") or "tool")
                    summ = _claude_tool_summary(tname, b.get("input"))
                    tr = ToolRec(
                        start_ts=ts,
                        end_ts=ts,
                        duration_s=0.0,
                        tool_name=tname,
                        category=classify_tool(tname, summ),
                        summary=clip(summ, 110),
                    )
                    pending_tools[tid] = tr
                    sess.tools.append(tr)
            prev_ts = ts

    if not timestamps or (not sess.turns and not sess.tools):
        return None
    sess.start_ts = min(timestamps)
    sess.end_ts = max(timestamps)
    return sess


def collect_claude_sessions(
    claude_home: Path,
    repo: Path | None,
    *,
    role_prefix: str = "main",
    session_ids: set[str] | None = None,
    window: tuple[float | None, float | None] = (None, None),
) -> list[SessionTrace]:
    projects = claude_home / "projects"
    if not projects.is_dir():
        return []
    folder = "*" if repo is None else repo_slug(repo)
    out: list[SessionTrace] = []
    for p in sorted(projects.glob(f"{folder}/*.jsonl")):
        sid = p.stem
        if session_ids and not any(sid.startswith(x) for x in session_ids):
            continue
        st = parse_claude_transcript(p, role=role_prefix, session_id=sid, window=window)
        if st is not None:
            out.append(st)
        # Subagents under <slug>/<sid>/subagents/**/*.jsonl
        sub_root = p.with_suffix("") / "subagents"
        if sub_root.is_dir():
            for sp in sorted(sub_root.rglob("*.jsonl")):
                if sp.name == "journal.jsonl":
                    continue
                sub_role = f"{role_prefix}:subagent" if role_prefix != "main" else "subagent"
                meta_p = sp.with_suffix(".meta.json")
                if meta_p.is_file():
                    try:
                        m = json.loads(meta_p.read_text(encoding="utf-8", errors="replace"))
                        if m.get("agentType"):
                            sub_role = f"subagent:{m['agentType']}"
                    except (OSError, ValueError):
                        pass
                sst = parse_claude_transcript(
                    sp,
                    role=sub_role,
                    session_id=f"{sid}:{sp.stem}",
                    parent_key=f"claude:{sid}",
                    window=window,
                )
                if sst is not None:
                    out.append(sst)
    return out


# ---------------------------------------------------------------------------
# Harness Collector 3: OpenAI Codex CLI (`codex`)
# ---------------------------------------------------------------------------

def _codex_tool_summary(name: str, raw: Any) -> str:
    parsed = raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return raw
    if isinstance(parsed, dict):
        for k in ("cmd", "command", "file_path", "path", "input", "query", "task_name"):
            if parsed.get(k):
                return str(parsed[k])
        return json.dumps(parsed, ensure_ascii=False)
    return str(parsed or "")


def parse_codex_rollout(
    path: Path,
    *,
    role: str,
    session_id: str,
    parent_key: str | None = None,
    window: tuple[float | None, float | None] = (None, None),
) -> SessionTrace | None:
    if not path.is_file():
        return None
    w_start, w_end = window
    sess = SessionTrace(
        key=f"codex:{session_id}",
        role=role,
        backend="codex",
        session_id=session_id,
        log_path=str(path),
        parent_key=parent_key,
    )

    timestamps: list[float] = []
    prev_ts: float | None = None
    last_trigger = ""
    pending_tools: dict[str, ToolRec] = {}
    seen_resp_ids: set[str] = set()
    last_total_usage: Any = None
    has_token_usage_records = False
    pending_llm_dur = 0.0
    pending_llm_start: float | None = None

    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    recs: list[dict[str, Any]] = []
    for line in raw_lines:
        s = line.strip()
        if not s:
            continue
        try:
            d = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict):
            recs.append(d)
            if d.get("type") == "token_usage_record":
                has_token_usage_records = True

    for r in recs:
        ts = parse_iso(r.get("timestamp"))
        if ts is None:
            continue
        if w_start is not None and ts < w_start:
            continue
        if w_end is not None and ts > w_end:
            continue
        timestamps.append(ts)
        kind = r.get("type", "")
        payload = r.get("payload") if isinstance(r.get("payload"), dict) else {}
        ptype = payload.get("type", "")

        if kind == "turn_context":
            if not sess.model and payload.get("model"):
                sess.model = str(payload["model"])
            prev_ts = ts
            continue

        if kind == "compacted" or ptype == "context_compacted":
            sess.compactions += 1
            prev_ts = ts
            continue

        if ptype == "user_message" or (
            kind == "event_msg" and ptype == "item_completed"
            and isinstance(payload.get("item"), dict) and payload["item"].get("type") == "UserMessage"
        ):
            last_trigger = "user_input"
            prev_ts = ts
            pending_llm_dur = 0.0
            pending_llm_start = ts
            continue

        if ptype in ("reasoning", "agent_reasoning", "agent_message") or (
            ptype == "message" and payload.get("role") == "assistant"
        ):
            if prev_ts is not None and ts >= prev_ts and (ts - prev_ts) <= 600.0:
                if pending_llm_start is None:
                    pending_llm_start = prev_ts
                pending_llm_dur += (ts - prev_ts)
            prev_ts = ts
            continue

        if ptype in ("function_call", "custom_tool_call"):
            if prev_ts is not None and ts >= prev_ts and not pending_tools and (ts - prev_ts) <= 600.0:
                if pending_llm_start is None:
                    pending_llm_start = prev_ts
                pending_llm_dur += (ts - prev_ts)
            tname = str(payload.get("name") or "tool")
            raw_in = payload.get("arguments") if ptype == "function_call" else payload.get("input")
            summ = _codex_tool_summary(tname, raw_in)
            cid = str(payload.get("call_id") or f"call-{len(sess.tools)}")
            tr = ToolRec(
                start_ts=ts,
                end_ts=ts,
                duration_s=0.0,
                tool_name=tname,
                category=classify_tool(tname, summ),
                summary=clip(summ, 110),
            )
            pending_tools[cid] = tr
            sess.tools.append(tr)
            prev_ts = ts
            continue

        if ptype in ("function_call_output", "custom_tool_call_output"):
            cid = str(payload.get("call_id") or "")
            tr = pending_tools.pop(cid, None)
            if tr is not None:
                tr.end_ts = max(tr.start_ts, ts)
                tr.duration_s = tr.end_ts - tr.start_ts
                out_txt = str(payload.get("output") or "")
                tr.failed, tr.exit_code = detect_exit_code(out_txt)
                tr.gpu_lock_wait_s = max(tr.gpu_lock_wait_s, extract_gpu_lock_wait(out_txt))
                last_trigger = f"{tr.tool_name}({clip(tr.summary, 45)})"
            prev_ts = ts
            continue

        if ptype == "patch_apply_end":
            dur = max(0.0, ts - prev_ts) if prev_ts is not None else 0.0
            changes = payload.get("changes") if isinstance(payload.get("changes"), dict) else {}
            sess.tools.append(
                ToolRec(
                    start_ts=prev_ts or ts,
                    end_ts=ts,
                    duration_s=dur,
                    tool_name="apply_patch",
                    category="code_io",
                    summary=clip(", ".join(changes.keys()) or "patch", 110),
                    failed=(payload.get("success") is False),
                )
            )
            prev_ts = ts
            continue

        # Token accounting (OpenAI input_tokens INCLUDES cached_input_tokens!)
        if kind == "token_usage_record":
            rid = str(payload.get("response_id") or f"rec-{ts}")
            if rid not in seen_resp_ids:
                seen_resp_ids.add(rid)
                u = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
                raw_in = int(u.get("input_tokens") or 0)
                cached = int(u.get("cached_input_tokens") or 0)
                out_tok = int(u.get("output_tokens") or 0)
                sess.turns.append(
                    TurnRec(
                        ts=pending_llm_start or ts,
                        duration_s=pending_llm_dur,
                        uncached_input=max(0, raw_in - cached),
                        cache_read=cached,
                        output=out_tok,
                        trigger_summary=last_trigger,
                    )
                )
                pending_llm_dur = 0.0
                pending_llm_start = None
            continue

        if not has_token_usage_records and kind == "event_msg" and ptype == "token_count":
            info = payload.get("info") if isinstance(payload.get("info"), dict) else {}
            u = info.get("last_token_usage")
            tot = info.get("total_token_usage")
            if isinstance(u, dict) and (tot is None or tot != last_total_usage):
                last_total_usage = tot
                raw_in = int(u.get("input_tokens") or 0)
                cached = int(u.get("cached_input_tokens") or 0)
                out_tok = int(u.get("output_tokens") or 0)
                sess.turns.append(
                    TurnRec(
                        ts=pending_llm_start or ts,
                        duration_s=pending_llm_dur,
                        uncached_input=max(0, raw_in - cached),
                        cache_read=cached,
                        output=out_tok,
                        trigger_summary=last_trigger,
                    )
                )
                pending_llm_dur = 0.0
                pending_llm_start = None

    if not timestamps or (not sess.turns and not sess.tools):
        return None
    sess.start_ts = min(timestamps)
    sess.end_ts = max(timestamps)
    return sess


def collect_codex_sessions(
    codex_home: Path,
    repo: Path | None,
    *,
    role_prefix: str = "main",
    session_ids: set[str] | None = None,
    window: tuple[float | None, float | None] = (None, None),
) -> list[SessionTrace]:
    metas: dict[str, tuple[Path, dict[str, Any]]] = {}
    for sub in ("sessions", "archived_sessions"):
        base = codex_home / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("rollout-*.jsonl")):
            try:
                with p.open("r", encoding="utf-8", errors="replace") as fh:
                    head = fh.readline()
                rec = json.loads(head)
            except (OSError, ValueError):
                continue
            if rec.get("type") != "session_meta":
                continue
            pl = rec.get("payload") if isinstance(rec.get("payload"), dict) else {}
            sid = str(pl.get("id") or pl.get("session_id") or p.stem)
            metas[sid] = (p, pl)

    if session_ids:
        kept = {sid for sid in metas if any(sid.startswith(x) for x in session_ids)}
    elif repo is not None:
        repo_res = repo.resolve()
        exclude_roots = (
            (repo_res / ".kern" / "optimize" / "lanes").resolve(),
            (repo_res / ".kern" / "explore").resolve(),
            (repo_res / ".kern" / "integrate").resolve(),
        )
        kept = set()
        for sid, (_, pl) in metas.items():
            cwd = pl.get("cwd")
            if not cwd:
                continue
            cwd_res = Path(str(cwd)).resolve()
            if cwd_res == repo_res:
                kept.add(sid)
            elif repo_res in cwd_res.parents and not any(
                ex == cwd_res or ex in cwd_res.parents for ex in exclude_roots
            ):
                kept.add(sid)
    else:
        kept = set(metas.keys())

    # Pull in descendant subagents linked via parent_thread_id regardless of subagent cwd
    frontier = set(kept)
    while frontier:
        nxt = {
            sid
            for sid, (_, pl) in metas.items()
            if pl.get("parent_thread_id") in frontier and sid not in kept
        }
        kept |= nxt
        frontier = nxt
    metas = {sid: v for sid, v in metas.items() if sid in kept}

    out: list[SessionTrace] = []
    for sid, (p, pl) in sorted(metas.items()):
        parent = pl.get("parent_thread_id")
        role = role_prefix if not parent else (
            f"subagent:{pl.get('agent_nickname') or pl.get('agent_path') or 'thread'}"
        )
        st = parse_codex_rollout(
            p,
            role=role,
            session_id=sid,
            parent_key=f"codex:{parent}" if isinstance(parent, str) and parent != sid else None,
            window=window,
        )
        if st is not None:
            out.append(st)
    return out


# ---------------------------------------------------------------------------
# Collector 4: `hmz` Multi-Lane Epics
# ---------------------------------------------------------------------------

def collect_hmz_lanes(
    repo: Path,
    hmz_home: Path,
    *,
    window: tuple[float | None, float | None] = (None, None),
) -> list[SessionTrace]:
    epics_root = hmz_home / "epics"
    lanes_dir = repo / ".kern" / "optimize" / "lanes"
    if not epics_root.is_dir() or not lanes_dir.is_dir():
        return []

    out: list[SessionTrace] = []
    for lane_dir in sorted(lanes_dir.iterdir()):
        lane_repo = lane_dir / "repo"
        if not lane_repo.is_dir():
            continue
        lane_name = lane_dir.name
        slug = repo_slug(lane_repo)
        lane_epic_dir = epics_root / slug
        if not lane_epic_dir.is_dir():
            continue
        for run_dir in sorted(lane_epic_dir.iterdir()):
            ej = run_dir / "epic.jsonl"
            if not ej.is_file():
                continue
            opened_entries: list[tuple[str, str, str]] = []
            for line in ej.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("event") == "opened":
                    opened_entries.append((
                        str(d.get("backend") or ""),
                        str(d.get("where") or ""),
                        str(d.get("session") or ""),
                    ))
            for backend, where, sid in opened_entries:
                sess_home = run_dir / where
                if not sess_home.is_dir():
                    continue
                role = f"lane:{lane_name}"
                if backend == "agy":
                    out.extend(
                        collect_agy_sessions(
                            sess_home, None, role_prefix=role, session_ids={sid} if sid else None, window=window
                        )
                    )
                elif backend == "claude":
                    out.extend(
                        collect_claude_sessions(
                            sess_home, None, role_prefix=role, session_ids={sid} if sid else None, window=window
                        )
                    )
                elif backend == "codex":
                    out.extend(
                        collect_codex_sessions(
                            sess_home, None, role_prefix=role, session_ids={sid} if sid else None, window=window
                        )
                    )
    return out


def collect_explore_worktrees(
    repo: Path,
    mode: str,
    topic: str,
    *,
    harness: str,
    agy_home: Path,
    claude_home: Path,
    codex_home: Path,
    window: tuple[float | None, float | None] = (None, None),
) -> list[SessionTrace]:
    """Collect agent sessions run inside `.kern/{explore,integrate}/<topic>/{worktree,lanes/*}`
    (including lanes recorded in `state.json` whose worktree was already cleaned up).
    """
    root_dir = repo / ".kern" / ("integrate" if mode == "integrate" else "explore")
    if not root_dir.is_dir():
        return []
    topic_dirs = [root_dir / topic] if topic else sorted(p for p in root_dir.iterdir() if p.is_dir())
    targets: dict[Path, str] = {}
    for tdir in topic_dirs:
        if not tdir.is_dir():
            continue
        wt_main = (tdir / "worktree").resolve()
        if wt_main.is_dir():
            targets[wt_main] = f"track:{tdir.name}"
        lanes_dir = tdir / "lanes"
        if lanes_dir.is_dir():
            for lane_dir in sorted(p for p in lanes_dir.iterdir() if p.is_dir()):
                targets[lane_dir.resolve()] = f"lane:{lane_dir.name}"
        st_path = tdir / "state.json"
        if st_path.is_file():
            try:
                data = json.loads(st_path.read_text(encoding="utf-8", errors="replace"))
            except ValueError:
                data = None
            if isinstance(data, dict):
                lanes_map = data.get("lanes")
                if isinstance(lanes_map, dict):
                    for lname, linfo in lanes_map.items():
                        if isinstance(linfo, dict) and linfo.get("worktree"):
                            raw_wt = Path(str(linfo["worktree"]))
                            resolved_wt = raw_wt.resolve() if raw_wt.is_absolute() else (repo / raw_wt).resolve()
                            targets.setdefault(resolved_wt, f"lane:{lname}")

    out: list[SessionTrace] = []
    for target_dir, role in sorted(targets.items(), key=lambda kv: kv[1]):
        if harness in ("auto", "agy"):
            out.extend(collect_agy_sessions(agy_home, target_dir, role_prefix=role, window=window))
        if harness in ("auto", "claude"):
            out.extend(collect_claude_sessions(claude_home, target_dir, role_prefix=role, window=window))
        if harness in ("auto", "codex"):
            out.extend(collect_codex_sessions(codex_home, target_dir, role_prefix=role, window=window))
    return out


def explore_state_meta(repo: Path, mode: str, topic: str) -> tuple[float | None, float | None, str]:
    """Read optional start/end timestamps and branch ref from `.kern/{explore,integrate}/<topic>/state.json`."""
    base = repo / ".kern" / ("integrate" if mode == "integrate" else "explore")
    if not base.is_dir():
        return None, None, ""
    candidates: list[Path] = []
    if topic:
        st = base / topic / "state.json"
        if st.is_file():
            candidates.append(st)
    else:
        candidates = sorted(p / "state.json" for p in base.iterdir() if p.is_dir() and (p / "state.json").is_file())
    starts: list[float] = []
    ends: list[float] = []
    branch = ""
    for st_path in candidates:
        try:
            data = json.loads(st_path.read_text(encoding="utf-8", errors="replace"))
        except ValueError:
            continue
        if not isinstance(data, dict):
            continue
        for key in ("created_at", "started_at"):
            ts = parse_iso(data.get(key))
            if ts is not None:
                starts.append(ts)
        for key in ("completed_at", "updated_at"):
            ts = parse_iso(data.get(key))
            if ts is not None:
                ends.append(ts)
        if not branch:
            branch = str(data.get("integrate_branch" if mode == "integrate" else "explore_branch") or "")
    return (min(starts) if starts else None), (max(ends) if ends else None), branch


# ---------------------------------------------------------------------------
# Harness-agnostic `.kern/optimize/events.jsonl` & `git log` analysis
# ---------------------------------------------------------------------------

def analyze_optimize_events(repo: Path) -> dict[str, Any] | None:
    odir = repo / ".kern" / "optimize"
    ev_path = odir / "events.jsonl"
    if not ev_path.is_file():
        return None

    events: list[dict[str, Any]] = []
    for line in ev_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            events.append(json.loads(s))
        except ValueError:
            continue
    if not events:
        return None

    first_ts = parse_iso(events[0].get("ts")) or 0.0
    last_ts = parse_iso(events[-1].get("ts")) or first_ts

    submitted_at: dict[str, float] = {}
    land_started: dict[str, tuple[float, str, str]] = {}
    landings: list[dict[str, Any]] = []
    interrupted_by_lane: dict[str, int] = defaultdict(int)
    quota_pauses = 0
    reject_reasons: dict[str, int] = defaultdict(int)

    for ev in events:
        etype = ev.get("type", "")
        ts = parse_iso(ev.get("ts")) or 0.0
        if etype == "submission_enqueued":
            sid = str(ev.get("id") or ev.get("submission_id") or "")
            if sid:
                submitted_at[sid] = ts
        elif etype == "land_start":
            sid = str(ev.get("submission_id") or "")
            land_started[sid] = (ts, str(ev.get("lane") or ""), str(ev.get("sha") or ""))
        elif etype in ("land_pass", "land_reject"):
            sid = str(ev.get("submission_id") or "")
            start_ts, lane, sha = land_started.pop(sid, (ts, str(ev.get("lane") or ""), str(ev.get("sha") or "")))
            dur = max(0.0, ts - start_ts)
            q_wait = max(0.0, start_ts - submitted_at[sid]) if sid in submitted_at else None
            reason = "pass" if etype == "land_pass" else str(ev.get("reason") or "rejected")
            if etype == "land_reject":
                key = reason.split("(", 1)[0].strip() or reason
                reject_reasons[key] += 1
            landings.append({
                "id": sid,
                "lane": lane,
                "sha": sha[:8],
                "verdict": "landed" if etype == "land_pass" else "rejected",
                "duration_s": dur,
                "queue_wait_s": q_wait,
                "delta_pct": ev.get("delta_pct"),
                "reason": reason,
                "ended_ts": ts,
            })
        elif etype in ("lane_interrupted", "lane_interrupted_reconcile"):
            interrupted_by_lane[str(ev.get("lane") or "unknown")] += 1
        elif etype == "lane_paused_quota":
            quota_pauses += 1

    wall_s = max(0.0, last_ts - first_ts)
    land_total_s = sum(x["duration_s"] for x in landings)
    land_pass_s = sum(x["duration_s"] for x in landings if x["verdict"] == "landed")
    land_reject_s = sum(x["duration_s"] for x in landings if x["verdict"] == "rejected")
    q_waits = [x["queue_wait_s"] for x in landings if x["queue_wait_s"] is not None]

    state_meta: dict[str, Any] = {}
    st_path = odir / "state.json"
    if st_path.is_file():
        try:
            st = json.loads(st_path.read_text(encoding="utf-8"))
            state_meta = {
                "run_id": st.get("run_id"),
                "phase": st.get("phase"),
                "baseline_score_ms": st.get("baseline_score_ms"),
                "current_score_ms": st.get("current_score_ms"),
            }
        except (OSError, ValueError):
            pass

    return {
        "first_ts": first_ts,
        "last_ts": last_ts,
        "wall_s": wall_s,
        "state": state_meta,
        "landings": landings,
        "land_total_s": land_total_s,
        "land_pass_s": land_pass_s,
        "land_reject_s": land_reject_s,
        "land_share_pct": (100.0 * land_total_s / wall_s) if wall_s > 0 else 0.0,
        "landed_count": sum(1 for x in landings if x["verdict"] == "landed"),
        "rejected_count": sum(1 for x in landings if x["verdict"] == "rejected"),
        "reject_reasons": dict(reject_reasons),
        "queue_wait_samples": len(q_waits),
        "avg_queue_wait_s": (sum(q_waits) / len(q_waits)) if q_waits else None,
        "max_queue_wait_s": max(q_waits) if q_waits else None,
        "interrupted_by_lane": dict(interrupted_by_lane),
        "quota_pauses": quota_pauses,
    }


def collect_git_commits(
    repo: Path,
    since_ts: float | None,
    until_ts: float | None,
    *,
    ref: str = "",
) -> list[dict[str, Any]]:
    cmd = ["git", "-C", str(repo), "log"]
    if ref:
        cmd.append(ref)
    cmd.extend(["--reverse", "--format=%H|%ct|%s"])
    if since_ts is not None:
        cmd.append(f"--since={int(since_ts)}")
    if until_ts is not None:
        cmd.append(f"--until={int(until_ts)}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 and ref:
        return collect_git_commits(repo, since_ts, until_ts, ref="")
    if proc.returncode != 0:
        return []
    out: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = line.split("|", 2)
        if len(parts) == 3:
            out.append({"sha": parts[0][:8], "ts": float(parts[1]), "subject": parts[2]})
    return out


# ---------------------------------------------------------------------------
# Aggregation & Markdown rendering
# ---------------------------------------------------------------------------

def build_report(
    *,
    repo: Path,
    mode: str,
    sessions: list[SessionTrace],
    opt_events: dict[str, Any] | None,
    commits: list[dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    # Group sessions by role
    by_role: dict[str, list[SessionTrace]] = defaultdict(list)
    for s in sessions:
        by_role[s.role].append(s)

    def _role_sort_key(r: str) -> tuple[int, str]:
        if r == "main":
            return (0, r)
        if r.startswith("subagent"):
            return (1, r)
        return (2, r)

    role_rows: list[dict[str, Any]] = []
    cat_main: dict[str, float] = defaultdict(float)
    cat_workers: dict[str, float] = defaultdict(float)
    all_tools: list[tuple[str, ToolRec]] = []
    all_turns: list[tuple[str, TurnRec]] = []

    for role in sorted(by_role.keys(), key=_role_sort_key):
        slist = by_role[role]
        active_s = 0.0
        cat_sum: dict[str, float] = defaultdict(float)
        for s in slist:
            act, cats = attribute_session_time(s)
            active_s += act
            for c, v in cats.items():
                cat_sum[c] += v
                if role.startswith("lane:"):
                    cat_workers[c] += v
                else:
                    cat_main[c] += v
            for tc in s.tools:
                all_tools.append((role, tc))
            for tr in s.turns:
                all_turns.append((role, tr))

        uncached = sum(t.uncached_input for s in slist for t in s.turns)
        cache_rd = sum(t.cache_read for s in slist for t in s.turns)
        out_tok = sum(t.output for s in slist for t in s.turns)
        turns_n = sum(len(s.turns) for s in slist)
        tools_n = sum(len(s.tools) for s in slist)
        failed_n = sum(1 for s in slist for tc in s.tools if tc.failed)
        lock_wait_s = sum(tc.gpu_lock_wait_s for s in slist for tc in s.tools if not tc.is_daemon)
        compactions = sum(s.compactions for s in slist)
        api_errors = sum(s.api_errors for s in slist)
        start_ts = min((s.start_ts for s in slist if s.start_ts > 0), default=0.0)
        end_ts = max((s.end_ts for s in slist if s.end_ts > 0), default=0.0)
        backends = sorted({s.backend for s in slist})
        models = sorted({s.model for s in slist if s.model})
        hit_pct = (100.0 * cache_rd / (uncached + cache_rd)) if (uncached + cache_rd) > 0 else 0.0

        role_rows.append({
            "role": role,
            "backends": backends,
            "models": models,
            "sessions": len(slist),
            "session_ids": [s.session_id for s in slist],
            "start_ts": start_ts,
            "end_ts": end_ts,
            "span_s": max(0.0, end_ts - start_ts),
            "active_s": active_s,
            "turns": turns_n,
            "tools": tools_n,
            "failed_tools": failed_n,
            "gpu_lock_wait_s": round(lock_wait_s, 1),
            "uncached_input": uncached,
            "cache_read": cache_rd,
            "cache_hit_pct": round(hit_pct, 2),
            "output": out_tok,
            "compactions": compactions,
            "api_errors": api_errors,
            "categories_s": dict(cat_sum),
        })

    # Overall campaign span
    all_starts = [r["start_ts"] for r in role_rows if r["start_ts"] > 0]
    all_ends = [r["end_ts"] for r in role_rows if r["end_ts"] > 0]
    if opt_events:
        if opt_events["first_ts"] > 0:
            all_starts.append(opt_events["first_ts"])
        if opt_events["last_ts"] > 0:
            all_ends.append(opt_events["last_ts"])
    wall_start = min(all_starts) if all_starts else 0.0
    wall_end = max(all_ends) if all_ends else 0.0
    wall_span_s = max(0.0, wall_end - wall_start)

    tot_uncached = sum(r["uncached_input"] for r in role_rows)
    tot_cache = sum(r["cache_read"] for r in role_rows)
    tot_output = sum(r["output"] for r in role_rows)
    tot_turns = sum(r["turns"] for r in role_rows)
    tot_tools = sum(r["tools"] for r in role_rows)
    tot_failed_tools = sum(r["failed_tools"] for r in role_rows)
    tot_compactions = sum(r["compactions"] for r in role_rows)
    tot_api_errors = sum(r["api_errors"] for r in role_rows)
    tot_hit_pct = (100.0 * tot_cache / (tot_uncached + tot_cache)) if (tot_uncached + tot_cache) > 0 else 0.0

    failed_tool_s = sum(tc.duration_s for _, tc in all_tools if tc.failed and not tc.is_daemon)
    all_tool_s = sum(tc.duration_s for _, tc in all_tools if not tc.is_daemon)
    gpu_lock_wait_s = sum(tc.gpu_lock_wait_s for _, tc in all_tools if not tc.is_daemon)

    slowest_tools = sorted(
        [(r, tc) for r, tc in all_tools if not tc.is_daemon],
        key=lambda x: x[1].duration_s,
        reverse=True,
    )[:12]
    token_spikes = sorted(all_turns, key=lambda x: x[1].uncached_input, reverse=True)[:10]

    payload = {
        "repo": str(repo),
        "mode": mode,
        "wall_start": fmt_ts(wall_start),
        "wall_end": fmt_ts(wall_end),
        "wall_span_s": round(wall_span_s, 1),
        "totals": {
            "sessions": len(sessions),
            "turns": tot_turns,
            "tools": tot_tools,
            "failed_tools": tot_failed_tools,
            "failed_tool_s": round(failed_tool_s, 1),
            "all_tool_s": round(all_tool_s, 1),
            "gpu_lock_wait_s": round(gpu_lock_wait_s, 1),
            "uncached_input": tot_uncached,
            "cache_read": tot_cache,
            "cache_hit_pct": round(tot_hit_pct, 2),
            "output": tot_output,
            "non_cached_total": tot_uncached + tot_output,
            "compactions": tot_compactions,
            "api_errors": tot_api_errors,
        },
        "roles": role_rows,
        "categories_main_s": {k: round(v, 1) for k, v in sorted(cat_main.items(), key=lambda kv: kv[1], reverse=True)},
        "categories_workers_s": {k: round(v, 1) for k, v in sorted(cat_workers.items(), key=lambda kv: kv[1], reverse=True)},
        "optimize_events": opt_events,
        "slowest_tools": [
            {
                "role": role,
                "ts": fmt_ts(tc.start_ts),
                "duration_s": round(tc.duration_s, 1),
                "category": tc.category,
                "tool": tc.tool_name,
                "failed": tc.failed,
                "exit_code": tc.exit_code,
                "summary": tc.summary,
            }
            for role, tc in slowest_tools
        ],
        "token_spikes": [
            {
                "role": role,
                "ts": fmt_ts(tr.ts),
                "uncached_input": tr.uncached_input,
                "cache_read": tr.cache_read,
                "output": tr.output,
                "trigger": tr.trigger_summary,
            }
            for role, tr in token_spikes
        ],
        "commits": commits,
    }

    # Render concise Markdown report
    lines: list[str] = []
    lines.append(f"# Agent Trace & Efficiency Telemetry (`{repo.name}` / `{mode}`)")
    lines.append("")
    lines.append(f"- **Window (UTC)**: `{fmt_ts(wall_start)}` → `{fmt_ts(wall_end)}` (**{fmt_dur(wall_span_s)}** wall-clock)")
    lines.append(
        f"- **Sessions analyzed**: `{len(sessions)}` "
        f"(backends: `{', '.join(sorted({s.backend for s in sessions})) or 'none (events/git only)'}`)"
    )
    lines.append(
        f"- **Token totals**: Uncached Input `{fmt_tok(tot_uncached)}` + Output `{fmt_tok(tot_output)}` "
        f"= **`{fmt_tok(tot_uncached + tot_output)}` non-cached** "
        f"(Cache Read `{fmt_tok(tot_cache)}`, hit rate `{tot_hit_pct:.2f}%`, compactions `{tot_compactions}`, API errors `{tot_api_errors}`)"
    )
    if tot_tools > 0:
        fail_pct = (100.0 * failed_tool_s / all_tool_s) if all_tool_s > 0 else 0.0
        lines.append(
            f"- **Tool calls**: `{tot_tools}` total, `{tot_failed_tools}` failed "
            f"(`{fmt_dur(failed_tool_s)}` / `{fail_pct:.1f}%` of cumulative tool time)"
            + (f"; observed `gpu_lock` wait: **`{fmt_dur(gpu_lock_wait_s)}`**" if gpu_lock_wait_s > 0 else "")
        )
    lines.append("")

    sec_num = 0

    # Session / lane table
    if role_rows:
        sec_num += 1
        has_lock_wait = any(r["gpu_lock_wait_s"] > 0 for r in role_rows)
        lines.append(f"## {sec_num}. Session & Lane Breakdown")
        lines.append("")
        if has_lock_wait:
            lines.append("| Role / Lane | Harness / Model | Sess | Active Time | Lock Wait | Turns | Tools (Fail) | Uncached In | Cache Read (Hit%) | Output | Compacts |")
            lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        else:
            lines.append("| Role / Lane | Harness / Model | Sess | Active Time | Turns | Tools (Fail) | Uncached In | Cache Read (Hit%) | Output | Compacts |")
            lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in role_rows:
            hm = f"{','.join(r['backends'])} / {','.join(r['models']) or '-'}"
            lw_col = f" {fmt_dur(r['gpu_lock_wait_s'])} |" if has_lock_wait else ""
            lines.append(
                f"| `{r['role']}` | {hm} | {r['sessions']} | {fmt_dur(r['active_s'])} |{lw_col} {r['turns']} | "
                f"{r['tools']} ({r['failed_tools']}) | {fmt_tok(r['uncached_input'])} | "
                f"{fmt_tok(r['cache_read'])} ({r['cache_hit_pct']:.1f}%) | {fmt_tok(r['output'])} | {r['compactions']} |"
            )
        lines.append("")

    # 2. Time Attribution Breakdown
    def _emit_cat_block(title: str, pie_title: str, cats: dict[str, float]) -> None:
        total_c = sum(cats.values())
        if total_c <= 0:
            return
        lines.append(f"### {title} (Active total: {fmt_dur(total_c)})")
        lines.append("")
        lines.append("| Category | Time | Share | Bar |")
        lines.append("| --- | ---: | ---: | --- |")
        ranked = sorted(cats.items(), key=lambda kv: kv[1], reverse=True)
        for cat, sec in ranked:
            pct = 100.0 * sec / total_c
            bars = "█" * max(1, int(round(pct / 4.0))) if pct >= 1.0 else "▏"
            lines.append(f"| {CATEGORY_LABELS.get(cat, cat)} | {fmt_dur(sec)} | {pct:.1f}% | `{bars}` |")
        lines.append("")
        lines.append("```mermaid")
        lines.append(f"pie title {pie_title}")
        for cat, sec in ranked:
            pct = 100.0 * sec / total_c
            if pct >= 0.5:
                lines.append(f'    "{CATEGORY_LABELS.get(cat, cat)}" : {round(sec / 60.0, 2)}')
        lines.append("```")
        lines.append("")

    if cat_main or cat_workers:
        sec_num += 1
        lines.append(f"## {sec_num}. Time Attribution (Non-Overlapping Active Wall-Clock)")
        lines.append("")
        if cat_main:
            _emit_cat_block("Main / Orchestrator (+ Subagents)", "Main and Subagents Time Share in Minutes", cat_main)
        if cat_workers:
            _emit_cat_block("Worker Lanes (Aggregated)", "Worker Lanes Time Share in Minutes", cat_workers)

    # Optimize pipeline metrics (harness-agnostic)
    if opt_events:
        sec_num += 1
        lines.append(f"## {sec_num}. Optimize Pipeline & Landing Serialization (`events.jsonl`)")
        lines.append("")
        lines.append(
            f"- **Campaign wall-clock**: `{fmt_dur(opt_events['wall_s'])}` "
            f"(`{fmt_ts(opt_events['first_ts'])}` → `{fmt_ts(opt_events['last_ts'])}`)"
        )
        lines.append(
            f"- **Landings**: `{opt_events['landed_count']}` landed (`{fmt_dur(opt_events['land_pass_s'])}`), "
            f"`{opt_events['rejected_count']}` rejected (`{fmt_dur(opt_events['land_reject_s'])}`), "
            f"total `optctl land` GPU-serialized time = **`{fmt_dur(opt_events['land_total_s'])}` ({opt_events['land_share_pct']:.1f}% of wall-clock)**"
        )
        if opt_events["avg_queue_wait_s"] is not None:
            qn = opt_events.get("queue_wait_samples", 0)
            lines.append(
                f"- **Queue wait (`submitted -> land_start`, n={qn})**: avg `{fmt_dur(opt_events['avg_queue_wait_s'])}`, "
                f"max `{fmt_dur(opt_events['max_queue_wait_s'])}`"
            )
        if opt_events["reject_reasons"]:
            rr = ", ".join(f"`{k}`: {v}" for k, v in sorted(opt_events["reject_reasons"].items(), key=lambda kv: kv[1], reverse=True))
            lines.append(f"- **Rejection causes**: {rr}")
        if opt_events["interrupted_by_lane"] or opt_events["quota_pauses"]:
            intr = ", ".join(f"`{k}`×{v}" for k, v in sorted(opt_events["interrupted_by_lane"].items()))
            lines.append(f"- **Interruptions / Watchdog kills**: {intr or 'none'}; quota pauses: `{opt_events['quota_pauses']}`")
        lines.append("")

    # Top Slowest Tool Calls / Stalls
    if slowest_tools:
        sec_num += 1
        lines.append(f"## {sec_num}. Top Slowest Tool Calls / Stalls")
        lines.append("")
        lines.append("| # | Role / Lane | Start (UTC) | Duration | Category | RC | Summary |")
        lines.append("| ---: | --- | --- | ---: | --- | ---: | --- |")
        for idx, (role, tc) in enumerate(slowest_tools, 1):
            rc_s = str(tc.exit_code) if tc.exit_code is not None else ("err" if tc.failed else "0")
            safe_sum = tc.summary.replace("|", "\\|")
            lines.append(
                f"| {idx} | `{role}` | `{fmt_ts(tc.start_ts)}` | **{fmt_dur(tc.duration_s)}** | "
                f"`{tc.category}` | `{rc_s}` | `{safe_sum}` |"
            )
        lines.append("")

    # Token Spike Audit
    if token_spikes and token_spikes[0][1].uncached_input > 0:
        sec_num += 1
        lines.append(f"## {sec_num}. Top Uncached-Input Token Spikes")
        lines.append("")
        lines.append("| # | Role / Lane | Timestamp (UTC) | Uncached In | Output | Preceding Trigger |")
        lines.append("| ---: | --- | --- | ---: | ---: | --- |")
        for idx, (role, tr) in enumerate(token_spikes, 1):
            if tr.uncached_input <= 0:
                continue
            safe_trig = clip(tr.trigger_summary or "-", 80).replace("|", "\\|")
            lines.append(
                f"| {idx} | `{role}` | `{fmt_ts(tr.ts)}` | **{fmt_tok(tr.uncached_input)}** | "
                f"{fmt_tok(tr.output)} | `{safe_trig}` |"
            )
        lines.append("")

    # Commit Timeline
    if commits:
        sec_num += 1
        lines.append(f"## {sec_num}. Git Commit Timeline")
        lines.append("")
        lines.append("| Timestamp (UTC) | SHA | Subject |")
        lines.append("| --- | --- | --- |")
        for c in commits[:40]:
            safe_subj = c["subject"].replace("|", "\\|")
            lines.append(f"| `{fmt_ts(c['ts'])}` | `{c['sha']}` | {safe_subj} |")
        if len(commits) > 40:
            lines.append(f"| ... | ... | *({len(commits) - 40} more commits omitted)* |")
        lines.append("")

    return payload, "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=".", help="Path to target kern-<model> repository")
    ap.add_argument("--mode", choices=("auto", "bringup", "optimize", "explore", "integrate"), default="auto")
    ap.add_argument("--topic", "--combo", dest="topic", default="", help="Topic/combo name under .kern/explore/<topic> or .kern/integrate/<combo>")
    ap.add_argument("--harness", choices=("auto", "agy", "claude", "codex", "none"), default="auto")
    ap.add_argument("--since", default="", help="Start ISO timestamp filter (UTC or with offset)")
    ap.add_argument("--until", default="", help="End ISO timestamp filter (UTC or with offset)")
    ap.add_argument("--session", action="append", default=[], help="Explicit session/conversation ID prefix(es) to include")
    ap.add_argument("--transcript", action="append", default=[], help="Explicit transcript JSONL path(s) to parse")
    ap.add_argument("--agy-home", default=os.path.expanduser("~/.gemini/antigravity-cli"))
    ap.add_argument("--claude-home", default=os.path.expanduser("~/.claude"))
    ap.add_argument("--codex-home", default=os.path.expanduser("~/.codex"))
    ap.add_argument("--hmz-home", default=os.path.expanduser("~/.hmz"))
    ap.add_argument("--out", default="", help="Write Markdown report to this file (default: stdout)")
    ap.add_argument("--json-out", default="", help="Optional path to write structured JSON telemetry")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    mode = args.mode
    if mode == "auto":
        if args.topic and (repo / ".kern" / "explore" / args.topic / "state.json").is_file():
            mode = "explore"
        elif args.topic and (repo / ".kern" / "integrate" / args.topic / "state.json").is_file():
            mode = "integrate"
        elif (repo / ".kern" / "optimize" / "state.json").is_file():
            mode = "optimize"
        else:
            mode = "bringup"

    opt_events_any = analyze_optimize_events(repo)
    opt_events = opt_events_any if mode == "optimize" else None

    w_start = parse_iso(args.since)
    w_end = parse_iso(args.until)
    # Auto-bound window when no explicit --since/--until/--session/--transcript is supplied:
    # - optimize mode: bracket `.kern/optimize/events.jsonl` (+2h pre-init for Step-0, +2h post-stop for E2E)
    # - bringup mode: if a later optimize campaign already exists in this repo, stop at its start
    # - explore/integrate mode: use state.json timestamps when present (padded +/-1h) or after prior optimize end
    explore_branch = ""
    auto_filter = not args.session and not args.transcript
    if mode in ("explore", "integrate"):
        e_start, e_end, explore_branch = explore_state_meta(repo, mode, args.topic)
    else:
        e_start, e_end = None, None
    if auto_filter:
        if mode == "optimize" and opt_events and w_start is None and w_end is None:
            w_start = opt_events["first_ts"] - 7200.0
            w_end = opt_events["last_ts"] + 7200.0
        elif mode == "bringup" and opt_events_any and w_end is None:
            w_end = opt_events_any["first_ts"]
        elif mode in ("explore", "integrate"):
            if w_start is None and e_start is not None:
                w_start = e_start - 300.0
                if opt_events_any is not None and opt_events_any["last_ts"] <= e_start:
                    w_start = max(w_start, opt_events_any["last_ts"])
            elif w_start is None and opt_events_any is not None:
                w_start = opt_events_any["last_ts"]
            if w_end is None and e_end is not None:
                w_end = e_end + 300.0
    window = (w_start, w_end)

    sessions: list[SessionTrace] = []
    explicit_ids = {s.strip() for s in args.session if s.strip()} or None

    # 1. Explicit transcript paths if supplied
    for tp_str in args.transcript:
        tp = Path(tp_str).expanduser().resolve()
        if not tp.is_file():
            continue
        head = tp.read_text(encoding="utf-8", errors="replace")[:2048]
        if '"PLANNER_RESPONSE"' in head or '"USER_INPUT"' in head:
            st = parse_agy_transcript(tp, role="main", session_id=tp.parent.parent.parent.name, window=window)
        elif '"session_meta"' in head:
            st = parse_codex_rollout(tp, role="main", session_id=tp.stem, window=window)
        else:
            st = parse_claude_transcript(tp, role="main", session_id=tp.stem, window=window)
        if st is not None:
            sessions.append(st)

    # 2. Auto-discover main harness transcripts matching `repo`
    if not args.transcript and args.harness != "none":
        if args.harness in ("auto", "agy"):
            sessions.extend(
                collect_agy_sessions(Path(args.agy_home), repo, role_prefix="main", session_ids=explicit_ids, window=window)
            )
        if args.harness in ("auto", "claude"):
            sessions.extend(
                collect_claude_sessions(Path(args.claude_home), repo, role_prefix="main", session_ids=explicit_ids, window=window)
            )
        if args.harness in ("auto", "codex"):
            sessions.extend(
                collect_codex_sessions(Path(args.codex_home), repo, role_prefix="main", session_ids=explicit_ids, window=window)
            )

    # 3. Collect `hmz` multi-lane worker transcripts in optimize mode, or worktree lanes in explore/integrate mode
    if not args.transcript and not explicit_ids and args.harness != "none":
        if mode == "optimize":
            sessions.extend(collect_hmz_lanes(repo, Path(args.hmz_home), window=window))
        elif mode in ("explore", "integrate"):
            sessions.extend(
                collect_explore_worktrees(
                    repo,
                    mode,
                    args.topic,
                    harness=args.harness,
                    agy_home=Path(args.agy_home),
                    claude_home=Path(args.claude_home),
                    codex_home=Path(args.codex_home),
                    window=window,
                )
            )

    # Deduplicate by (backend, session_id)
    dedup: dict[tuple[str, str], SessionTrace] = {}
    for s in sessions:
        dedup[(s.backend, s.session_id)] = s
    sessions = list(dedup.values())

    # Cross-mode hygiene filter when auto-discovering sessions in a repo that has both
    # bringup and optimize history (never overrides explicit --session / --transcript).
    if auto_filter and opt_events_any:
        def _has_opt_tools(st: SessionTrace) -> bool:
            for tc in st.tools:
                if tc.category == "optctl_land":
                    return True
                low = tc.summary.lower()
                if any(k in low for k in ("optctl.py", "eval_gate.py", "gpu_lock.py")):
                    return True
            return False

        def _drop_with_descendants(all_s: list[SessionTrace], bad_keys: set[str]) -> list[SessionTrace]:
            if not bad_keys:
                return all_s
            dropped = set(bad_keys)
            changed = True
            while changed:
                changed = False
                for st in all_s:
                    if st.parent_key in dropped and st.key not in dropped:
                        dropped.add(st.key)
                        changed = True
            return [st for st in all_s if st.key not in dropped]

        if mode == "bringup":
            opt_first = opt_events_any["first_ts"]
            bad = {
                s.key
                for s in sessions
                if s.role == "main" and (s.start_ts >= opt_first - 7200.0 or _has_opt_tools(s))
            }
            sessions = _drop_with_descendants(sessions, bad)
        elif mode in ("explore", "integrate"):
            bad = {s.key for s in sessions if s.role == "main" and _has_opt_tools(s)}
            sessions = _drop_with_descendants(sessions, bad)
        elif mode == "optimize":
            main_sessions = [s for s in sessions if s.role == "main"]
            if len(main_sessions) > 1:
                # Check whether each main tree (session + its subagents) runs any optimize tooling
                opt_roots: set[str] = set()
                by_key = {s.key: s for s in sessions}
                for s in sessions:
                    if _has_opt_tools(s):
                        cur = s
                        seen_k: set[str] = set()
                        while cur.parent_key and cur.parent_key in by_key and cur.key not in seen_k:
                            seen_k.add(cur.key)
                            cur = by_key[cur.parent_key]
                        if cur.role == "main":
                            opt_roots.add(cur.key)
                if opt_roots:
                    bad = {s.key for s in main_sessions if s.key not in opt_roots}
                    sessions = _drop_with_descendants(sessions, bad)

    # Collect git commits aligned to the exact analyzed campaign span (avoid pulling
    # Step-0 optimize commits into bringup or late bringup commits into optimize).
    sess_starts = [s.start_ts for s in sessions if s.start_ts > 0]
    sess_ends = [s.end_ts for s in sessions if s.end_ts > 0]
    if opt_events:
        if opt_events["first_ts"] > 0:
            sess_starts.append(opt_events["first_ts"])
        if opt_events["last_ts"] > 0:
            sess_ends.append(opt_events["last_ts"])
    explicit_since = parse_iso(args.since)
    explicit_until = parse_iso(args.until)
    c_start = explicit_since if explicit_since is not None else (min(sess_starts) if sess_starts else w_start)
    c_end = explicit_until if explicit_until is not None else (max(sess_ends) if sess_ends else w_end)
    commits = collect_git_commits(repo, c_start, c_end, ref=explore_branch)

    mode_label = f"{mode}/{args.topic}" if args.topic and mode in ("explore", "integrate") else mode
    payload, md = build_report(
        repo=repo,
        mode=mode_label,
        sessions=sessions,
        opt_events=opt_events,
        commits=commits,
    )

    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(md, encoding="utf-8")
        print(f"wrote trace telemetry to {op} ({len(sessions)} sessions)")
    else:
        print(md)


if __name__ == "__main__":
    main()
