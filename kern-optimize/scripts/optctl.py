#!/usr/bin/env python3
"""Durable state-machine controller for `kern-optimize` (`.kern/optimize/`).

All orchestration state lives on disk under `<repo>/.kern/optimize/`:
  - `config.toml`: run configuration (arch, gpu, agent, build/gen commands, workloads, thresholds)
  - `state.json`: atomically updated current snapshot (phase, main_sha, lanes, decisions, queue_cursor)
  - `events.jsonl`: append-only audit log
  - `queue.jsonl`: worker -> orchestrator submission queue
  - `HISTORY.md`: human-readable landing log
  - `bundles/<sha12>/` + `bundles/current` (POSIX atomic symlink)
  - `lanes/<lane>/`: `git clone --shared` repo (with writable `.kern-notes.md` / `.kern-pitfalls.md`), `brief.md`, `control.json`, `inbox.jsonl`

Every mutating command acquires `.kern/optimize/state.lock` and writes `state.json`
via temp-file + `os.replace`, guaranteeing crash- and quota-resumability across
fresh sessions in any coding harness (Claude Code, Codex CLI, Antigravity CLI).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from typing import Any, Iterator

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from eval_gate import resolve_kern_bin, run_ab, run_e2e_smoke, run_kern_check, summarize_bench  # noqa: E402
from gpu_lock import ensure_lockfile, gpu_lease, run_with_timeout, wait_gpu_idle  # noqa: E402

SUPERVISOR = SCRIPT_DIR / "worker_supervisor.py"
TRACE_ANALYZER = SCRIPT_DIR / "analyze_trace.py"
OPT_REL = Path(".kern") / "optimize"


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=check,
    )


def git_out(repo: Path, *args: str) -> str:
    return git(repo, *args).stdout.strip()


def resolve_main_repo(explicit: str | None = None) -> Path:
    """Resolve main repository root, following `kern-opt.main` if run inside a lane clone."""
    start = Path(explicit).resolve() if explicit else Path.cwd().resolve()
    p = git(start, "config", "--get", "kern-opt.main", check=False)
    if p.returncode == 0 and p.stdout.strip():
        return Path(p.stdout.strip()).resolve()
    top = git(start, "rev-parse", "--show-toplevel", check=False)
    if top.returncode == 0 and top.stdout.strip():
        return Path(top.stdout.strip()).resolve()
    return start


def opt_dir(repo: Path) -> Path:
    return repo / OPT_REL


@contextmanager
def state_lock(odir: Path) -> Iterator[None]:
    odir.mkdir(parents=True, exist_ok=True)
    lock_file = odir / "state.lock"
    with lock_file.open("a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def load_state(odir: Path) -> dict[str, Any]:
    path = odir / "state.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}; run `optctl.py init` first")
    return json.loads(path.read_text())


def save_state(odir: Path, state: dict[str, Any]) -> None:
    path = odir / "state.json"
    tmp = odir / f".state.json.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    os.replace(tmp, path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        out.append(json.loads(s))
    return out


def log_event(odir: Path, ev_type: str, **fields: Any) -> None:
    append_jsonl(odir / "events.jsonl", {"ts": utc_now(), "type": ev_type, **fields})


def load_config(odir: Path) -> dict[str, Any]:
    cfg_path = odir / "config.toml"
    if not cfg_path.is_file():
        raise SystemExit(f"missing {cfg_path}; run `optctl.py init` first")
    return tomllib.loads(cfg_path.read_text())


def atomic_symlink_swap(link_path: Path, target_rel: str) -> None:
    tmp = link_path.parent / f".{link_path.name}.tmp.{os.getpid()}"
    tmp.unlink(missing_ok=True)
    os.symlink(target_rel, tmp)
    os.replace(tmp, link_path)


def pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def tmux_windows(session: str) -> set[str]:
    proc = subprocess.run(
        ["tmux", "list-windows", "-t", session, "-F", "#W"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return set()
    return {line.strip() for line in proc.stdout.splitlines() if line.strip()}


def write_inbox(odir: Path, lane: str, kind: str, main_sha: str, summary: str, action: str = "continue") -> None:
    inbox = odir / "lanes" / lane / "inbox.jsonl"
    existing = read_jsonl(inbox)
    seq = (existing[-1]["seq"] + 1) if existing else 1
    append_jsonl(
        inbox,
        {
            "seq": seq,
            "ts": utc_now(),
            "kind": kind,
            "main_sha": main_sha,
            "summary": summary,
            "action": action,
        },
    )


def build_bundle(repo_dir: Path, cfg: dict[str, Any], bundle_dir: Path) -> Path:
    """Build kernels + generate manifest into an immutable `bundle_dir` (`model.json` + `kernels/`)."""
    arch = cfg["run"]["arch"]
    profile = cfg["run"]["profile"]
    checkpoint = cfg["eval"]["weights"][0] if cfg["eval"]["weights"] else ""

    bundle_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = bundle_dir / "model.json"
    out_kernels = bundle_dir / "kernels"
    out_kernels.mkdir(parents=True, exist_ok=True)

    fmt_vars = {
        "arch": shlex.quote(arch),
        "profile": shlex.quote(profile),
        "checkpoint": shlex.quote(checkpoint),
        "checkpoint_flag": f"--checkpoint {shlex.quote(checkpoint)}" if checkpoint else "",
        "bundle_dir": shlex.quote(str(bundle_dir)),
        "out_manifest": shlex.quote(str(out_manifest)),
        "out_kernels": shlex.quote(str(out_kernels)),
    }

    build_cmd = cfg["build"]["build_cmd"].format(**fmt_vars)
    gen_cmd = cfg["build"]["gen_cmd"].format(**fmt_vars)

    env = dict(os.environ)
    if cfg["run"].get("kern_bin"):
        env["KERN_BIN"] = cfg["run"]["kern_bin"]

    subprocess.run(build_cmd, shell=True, cwd=str(repo_dir), env=env, check=True)
    subprocess.run(gen_cmd, shell=True, cwd=str(repo_dir), env=env, check=True)

    # Copy staged cubins from repo's artifacts/kernels/<arch> if gen_cmd did not populate out_kernels.
    if not any(out_kernels.glob("*.cubin")):
        for cand_dir in (
            repo_dir / "artifacts" / "kernels" / arch,
            repo_dir / "build" / arch,
        ):
            if cand_dir.is_dir():
                for f in cand_dir.glob("*.cubin"):
                    shutil.copyfile(f, out_kernels / f.name)
                if any(out_kernels.glob("*.cubin")):
                    break

    if not out_manifest.is_file():
        default_mf = repo_dir / "artifacts" / "manifests" / arch / f"{profile}.json"
        if default_mf.is_file():
            shutil.copyfile(default_mf, out_manifest)
        else:
            raise RuntimeError(f"gen_cmd did not produce {out_manifest} or {default_mf}")
    return bundle_dir


def _write_config_toml(odir: Path, cfg: dict[str, Any]) -> None:
    def q(v: str) -> str:
        return json.dumps(v)

    weights_list = ", ".join(q(w) for w in cfg["eval"]["weights"])
    lines = [
        "# Generated by kern-optimize (`optctl.py init`). Edit carefully.",
        "[run]",
        f'arch = {q(cfg["run"]["arch"])}',
        f'profile = {q(cfg["run"]["profile"])}',
        f'gpu = {q(cfg["run"]["gpu"])}',
        f'tmux_session = {q(cfg["run"]["tmux_session"])}',
        f'agent = {q(cfg["run"]["agent"])}',
        f'kern_bin = {q(cfg["run"]["kern_bin"])}',
        f'hmz_bin = {q(cfg["run"]["hmz_bin"])}',
        f'budget_hours = {cfg["run"]["budget_hours"]}',
        "",
        "[build]",
        f'build_cmd = {q(cfg["build"]["build_cmd"])}',
        f'gen_cmd = {q(cfg["build"]["gen_cmd"])}',
        "",
        "[eval]",
        f"weights = [{weights_list}]",
        f'tokenizer = {q(cfg["eval"]["tokenizer"])}',
        f'workload = {q(cfg["eval"]["workload"])}',
        f'guard = {q(cfg["eval"]["guard"])}',
        f'anchor_ref = {q(cfg["eval"]["anchor_ref"])}',
        f'capacity = {cfg["eval"]["capacity"]}',
        f'gain_threshold_pct = {cfg["eval"]["gain_threshold_pct"]}',
        f'guard_max_regress_pct = {cfg["eval"]["guard_max_regress_pct"]}',
        f'ab_pairs = {cfg["eval"]["ab_pairs"]}',
        f'e2e_first = {"true" if cfg["eval"].get("e2e_first") else "false"}',
    ]
    for opt_key in ("kl_limit", "median_kl_limit", "max_regret_05", "max_regret_10", "max_regret_20"):
        val = cfg["eval"].get(opt_key)
        if val is not None:
            lines.append(f"{opt_key} = {val}")
    (odir / "config.toml").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def cmd_init(args: argparse.Namespace) -> None:
    repo = resolve_main_repo(args.repo)
    odir = opt_dir(repo)
    if (odir / "state.json").is_file() and not args.force:
        raise SystemExit(
            f"{odir / 'state.json'} already exists; run `optctl.py status --reconcile` "
            "to resume (or pass --force to re-initialize)"
        )
    odir.mkdir(parents=True, exist_ok=True)
    (odir / "bundles").mkdir(parents=True, exist_ok=True)
    (odir / "lanes").mkdir(parents=True, exist_ok=True)
    (odir / "land_tmp").mkdir(parents=True, exist_ok=True)
    (odir / "logs").mkdir(parents=True, exist_ok=True)

    # Check clean working tree on main target branch unless --allow-dirty.
    branch = args.branch or git_out(repo, "rev-parse", "--abbrev-ref", "HEAD")
    head_sha = git_out(repo, "rev-parse", "HEAD")
    if not args.allow_dirty:
        dirty = git_out(repo, "status", "--porcelain")
        if dirty:
            raise SystemExit(
                f"working tree is dirty; commit or stash changes before init (or pass --allow-dirty):\n{dirty}"
            )

    # Pre-create shared GPU lockfile so sandboxed workers can flock it read-only.
    gpu_id = args.gpu.split(",")[0].strip() or "0"
    lock_path = odir / f"gpu{gpu_id}.lock"
    ensure_lockfile(lock_path)

    # Auto-resolve defaults from model.toml / kern.toml if omitted.
    arch = args.arch
    if not arch and (repo / "model.toml").is_file():
        mcfg = tomllib.loads((repo / "model.toml").read_text())
        arch = mcfg.get("targets", {}).get("default_arch", "")
    if not arch:
        arch = "sm_120a"

    weights = list(args.weights or [])
    tokenizer = args.tokenizer or ""
    if not weights and (repo / "kern.toml").is_file():
        kcfg = tomllib.loads((repo / "kern.toml").read_text())
        t = kcfg.get("targets", {}).get(args.profile, {})
        weights = list(t.get("weights", []))
        tokenizer = tokenizer or t.get("tokenizer", "")
    if not tokenizer and weights:
        for rel in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
            cand_tok = Path(weights[0]).expanduser() / rel
            if cand_tok.is_file():
                tokenizer = str(cand_tok)
                break

    workload = args.workload or ("workloads/serve.toml" if (repo / "workloads/serve.toml").is_file() else "workload.toml")
    guard = args.guard or ("workloads/guard.toml" if (repo / "workloads/guard.toml").is_file() else "")
    venv_py = repo / ".venv" / "bin" / "python"
    py_cmd = shlex.quote(str(venv_py)) if venv_py.is_file() else "python3"
    build_cmd = args.build_cmd or f"{py_cmd} scripts/build.py --arch {{arch}}"
    gen_cmd = args.gen_cmd or (
        f"{py_cmd} scripts/gen.py --arch {{arch}} --profile {{profile}} "
        "{checkpoint_flag} --out {out_manifest}"
    )

    anchor_path_str = ""
    anchor_sha = ""
    if args.anchor_ref:
        src_anchor = Path(args.anchor_ref).resolve()
        if not src_anchor.is_file():
            raise SystemExit(f"anchor reference parquet not found: {src_anchor}")
        dst_anchor = odir / "smoke_reference.parquet"
        if src_anchor != dst_anchor:
            shutil.copyfile(src_anchor, dst_anchor)
        anchor_path_str = str(dst_anchor.relative_to(repo))
        anchor_sha = sha256_file(dst_anchor)

    kern_bin = resolve_kern_bin(args.kern_bin, repo=repo)
    cfg = {
        "run": {
            "arch": arch,
            "profile": args.profile,
            "gpu": args.gpu,
            "tmux_session": args.tmux_session or f"kern-opt-{repo.name}",
            "agent": args.agent,
            "kern_bin": kern_bin,
            "hmz_bin": args.hmz_bin,
            "budget_hours": args.hours,
        },
        "build": {
            "build_cmd": build_cmd,
            "gen_cmd": gen_cmd,
        },
        "eval": {
            "weights": weights,
            "tokenizer": tokenizer,
            "workload": workload,
            "guard": guard,
            "anchor_ref": anchor_path_str,
            "capacity": args.capacity,
            "gain_threshold_pct": args.gain_threshold,
            "guard_max_regress_pct": args.guard_max_regress,
            "ab_pairs": args.ab_pairs,
            "e2e_first": args.e2e_first,
            "kl_limit": args.kl,
            "median_kl_limit": args.median_kl,
            "max_regret_05": args.max_regret_05,
            "max_regret_10": args.max_regret_10,
            "max_regret_20": args.max_regret_20,
        },
    }
    _write_config_toml(odir, cfg)

    baseline_score_ms = 0.0
    short_sha = head_sha[:12]
    bundle_dir = odir / "bundles" / short_sha
    if not args.skip_baseline:
        build_bundle(repo, cfg, bundle_dir)
        atomic_symlink_swap(odir / "bundles" / "current", short_sha)
        if weights and (repo / workload).is_file():
            bench_out = bundle_dir / "bench.json"
            mf = bundle_dir / "model.json"
            kdir = bundle_dir / "kernels"
            cmd = [
                kern_bin,
                "bench",
                "--manifest", str(mf),
                "--kernels", str(kdir),
                "--workload", str(repo / workload),
                "--gpu", args.gpu,
                "--out", str(bench_out),
            ]
            for w in weights:
                cmd.extend(["--weights", w])
            if tokenizer:
                cmd.extend(["--tokenizer", tokenizer])
            with gpu_lease(lock_path, gpu=args.gpu):
                wait_gpu_idle(args.gpu)
                rc = run_with_timeout(cmd, timeout_s=1800)
                if rc != 0:
                    raise SystemExit(f"baseline kern bench failed (rc={rc})")
            summary = summarize_bench(json.loads(bench_out.read_text()))
            baseline_score_ms = summary["weighted_ms"]

    run_id = f"opt-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    state = {
        "schema_version": 1,
        "run_id": run_id,
        "phase": "RUNNING",
        "target_branch": branch,
        "baseline_sha": head_sha,
        "main_sha": head_sha,
        "baseline_score_ms": baseline_score_ms,
        "current_score_ms": baseline_score_ms,
        "anchor_ref": {"path": anchor_path_str, "sha256": anchor_sha},
        "budget": {
            "limit_s": int(args.hours * 3600),
            "spent_s": 0,
            "started_at": utc_now(),
            "last_tick_at": utc_now(),
        },
        "queue_cursor": 0,
        "lanes": {},
        "decisions": {},
    }
    with state_lock(odir):
        save_state(odir, state)
        log_event(
            odir,
            "run_init",
            run_id=run_id,
            branch=branch,
            baseline_sha=head_sha,
            baseline_score_ms=baseline_score_ms,
        )

    history = odir / "HISTORY.md"
    if not history.is_file():
        history.write_text(
            f"# Optimization History ({repo.name} / {run_id})\n\n"
            "| # | Timestamp | Lane | Commit | Delta % | Main ms | Guard max % | Title |\n"
            "| --- | --- | --- | --- | ---: | ---: | ---: | --- |\n"
            f"| 0 | {utc_now()} | baseline | `{short_sha}` | 0.00% | {baseline_score_ms:.4f} | 0.00% | initial baseline |\n"
        )

    print(f"initialized {run_id} at {short_sha} (baseline_score_ms={baseline_score_ms:.4f})")


def _ingest_lane_submissions(repo: Path, odir: Path, state: dict[str, Any]) -> list[str]:
    """Recover both `.kern-submit/*.json` dropbox files (read-only sandbox fallback)
    and unqueued git commits ahead of `last_seen_sha` (crash/reboot recovery)."""
    recovered: list[str] = []
    q_path = odir / "queue.jsonl"
    decisions = state.get("decisions", {})
    existing_shas: set[str] = (
        {item["sha"] for item in read_jsonl(q_path) if item.get("sha")}
        | set(decisions.keys())
        | {d["new_main_sha"] for d in decisions.values() if d.get("new_main_sha")}
    )
    for k in ("baseline_sha", "main_sha"):
        if state.get(k):
            existing_shas.add(state[k])
    main_sha = state.get("main_sha", "")
    target_branch = state.get("target_branch", "")

    def _already_on_main(lane_repo: Path, sha: str) -> bool:
        if main_sha and git(lane_repo, "merge-base", "--is-ancestor", sha, main_sha, check=False).returncode == 0:
            return True
        if target_branch and git(repo, "merge-base", "--is-ancestor", sha, target_branch, check=False).returncode == 0:
            return True
        return False

    for lane_name, lane_info in state.get("lanes", {}).items():
        lane_repo = odir / "lanes" / lane_name / "repo"
        if not (lane_repo / ".git").exists():
            continue

        # 1. Ingest sandbox dropbox submissions first.
        submit_dir = lane_repo / ".kern-submit"
        if submit_dir.is_dir():
            for sf in sorted(submit_dir.glob("*.json")):
                try:
                    item = json.loads(sf.read_text())
                except Exception:
                    continue
                sha = item.get("sha")
                if sha and sha not in existing_shas and not _already_on_main(lane_repo, sha):
                    append_jsonl(q_path, item)
                    existing_shas.add(sha)
                    lane_info["last_seen_sha"] = sha
                    recovered.append(f"{lane_name}:{sha[:8]}(dropbox)")
                sf.unlink(missing_ok=True)

        # 2. Scan git commits ahead of last_seen_sha (or base_sha / main_sha fallback
        # if an older unreachable SHA was pruned by git gc), skipping commits already on main.
        commits: list[str] = []
        for candidate_anchor in (lane_info.get("last_seen_sha"), lane_info.get("base_sha"), main_sha):
            if not candidate_anchor:
                continue
            p = git(lane_repo, "rev-list", "--reverse", f"{candidate_anchor}..HEAD", check=False)
            if p.returncode == 0:
                commits = [c.strip() for c in p.stdout.splitlines() if c.strip()]
                break
        for sha in commits:
            if sha in existing_shas or _already_on_main(lane_repo, sha):
                lane_info["last_seen_sha"] = sha
                continue
            title = git_out(lane_repo, "show", "-s", "--format=%s", sha)
            sub_id = f"sub-rec-{sha[:8]}"
            rec = {
                "id": sub_id,
                "ts": utc_now(),
                "lane": lane_name,
                "sha": sha,
                "base_sha": lane_info.get("base_sha", ""),
                "title": title,
                "self_check": {"recovered": True},
            }
            append_jsonl(q_path, rec)
            existing_shas.add(sha)
            lane_info["last_seen_sha"] = sha
            recovered.append(f"{lane_name}:{sha[:8]}(git)")
    return recovered


def _reconcile_unlocked(repo: Path, odir: Path, cfg: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    session = cfg["run"]["tmux_session"]
    live_wins = tmux_windows(session)
    changes: list[str] = []

    # 1. Clean abandoned land_tmp scratch worktrees ONLY when no `land` is actively running.
    land_tmp = odir / "land_tmp"
    if land_tmp.is_dir():
        land_lock_path = odir / "land.lock"
        with land_lock_path.open("a+") as lf:
            try:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                try:
                    for entry in sorted(land_tmp.iterdir()):
                        tree = entry / "tree"
                        if tree.exists():
                            git(repo, "worktree", "remove", "--force", str(tree), check=False)
                        shutil.rmtree(entry, ignore_errors=True)
                        changes.append(f"cleaned_land_tmp:{entry.name}")
                    git(repo, "worktree", "prune", check=False)
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    # 2. Reconcile lane liveness & sandbox close sentinels.
    for lane_name, info in state.get("lanes", {}).items():
        lane_dir = odir / "lanes" / lane_name
        closed_drop = lane_dir / "repo" / ".kern-closed.json"
        if closed_drop.is_file():
            try:
                cdata = json.loads(closed_drop.read_text())
                reason = cdata.get("reason", "closed by worker")
            except Exception:
                reason = "closed by worker"
            info["status"] = "closed"
            info["pid"] = None
            closed_drop.unlink(missing_ok=True)
            _stop_lane_process(odir, cfg, lane_name, "closed")
            changes.append(f"lane_closed:{lane_name}")
            log_event(odir, "lane_closed", lane=lane_name, reason=reason)
            continue
        if info.get("status") != "running":
            continue
        sup_pid = None
        pid_file = lane_dir / ".supervisor.pid"
        if pid_file.is_file():
            try:
                sup_pid = int(pid_file.read_text().strip())
            except ValueError:
                sup_pid = None
        alive = (lane_name in live_wins) and (sup_pid is None or pid_alive(sup_pid))
        if alive:
            if sup_pid is not None:
                info["pid"] = sup_pid
        else:
            info["status"] = "interrupted"
            info["pid"] = None
            changes.append(f"lane_interrupted:{lane_name}")
            log_event(odir, "lane_interrupted_reconcile", lane=lane_name)

    # 3. Recover any unqueued lane commits or sandbox dropbox entries.
    recovered = _ingest_lane_submissions(repo, odir, state)
    changes.extend(f"recovered:{r}" for r in recovered)

    # 4. Sync main_sha with git HEAD of target branch.
    cur_main = git_out(repo, "rev-parse", state["target_branch"])
    if cur_main != state.get("main_sha"):
        state["main_sha"] = cur_main
        changes.append(f"synced_main_sha:{cur_main[:8]}")

    if changes:
        log_event(odir, "reconcile", changes=changes)
    return {"changes": changes}


def _pending_queue(odir: Path, state: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    items = read_jsonl(odir / "queue.jsonl")
    cursor = int(state.get("queue_cursor", 0))
    decisions = state.get("decisions", {})
    out: list[tuple[int, dict[str, Any]]] = []
    for idx in range(cursor, len(items)):
        it = items[idx]
        if it.get("sha") not in decisions:
            out.append((idx, it))
    return out


def _compute_next_action(odir: Path, state: dict[str, Any]) -> str:
    if state.get("phase") in ("CONVERGED", "STOPPED"):
        return state["phase"]
    if _pending_queue(odir, state):
        return "LAND_QUEUE"
    budget = state.get("budget", {})
    if budget.get("limit_s", 0) > 0 and budget.get("spent_s", 0) >= budget.get("limit_s", 0):
        return "BUDGET_EXHAUSTED"
    lanes = state.get("lanes", {})
    if not lanes:
        return "SPAWN_LANES"
    statuses = {v.get("status") for v in lanes.values()}
    if "interrupted" in statuses or "paused_quota" in statuses:
        return "RESUME_LANES"
    if "running" in statuses:
        return "WAIT"
    if all(s in ("closed", "retired", "budget_done") for s in statuses):
        return "SPAWN_OR_CONVERGE"
    return "WAIT"


def cmd_status(args: argparse.Namespace) -> None:
    repo = resolve_main_repo(args.repo)
    odir = opt_dir(repo)
    cfg = load_config(odir)
    with state_lock(odir):
        state = load_state(odir)
        _touch_budget(state)
        rec_info = _reconcile_unlocked(repo, odir, cfg, state) if args.reconcile else {"changes": []}
        save_state(odir, state)

    pending = _pending_queue(odir, state)
    next_action = _compute_next_action(odir, state)
    summary = {
        "run_id": state["run_id"],
        "phase": state["phase"],
        "main_sha": state["main_sha"][:12],
        "baseline_score_ms": state["baseline_score_ms"],
        "current_score_ms": state["current_score_ms"],
        "pending_submissions": len(pending),
        "decisions_total": len(state.get("decisions", {})),
        "landed": sum(1 for d in state.get("decisions", {}).values() if d.get("verdict") == "landed"),
        "rejected": sum(1 for d in state.get("decisions", {}).values() if d.get("verdict") == "rejected"),
        "lanes": {k: {"status": v["status"], "base_sha": v["base_sha"][:8], "scope": v["op_scope"]} for k, v in state.get("lanes", {}).items()},
        "reconcile_changes": rec_info["changes"],
        "next_action": next_action,
    }
    if args.as_json:
        print(json.dumps(summary, indent=2))
        return

    print(
        f"run={summary['run_id']} phase={summary['phase']} main={summary['main_sha']} "
        f"score={summary['current_score_ms']:.4f}ms (base {summary['baseline_score_ms']:.4f}ms) "
        f"landed={summary['landed']} rejected={summary['rejected']} pending={summary['pending_submissions']}"
    )
    for k, v in summary["lanes"].items():
        print(f"  lane {k:20s} status={v['status']:13s} base={v['base_sha']} scope={','.join(v['scope'])}")
    if rec_info["changes"]:
        print("  reconcile:", ", ".join(rec_info["changes"]))
    print(f"NEXT_ACTION: {next_action}")


def _init_local_submodules(
    main_repo: Path,
    target_repo: Path,
    *,
    extra_sources: list[Path] | None = None,
) -> None:
    """Populate submodules from local checkouts (zero network required)."""
    gm = target_repo / ".gitmodules"
    if not gm.is_file():
        gm = main_repo / ".gitmodules"
    if not gm.is_file():
        return
    sources = [main_repo, *(extra_sources or [])]
    paths = re.findall(r"^\s*path\s*=\s*(.+)$", gm.read_text(), re.MULTILINE)
    for sub_rel in paths:
        sub_rel = sub_rel.strip()
        src_sub = next((base / sub_rel for base in sources if (base / sub_rel).exists()), None)
        if src_sub is not None:
            git(target_repo, "config", f"submodule.{sub_rel}.url", str(src_sub))
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(target_repo),
                    "-c",
                    "protocol.file.allow=always",
                    "submodule",
                    "update",
                    "-q",
                    "--init",
                    sub_rel,
                ],
                check=False,
            )


def _touch_budget(state: dict[str, Any]) -> None:
    budget = state.get("budget")
    if not isinstance(budget, dict):
        return
    now = dt.datetime.now(dt.timezone.utc)
    last = budget.get("last_tick_at")
    if last and state.get("phase") == "RUNNING":
        try:
            prev = dt.datetime.strptime(last, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
            delta = max(0, int((now - prev).total_seconds()))
            # Cap single tick delta to 3600s so overnight power-off does not drain budget.
            budget["spent_s"] = int(budget.get("spent_s", 0)) + min(delta, 3600)
        except ValueError:
            pass
    budget["last_tick_at"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")


LANE_EXCLUDES = (
    ".kern/",
    ".kern-submit/",
    ".kern-notes.md",
    ".kern-pitfalls.md",
    ".kern-closed.json",
    "build/",
    "artifacts/",
    "out/",
)


def _ensure_lane_workspace(lane_dir: Path, lane: str) -> None:
    """Idempotently ensure git excludes and writable in-repo notes/pitfalls files exist."""
    lane_repo = lane_dir / "repo"
    if (lane_repo / ".git").exists():
        excl = Path(git_out(lane_repo, "rev-parse", "--git-path", "info/exclude"))
        if not excl.is_absolute():
            excl = lane_repo / excl
        excl.parent.mkdir(parents=True, exist_ok=True)
        existing = {line.strip() for line in excl.read_text().splitlines()} if excl.is_file() else set()
        missing = [pat for pat in LANE_EXCLUDES if pat not in existing]
        if missing:
            with excl.open("a") as f:
                f.write("\n" + "\n".join(missing) + "\n")

    if lane_repo.is_dir():
        notes = lane_repo / ".kern-notes.md"
        if not notes.is_file():
            legacy_notes = lane_dir / "notes.md"
            if legacy_notes.is_file():
                notes.write_text(legacy_notes.read_text())
            else:
                notes.write_text(f"# Experiment Notes: `{lane}`\n\n")
        pitfalls = lane_repo / ".kern-pitfalls.md"
        if not pitfalls.is_file():
            pitfalls.write_text(f"# Pitfalls Log: `{lane}`\n\n")


def _setup_shared_clone(main_repo: Path, lane_repo: Path, branch: str, base_sha: str) -> None:
    if (lane_repo / ".git").exists():
        return
    lane_repo.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "-q", "--shared", str(main_repo), str(lane_repo)],
        check=True,
    )
    git(lane_repo, "checkout", "-q", "-B", branch, base_sha)
    # Propagate git identity so commits inside sandboxed clone never fail.
    for key, default in (("user.name", "kern-opt"), ("user.email", "kern-opt@local")):
        val = git(main_repo, "config", "--get", key, check=False).stdout.strip() or default
        git(lane_repo, "config", key, val)
    git(lane_repo, "config", "kern-opt.main", str(main_repo))

    _init_local_submodules(main_repo, lane_repo)


def _launch_lane_tmux(repo: Path, odir: Path, cfg: dict[str, Any], lane: str, duration_s: int) -> None:
    session = cfg["run"]["tmux_session"]
    lane_dir = odir / "lanes" / lane
    (lane_dir / "control.json").write_text(json.dumps({"desired": "run", "updated_at": utc_now()}) + "\n")

    # Ensure tmux session exists with a dedicated idle anchor window `_anchor`.
    has = subprocess.run(["tmux", "has-session", "-t", session], capture_output=True)
    if has.returncode != 0:
        subprocess.run(["tmux", "new-session", "-d", "-s", session, "-n", "_anchor"], check=True)

    # Kill stale lane window if any.
    subprocess.run(["tmux", "kill-window", "-t", f"{session}:{lane}"], capture_output=True)

    sup_cmd = " ".join(
        shlex.quote(x)
        for x in [
            sys.executable,
            str(SUPERVISOR),
            "--repo", str(repo),
            "--lane", lane,
            "--agent", cfg["run"]["agent"],
            "--duration", str(duration_s),
            "--gpu", cfg["run"]["gpu"],
            "--hmz-bin", cfg["run"]["hmz_bin"],
        ]
    )
    subprocess.run(
        ["tmux", "new-window", "-d", "-t", session, "-n", lane, "-c", str(lane_dir / "repo"), sup_cmd],
        check=True,
    )


def cmd_spawn(args: argparse.Namespace) -> None:
    repo = resolve_main_repo(args.repo)
    odir = opt_dir(repo)
    cfg = load_config(odir)

    if not re.match(r"^[a-z0-9][a-z0-9_-]{0,31}$", args.lane) or args.lane == "_anchor":
        raise SystemExit(f"invalid lane name: {args.lane!r} (use lowercase [a-z0-9_-])")

    brief_text = Path(args.brief_file).read_text() if args.brief_file else args.brief
    if not brief_text:
        raise SystemExit("provide --brief or --brief-file")

    duration_s = int(args.minutes * 60)
    with state_lock(odir):
        state = load_state(odir)
        base_sha = state["main_sha"]
        branch = f"opt/{args.lane}"
        lane_dir = odir / "lanes" / args.lane
        lane_dir.mkdir(parents=True, exist_ok=True)
        _setup_shared_clone(repo, lane_dir / "repo", branch, base_sha)

        (lane_dir / "brief.md").write_text(
            f"# Lane Brief: `{args.lane}`\n\n"
            f"- Base commit: `{base_sha[:12]}` (compare locally against `{odir / 'bundles' / base_sha[:12]}`)\n"
            f"- Assigned op scope: `{args.scope}`\n\n"
            f"{brief_text.strip()}\n"
        )
        # Keep worker-writable notes and pitfall logs inside `<lane>/repo/` so
        # directory-scoped sandboxes never fail with permission denied on `../`.
        _ensure_lane_workspace(lane_dir, args.lane)
        (lane_dir / "inbox.jsonl").touch(exist_ok=True)
        (lane_dir / "closed.json").unlink(missing_ok=True)
        (lane_dir / "repo" / ".kern-closed.json").unlink(missing_ok=True)

        if not args.no_launch:
            _launch_lane_tmux(repo, odir, cfg, args.lane, duration_s)

        state["lanes"][args.lane] = {
            "branch": branch,
            "op_scope": [s.strip() for s in args.scope.split(",") if s.strip()],
            "base_sha": base_sha,
            "last_seen_sha": base_sha,
            "last_landed_sha": base_sha,
            "status": "paused" if args.no_launch else "running",
            "tmux_window": f"{cfg['run']['tmux_session']}:{args.lane}",
            "pid": None,
            "turns": 0,
            "idle_turns": 0,
            "created_at": utc_now(),
        }
        state["phase"] = "RUNNING"
        save_state(odir, state)
        log_event(odir, "lane_spawn", lane=args.lane, base_sha=base_sha, scope=args.scope, duration_s=duration_s)

    print(f"spawned lane `{args.lane}` from {base_sha[:12]} ({args.minutes}m)")


def cmd_resume_lanes(args: argparse.Namespace) -> None:
    repo = resolve_main_repo(args.repo)
    odir = opt_dir(repo)
    cfg = load_config(odir)
    duration_s = int(args.minutes * 60)

    resumed: list[str] = []
    stagger = max(0.0, float(getattr(args, "stagger", 3.0)))
    with state_lock(odir):
        state = load_state(odir)
        targets = [args.lane] if args.lane else list(state.get("lanes", {}).keys())
        to_launch = [
            name
            for name in targets
            if name in state["lanes"]
            and state["lanes"][name]["status"] in ("interrupted", "paused_quota", "paused", "budget_done")
        ]
        for name in targets:
            if name not in state["lanes"]:
                raise SystemExit(f"unknown lane: {name}")
        for idx, name in enumerate(to_launch):
            info = state["lanes"][name]
            lane_dir = odir / "lanes" / name
            _ensure_lane_workspace(lane_dir, name)
            (lane_dir / "closed.json").unlink(missing_ok=True)
            (lane_dir / "repo" / ".kern-closed.json").unlink(missing_ok=True)
            if not args.no_launch:
                if idx > 0 and stagger > 0:
                    time.sleep(stagger)
                _launch_lane_tmux(repo, odir, cfg, name, duration_s)
            info["status"] = "running" if not args.no_launch else "paused"
            resumed.append(name)
            log_event(odir, "lane_resumed", lane=name, duration_s=duration_s)
        if resumed:
            state["phase"] = "RUNNING"
        save_state(odir, state)

    print("resumed lanes:", ", ".join(resumed) or "none")


def cmd_submit(args: argparse.Namespace) -> None:
    cwd_repo = Path.cwd().resolve()
    main_repo = resolve_main_repo(args.repo)
    odir = opt_dir(main_repo)

    # Determine lane repo & commit SHA.
    lane_repo = odir / "lanes" / args.lane / "repo"
    src_repo = lane_repo if (lane_repo / ".git").exists() else cwd_repo
    sha = git_out(src_repo, "rev-parse", args.sha)
    title = args.title or git_out(src_repo, "show", "-s", "--format=%s", sha)
    sub_id = f"sub-{int(time.time())}-{sha[:8]}"

    base_sha = ""
    if (odir / "state.json").is_file():
        try:
            st = json.loads((odir / "state.json").read_text())
            base_sha = st.get("lanes", {}).get(args.lane, {}).get("base_sha", "")
        except Exception:
            pass

    rec = {
        "id": sub_id,
        "ts": utc_now(),
        "lane": args.lane,
        "sha": sha,
        "base_sha": base_sha,
        "title": title,
        "self_check": {
            "quick_delta_pct": args.quick_delta,
            "touched_ops": [s.strip() for s in args.ops.split(",") if s.strip()],
        },
    }

    try:
        append_jsonl(odir / "queue.jsonl", rec)
        with state_lock(odir):
            state = load_state(odir)
            if args.lane in state.get("lanes", {}):
                state["lanes"][args.lane]["last_seen_sha"] = sha
            save_state(odir, state)
            log_event(odir, "submission_enqueued", **rec)
        print(f"queued {sub_id} ({args.lane} @ {sha[:12]}): {title}")
    except PermissionError:
        # Read-only sandbox fallback: write into lane repo's own writable `.kern-submit/`.
        drop = src_repo / ".kern-submit"
        drop.mkdir(parents=True, exist_ok=True)
        (drop / f"{sub_id}.json").write_text(json.dumps(rec, indent=2) + "\n")
        print(f"staged sandbox submission {sub_id} ({args.lane} @ {sha[:12]}): {title}")


def _append_history_row(
    odir: Path,
    idx: int,
    lane: str,
    sha12: str,
    delta_pct: float,
    score_ms: float,
    guard_pct: float,
    title: str,
) -> None:
    history = odir / "HISTORY.md"
    with history.open("a", encoding="utf-8") as f:
        safe_title = title.replace("|", "/")
        f.write(
            f"| {idx} | {utc_now()} | {lane} | `{sha12}` | {delta_pct:+.2f}% | "
            f"{score_ms:.4f} | {guard_pct:+.2f}% | {safe_title} |\n"
        )


def cmd_land(args: argparse.Namespace) -> None:
    repo = resolve_main_repo(args.repo)
    odir = opt_dir(repo)
    cfg = load_config(odir)

    # Hold exclusive land.lock for the full land transaction so concurrent
    # `status --reconcile` or a second `land` call cannot race on `land_tmp/`.
    land_lock_path = odir / "land.lock"
    land_lock_path.parent.mkdir(parents=True, exist_ok=True)
    with land_lock_path.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            _cmd_land_locked(repo, odir, cfg, args)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _cmd_land_locked(repo: Path, odir: Path, cfg: dict[str, Any], args: argparse.Namespace) -> None:

    with state_lock(odir):
        state = load_state(odir)
        _ingest_lane_submissions(repo, odir, state)
        if args.retry:
            if not args.submission:
                raise SystemExit("--retry requires --submission <sub_id_or_sha>")
            all_q = read_jsonl(odir / "queue.jsonl")
            match = [
                (i, it)
                for i, it in enumerate(all_q)
                if it.get("id") == args.submission
                or (it.get("sha") and it["sha"].startswith(args.submission))
            ]
            if not match:
                raise SystemExit(f"submission {args.submission} not found in queue.jsonl for --retry")
            q_idx, sub = match[-1]
            prev_dec = state.get("decisions", {}).get(sub.get("sha", ""))
            if prev_dec and prev_dec.get("verdict") == "landed":
                raise SystemExit(
                    f"submission {sub['id']} ({sub['sha'][:8]}) is already landed; refusing --retry"
                )
        else:
            pending = _pending_queue(odir, state)
            if not pending:
                print("no pending submissions")
                return
            if args.submission:
                match = [p for p in pending if p[1]["id"] == args.submission]
                if not match:
                    raise SystemExit(
                        f"submission {args.submission} not found in pending queue "
                        "(pass --retry to re-evaluate a previously decided submission)"
                    )
                q_idx, sub = match[0]
            else:
                q_idx, sub = pending[0]
        main_sha = state["main_sha"]
        target_branch = state["target_branch"]
        lane_last_landed = state.get("lanes", {}).get(sub["lane"], {}).get("last_landed_sha", "")
        save_state(odir, state)

    sub_id = sub["id"]
    lane = sub["lane"]
    cand_sha = sub["sha"]
    title = sub.get("title", f"optimize {lane}")
    lane_repo = odir / "lanes" / lane / "repo"

    # Prepare isolated scratch worktree off target_branch (NEVER dirties main working tree!).
    work_root = odir / "land_tmp" / sub_id
    tree = work_root / "tree"
    land_branch = f"land/{sub_id}"
    shutil.rmtree(work_root, ignore_errors=True)
    work_root.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        log_event(
            odir,
            "land_start",
            submission_id=sub_id,
            lane=lane,
            sha=cand_sha,
            against_main=main_sha,
            retry=bool(args.retry),
        )

    verdict = "rejected"
    reason = ""
    delta_pct = 0.0
    guard_pct = 0.0
    abba_ran = False
    new_score_ms = 0.0
    new_main_sha = None
    kl_mean = None
    e2e_metrics: dict[str, Any] = {}

    try:
        # Fetch lane commits into main repo's object store and create scratch worktree.
        subprocess.run(["git", "fetch", "-q", str(lane_repo), cand_sha], cwd=str(repo), check=True)
        git(repo, "branch", "-D", land_branch, check=False)
        git(repo, "worktree", "add", "-q", "-b", land_branch, str(tree), target_branch)
        _init_local_submodules(repo, tree, extra_sources=[lane_repo])

        # Apply only incremental commits on top of the newer of `merge-base(target, cand)`
        # and `lane_last_landed`. Using `mb` when `lane_last_landed` is already an ancestor
        # of `mb` prevents self-conflicts when a worker rebases onto latest `target_branch`
        # before its first landing (or between landings).
        mb_proc = git(tree, "merge-base", target_branch, cand_sha, check=False)
        mb_sha = mb_proc.stdout.strip() if mb_proc.returncode == 0 else ""

        pick_base = mb_sha
        if lane_last_landed:
            is_cand_anc = git(tree, "merge-base", "--is-ancestor", lane_last_landed, cand_sha, check=False).returncode == 0
            is_mb_anc = (
                bool(mb_sha)
                and git(tree, "merge-base", "--is-ancestor", lane_last_landed, mb_sha, check=False).returncode == 0
            )
            # Only anchor on `lane_last_landed` when the lane stacked commit 2+ on top of its
            # own un-rebased commit 1 (strictly ahead of `merge-base(target_branch, cand)`).
            if is_cand_anc and not is_mb_anc:
                pick_base = lane_last_landed

        if pick_base and pick_base != cand_sha:
            cp = git(tree, "cherry-pick", "-n", f"{pick_base}..{cand_sha}", check=False)
            if cp.returncode != 0:
                git(tree, "cherry-pick", "--abort", check=False)
                reason = "merge_conflict"
                raise RuntimeError(f"cherry-pick conflict applying {pick_base[:8]}..{cand_sha[:8]} onto {main_sha[:12]}")
        else:
            m_proc = git(tree, "merge", "--squash", cand_sha, check=False)
            if m_proc.returncode != 0:
                reason = "merge_conflict"
                raise RuntimeError(f"merge conflict merging {cand_sha[:12]} onto {main_sha[:12]}")

        if not git_out(tree, "status", "--porcelain"):
            reason = "empty_diff_after_merge"
            raise RuntimeError("candidate produced empty diff against main")

        # Initialize any submodules introduced by the candidate commit itself.
        if (tree / ".gitmodules").is_file():
            _init_local_submodules(repo, tree, extra_sources=[lane_repo])

        if args.skip_eval:
            # Used for unit-testing state machine / git landing without a GPU.
            delta_pct = float(sub.get("self_check", {}).get("quick_delta_pct") or -1.0)
            new_score_ms = max(0.0, state["current_score_ms"] * (1.0 + delta_pct / 100.0))
            verdict = "landed"
            reason = "pass_skip_eval"
        else:
            cand_bundle = work_root / "bundle"
            build_bundle(tree, cfg, cand_bundle)
            base_bundle = (odir / "bundles" / "current").resolve()

            gpu = cfg["run"]["gpu"]
            gpu_id = gpu.split(",")[0].strip() or "0"
            lock_path = odir / f"gpu{gpu_id}.lock"
            kern_bin = cfg["run"]["kern_bin"]
            weights = cfg["eval"]["weights"]
            tokenizer = cfg["eval"]["tokenizer"]

            kl_limit = args.kl if args.kl is not None else cfg["eval"].get("kl_limit")
            median_kl_limit = args.median_kl if args.median_kl is not None else cfg["eval"].get("median_kl_limit")
            max_regret_05 = args.max_regret_05 if args.max_regret_05 is not None else cfg["eval"].get("max_regret_05")
            max_regret_10 = args.max_regret_10 if args.max_regret_10 is not None else cfg["eval"].get("max_regret_10")
            max_regret_20 = args.max_regret_20 if args.max_regret_20 is not None else cfg["eval"].get("max_regret_20")
            e2e_first = bool(args.e2e_first or cfg["eval"].get("e2e_first", False))

            # 1. Span-level numerics gate (`kern test` with repeatable `--kernels`).
            chk = run_kern_check(
                kern_bin=kern_bin,
                base_bundle=base_bundle,
                cand_bundle=cand_bundle,
                weights=weights,
                tokenizer=tokenizer,
                gpu=gpu,
                capacity=int(cfg["eval"]["capacity"]),
                lock_path=lock_path,
                out_prefix=work_root / "check",
            )
            if not chk["pass"]:
                reason = f"kern_test_failed_rc_{chk['rc']}"
                raise RuntimeError(reason)

            def _run_e2e_gate() -> None:
                nonlocal kl_mean, e2e_metrics, reason
                anchor_rel = cfg["eval"].get("anchor_ref", "")
                if not anchor_rel:
                    return
                anchor_path = repo / anchor_rel
                e2e = run_e2e_smoke(
                    kern_bin=kern_bin,
                    cand_bundle=cand_bundle,
                    weights=weights,
                    reference_parquet=anchor_path,
                    gpu=gpu,
                    lock_path=lock_path,
                    out_prefix=work_root / "e2e_smoke",
                    kl_limit=kl_limit,
                    median_kl_limit=median_kl_limit,
                    max_regret_05=max_regret_05,
                    max_regret_10=max_regret_10,
                    max_regret_20=max_regret_20,
                )
                kl_mean = e2e.get("kl_mean")
                e2e_metrics = {
                    "mean_kl": e2e.get("kl_mean"),
                    "median_kl": e2e.get("median_kl"),
                    "p99_kl": e2e.get("p99_kl"),
                    "flips": e2e.get("flips"),
                    "regret_05": e2e.get("regret_05"),
                    "regret_10": e2e.get("regret_10"),
                    "regret_20": e2e.get("regret_20"),
                    "max_regret": e2e.get("max_regret"),
                }
                if not e2e["pass"]:
                    detail = "; ".join(e2e.get("guardrail_failures") or [f"rc={e2e['rc']}"])
                    reason = f"e2e_logits_failed ({detail})"
                    raise RuntimeError(reason)

            def _run_abba_gate() -> None:
                nonlocal abba_ran, delta_pct, guard_pct, new_score_ms, reason
                guard_rel = cfg["eval"].get("guard", "")
                pairs = args.ab_pairs if args.ab_pairs > 0 else int(cfg["eval"]["ab_pairs"])
                ab_res = run_ab(
                    kern_bin=kern_bin,
                    base_bundle=base_bundle,
                    cand_bundle=cand_bundle,
                    workload=repo / cfg["eval"]["workload"],
                    guard_workload=(repo / guard_rel) if guard_rel else None,
                    weights=weights,
                    tokenizer=tokenizer,
                    gpu=gpu,
                    lock_path=lock_path,
                    out_dir=work_root / "ab",
                    pairs=pairs,
                    prewarm=True,
                    gain_threshold_pct=float(cfg["eval"]["gain_threshold_pct"]),
                    guard_max_regress_pct=float(cfg["eval"]["guard_max_regress_pct"]),
                )
                abba_ran = True
                delta_pct = ab_res["delta_pct"]
                guard_pct = ab_res["guard_worst_pct"]
                new_score_ms = ab_res["b_median_ms"]
                if not ab_res["win"]:
                    reason = ab_res["reason"]
                    raise RuntimeError(reason)

            # 2 & 3. Run e2e-logits and ABBA+guard (fail-fast e2e first when configured).
            if e2e_first:
                _run_e2e_gate()
                _run_abba_gate()
            else:
                _run_abba_gate()
                _run_e2e_gate()

            verdict = "landed"
            reason = "pass"

        # Commit squashed changes in scratch worktree and fast-forward target_branch.
        if verdict == "landed" and not args.dry_run:
            git(tree, "add", "-A")
            git(tree, "commit", "-q", "-m", title)
            new_main_sha = git_out(tree, "rev-parse", "HEAD")

            cur_branch = git_out(repo, "rev-parse", "--abbrev-ref", "HEAD")
            if cur_branch == target_branch:
                git(repo, "merge", "--ff-only", "-q", new_main_sha)
            else:
                git(repo, "branch", "-f", target_branch, new_main_sha)

            if not args.skip_eval:
                final_bundle = odir / "bundles" / new_main_sha[:12]
                shutil.rmtree(final_bundle, ignore_errors=True)
                shutil.move(str(work_root / "bundle"), str(final_bundle))
                b_bench = work_root / "ab" / "b-0.json"
                if b_bench.is_file():
                    shutil.copyfile(b_bench, final_bundle / "bench.json")
                atomic_symlink_swap(odir / "bundles" / "current", new_main_sha[:12])

    except (RuntimeError, subprocess.CalledProcessError, OSError) as exc:
        if not reason:
            reason = f"build_or_exec_error: {exc}"
        verdict = "rejected"
    finally:
        # Preserve diagnostic logs before removing ephemeral scratch worktree.
        log_dir = odir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        for src_rel, dst_suffix in (
            ("check.log", "check.log"),
            ("ab/ab_verdict.json", "ab_verdict.json"),
            ("e2e_smoke.log", "e2e.log"),
        ):
            src_f = work_root / src_rel
            if src_f.is_file():
                try:
                    shutil.copyfile(src_f, log_dir / f"{sub_id}_{dst_suffix}")
                except OSError:
                    pass
        if tree.exists():
            git(repo, "worktree", "remove", "--force", str(tree), check=False)
        git(repo, "branch", "-D", land_branch, check=False)
        shutil.rmtree(work_root, ignore_errors=True)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "submission_id": sub_id,
                    "verdict": verdict,
                    "delta_pct": delta_pct,
                    "guard_max_pct": guard_pct,
                    "kl_mean": kl_mean,
                    "e2e": e2e_metrics or None,
                    "reason": reason,
                },
                indent=2,
            )
        )
        return

    with state_lock(odir):
        state = load_state(odir)
        _touch_budget(state)
        state["decisions"][cand_sha] = {
            "submission_id": sub_id,
            "lane": lane,
            "verdict": verdict,
            "against_main_sha": main_sha,
            "new_main_sha": new_main_sha,
            "delta_pct": delta_pct,
            "guard_max_pct": guard_pct,
            "kl_mean": kl_mean,
            "e2e": e2e_metrics or None,
            "reason": reason,
            "evaluated_at": utc_now(),
        }
        # Advance cursor past all contiguous already-decided queue entries.
        q_items = read_jsonl(odir / "queue.jsonl")
        cursor = int(state.get("queue_cursor", 0))
        while cursor < len(q_items) and q_items[cursor].get("sha") in state["decisions"]:
            cursor += 1
        state["queue_cursor"] = cursor

        if verdict == "landed" and new_main_sha:
            state["main_sha"] = new_main_sha
            state["current_score_ms"] = new_score_ms
            if lane in state.get("lanes", {}):
                state["lanes"][lane]["last_landed_sha"] = cand_sha
                prev_seen = state["lanes"][lane].get("last_seen_sha", "")
                if not prev_seen or git(lane_repo, "merge-base", "--is-ancestor", prev_seen, cand_sha, check=False).returncode == 0:
                    state["lanes"][lane]["last_seen_sha"] = cand_sha
            landed_count = sum(1 for d in state["decisions"].values() if d["verdict"] == "landed")
            _append_history_row(odir, landed_count, lane, new_main_sha[:12], delta_pct, new_score_ms, guard_pct, title)
            log_event(
                odir,
                "land_pass",
                submission_id=sub_id,
                lane=lane,
                sha=cand_sha,
                new_main_sha=new_main_sha,
                delta_pct=delta_pct,
                score_ms=new_score_ms,
                kl_mean=kl_mean,
            )
            # Notify submitting lane + broadcast to active peer lanes.
            for lname, linfo in state.get("lanes", {}).items():
                if linfo.get("status") not in ("running", "interrupted", "paused_quota"):
                    continue
                if lname == lane:
                    write_inbox(
                        odir,
                        lname,
                        "land_accepted",
                        new_main_sha[:12],
                        f"{sub_id} landed ({delta_pct:+.2f}%, main={new_score_ms:.4f}ms): {title}",
                        action="continue",
                    )
                else:
                    write_inbox(
                        odir,
                        lname,
                        "main_moved",
                        new_main_sha[:12],
                        f"lane `{lane}` landed {delta_pct:+.2f}% ({title}); main is now {new_main_sha[:12]}.",
                        action="keep_comparing_against_your_base_sha_or_rebase_at_clean_boundary",
                    )
        else:
            log_event(
                odir,
                "land_reject",
                submission_id=sub_id,
                lane=lane,
                sha=cand_sha,
                delta_pct=delta_pct,
                guard_max_pct=guard_pct,
                kl_mean=kl_mean,
                reason=reason,
            )
            if lane in state.get("lanes", {}):
                action = "rebase_onto_main_and_resubmit" if reason == "merge_conflict" else "analyze_and_pivot"
                parts: list[str] = []
                if abba_ran:
                    parts.append(f"delta={delta_pct:+.2f}%, guard={guard_pct:+.2f}%")
                if kl_mean is not None:
                    parts.append(f"kl={kl_mean:.3e}")
                metrics_str = f" ({', '.join(parts)})" if parts else ""
                write_inbox(
                    odir,
                    lane,
                    "land_rejected",
                    state["main_sha"][:12],
                    f"{sub_id} ({cand_sha[:8]}) rejected: {reason}{metrics_str}.",
                    action=action,
                )
        save_state(odir, state)

    print(
        json.dumps(
            {
                "submission_id": sub_id,
                "verdict": verdict,
                "delta_pct": delta_pct,
                "kl_mean": kl_mean,
                "reason": reason,
                "new_main_sha": new_main_sha,
            },
            indent=2,
        )
    )


def cmd_tell(args: argparse.Namespace) -> None:
    repo = resolve_main_repo(args.repo)
    odir = opt_dir(repo)
    with state_lock(odir):
        state = load_state(odir)
        targets = list(state.get("lanes", {}).keys()) if args.all else [args.lane]
        for lname in targets:
            if lname not in state.get("lanes", {}):
                raise SystemExit(f"unknown lane: {lname}")
            write_inbox(odir, lname, args.kind, state["main_sha"][:12], args.summary, action=args.action)
        log_event(odir, "tell", lanes=targets, kind=args.kind, summary=args.summary)
    print(f"notified {', '.join(targets)}")


def cmd_close_lane(args: argparse.Namespace) -> None:
    main_repo = resolve_main_repo(args.repo)
    odir = opt_dir(main_repo)
    lane_dir = odir / "lanes" / args.lane
    payload = {"lane": args.lane, "reason": args.reason, "ts": utc_now()}
    try:
        (lane_dir / "closed.json").write_text(json.dumps(payload, indent=2) + "\n")
        (lane_dir / "control.json").write_text(json.dumps({"desired": "closed", "updated_at": utc_now()}) + "\n")
        with state_lock(odir):
            state = load_state(odir)
            if args.lane in state.get("lanes", {}):
                state["lanes"][args.lane]["status"] = "closed"
            save_state(odir, state)
            log_event(odir, "lane_closed", lane=args.lane, reason=args.reason)
    except PermissionError:
        # Fallback inside read-only sandbox: drop sentinel at lane repo root (even if invoked from a subdir).
        lane_repo = lane_dir / "repo"
        dst_root = lane_repo if lane_repo.is_dir() else Path.cwd()
        (dst_root / ".kern-closed.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"closed lane `{args.lane}`: {args.reason}")


def _stop_lane_process(odir: Path, cfg: dict[str, Any], lane: str, desired: str) -> None:
    lane_dir = odir / "lanes" / lane
    if lane_dir.is_dir():
        (lane_dir / "control.json").write_text(json.dumps({"desired": desired, "updated_at": utc_now()}) + "\n")
        for pf in (lane_dir / ".hmz.pid", lane_dir / ".supervisor.pid"):
            if pf.is_file():
                try:
                    pid = int(pf.read_text().strip())
                    os.killpg(pid, signal.SIGTERM)
                except Exception:
                    pass
    session = cfg["run"]["tmux_session"]
    subprocess.run(["tmux", "kill-window", "-t", f"{session}:{lane}"], capture_output=True)


def cmd_retire(args: argparse.Namespace) -> None:
    repo = resolve_main_repo(args.repo)
    odir = opt_dir(repo)
    cfg = load_config(odir)
    _stop_lane_process(odir, cfg, args.lane, "retire")
    with state_lock(odir):
        state = load_state(odir)
        if args.lane in state.get("lanes", {}):
            state["lanes"][args.lane]["status"] = "retired"
            state["lanes"][args.lane]["pid"] = None
        save_state(odir, state)
        log_event(odir, "lane_retired", lane=args.lane, reason=args.reason)
    print(f"retired lane `{args.lane}`")


def cmd_stop(args: argparse.Namespace) -> None:
    repo = resolve_main_repo(args.repo)
    odir = opt_dir(repo)
    cfg = load_config(odir)
    with state_lock(odir):
        state = load_state(odir)
        _touch_budget(state)
        for lane, info in state.get("lanes", {}).items():
            if info.get("status") == "running":
                _stop_lane_process(odir, cfg, lane, "pause")
                info["status"] = "interrupted"
                info["pid"] = None
        state["phase"] = "CONVERGED" if args.converged else "STOPPED"
        save_state(odir, state)
        log_event(odir, "run_stopped", phase=state["phase"])
    print(f"stopped all running lanes (phase={state['phase']}); state preserved under .kern/optimize/ for resume")


def cmd_wait(args: argparse.Namespace) -> None:
    """Event-driven wait: returns early on new submission or lane status change."""
    repo = resolve_main_repo(args.repo)
    odir = opt_dir(repo)
    cfg = load_config(odir)
    deadline = time.monotonic() + args.timeout

    with state_lock(odir):
        state = load_state(odir)
        initial_statuses = {k: v["status"] for k, v in state.get("lanes", {}).items()}

    while True:
        with state_lock(odir):
            state = load_state(odir)
            _reconcile_unlocked(repo, odir, cfg, state)
            save_state(odir, state)
            pending = _pending_queue(odir, state)
            cur_statuses = {k: v["status"] for k, v in state.get("lanes", {}).items()}
            next_action = _compute_next_action(odir, state)

        if pending:
            print(f"EVENT: submission_ready count={len(pending)} NEXT_ACTION={next_action}")
            return
        if cur_statuses != initial_statuses:
            print(f"EVENT: lane_state_changed NEXT_ACTION={next_action}")
            return
        if time.monotonic() >= deadline:
            print(f"EVENT: timeout NEXT_ACTION={next_action}")
            return
        time.sleep(args.poll)


def cmd_mark_lane(args: argparse.Namespace) -> None:
    repo = resolve_main_repo(args.repo)
    odir = opt_dir(repo)
    with state_lock(odir):
        state = load_state(odir)
        if args.lane in state.get("lanes", {}):
            state["lanes"][args.lane]["status"] = args.status
            if args.status != "running":
                state["lanes"][args.lane]["pid"] = None
        if args.status == "paused_quota":
            all_paused = all(
                v["status"] in ("paused_quota", "closed", "retired", "interrupted")
                for v in state.get("lanes", {}).values()
            )
            if all_paused:
                state["phase"] = "PAUSED_QUOTA"
        save_state(odir, state)
        log_event(odir, f"lane_{args.status}", lane=args.lane, detail=args.detail)


def cmd_trace(args: argparse.Namespace) -> None:
    repo = resolve_main_repo(args.repo)
    cmd = [sys.executable, str(TRACE_ANALYZER), "--repo", str(repo), "--mode", "optimize"]
    if args.since:
        cmd.extend(["--since", args.since])
    if args.until:
        cmd.extend(["--until", args.until])
    if args.harness:
        cmd.extend(["--harness", args.harness])
    for s in args.session or []:
        cmd.extend(["--session", s])
    for t in args.transcript or []:
        cmd.extend(["--transcript", t])
    if args.out:
        cmd.extend(["--out", args.out])
    if args.json_out:
        cmd.extend(["--json-out", args.json_out])
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        sys.exit(rc)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=None, help="Path to main model repository")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_init = sub.add_parser("init", help="Initialize .kern/optimize/ state and baseline")
    sp_init.add_argument("--arch", default="")
    sp_init.add_argument("--profile", default="serve")
    sp_init.add_argument("--branch", default="")
    sp_init.add_argument("--gpu", default="0")
    sp_init.add_argument("--hours", type=float, default=8.0)
    sp_init.add_argument("--agent", default="claude/claude-opus-5-5:max")
    sp_init.add_argument("--weights", action="append", default=[])
    sp_init.add_argument("--tokenizer", default="")
    sp_init.add_argument("--workload", default="")
    sp_init.add_argument("--guard", default="")
    sp_init.add_argument("--anchor-ref", default="", help="Path to frozen smoke_reference.parquet")
    sp_init.add_argument("--build-cmd", default="")
    sp_init.add_argument("--gen-cmd", default="")
    sp_init.add_argument("--capacity", type=int, default=8192)
    sp_init.add_argument("--gain-threshold", type=float, default=-0.5)
    sp_init.add_argument("--guard-max-regress", type=float, default=2.0)
    sp_init.add_argument("--ab-pairs", type=int, default=2)
    sp_init.add_argument("--kl", type=float, default=None, help="Optional e2e-logits --kl limit in nats")
    sp_init.add_argument("--median-kl", type=float, default=None, help="Optional e2e-logits median KL guardrail")
    sp_init.add_argument("--max-regret-05", type=int, default=None, help="Max flips with regret >= 0.5 nats")
    sp_init.add_argument("--max-regret-10", type=int, default=None, help="Max flips with regret >= 1.0 nats")
    sp_init.add_argument("--max-regret-20", type=int, default=None, help="Max flips with regret >= 2.0 nats")
    sp_init.add_argument("--e2e-first", action="store_true", help="Run e2e-logits before ABBA to fail fast")
    sp_init.add_argument("--tmux-session", default="")
    sp_init.add_argument("--kern-bin", default="", help="Path to kern binary (default: KERN_BIN -> PATH -> ../kern/target/release/kern)")
    sp_init.add_argument("--hmz-bin", default=os.environ.get("HMZ_BIN", "hmz"))
    sp_init.add_argument("--skip-baseline", action="store_true")
    sp_init.add_argument("--allow-dirty", action="store_true")
    sp_init.add_argument("--force", action="store_true", help="Overwrite existing .kern/optimize/state.json")

    sp_status = sub.add_parser("status", help="Inspect state and optionally reconcile after crash")
    sp_status.add_argument("--reconcile", action="store_true")
    sp_status.add_argument("--json", action="store_true", dest="as_json")

    sp_spawn = sub.add_parser("spawn", help="Create shared clone & launch worker lane in tmux")
    sp_spawn.add_argument("--lane", required=True)
    sp_spawn.add_argument("--scope", required=True, help="Comma-separated assigned ops")
    sp_spawn.add_argument("--brief", default="")
    sp_spawn.add_argument("--brief-file", default="")
    sp_spawn.add_argument("--minutes", type=int, default=90)
    sp_spawn.add_argument("--no-launch", action="store_true")

    sp_resume = sub.add_parser("resume-lanes", help="Respawn interrupted or quota-paused lanes")
    sp_resume.add_argument("--lane", default="")
    sp_resume.add_argument("--minutes", type=int, default=90)
    sp_resume.add_argument("--stagger", type=float, default=3.0, help="Seconds between launching multiple lanes")
    sp_resume.add_argument("--no-launch", action="store_true")

    sp_submit = sub.add_parser("submit", help="Enqueue a verified local commit from a worker lane")
    sp_submit.add_argument("--lane", required=True)
    sp_submit.add_argument("--sha", default="HEAD")
    sp_submit.add_argument("--title", default="")
    sp_submit.add_argument("--quick-delta", type=float, default=None)
    sp_submit.add_argument("--ops", default="")

    sp_land = sub.add_parser("land", help="Verify and land next queued submission in scratch worktree")
    sp_land.add_argument("--submission", default="")
    sp_land.add_argument("--retry", action="store_true", help="Re-evaluate a previously decided submission")
    sp_land.add_argument("--ab-pairs", type=int, default=0, help="Override config.toml ab_pairs (0 = use config)")
    sp_land.add_argument("--kl", type=float, default=None, help="Override config.toml e2e-logits --kl limit")
    sp_land.add_argument("--median-kl", type=float, default=None, help="Override median KL guardrail")
    sp_land.add_argument("--max-regret-05", type=int, default=None, help="Override max flips with regret >= 0.5")
    sp_land.add_argument("--max-regret-10", type=int, default=None, help="Override max flips with regret >= 1.0")
    sp_land.add_argument("--max-regret-20", type=int, default=None, help="Override max flips with regret >= 2.0")
    sp_land.add_argument("--e2e-first", action="store_true", help="Run e2e-logits before ABBA to fail fast")
    sp_land.add_argument("--dry-run", action="store_true")
    sp_land.add_argument("--skip-eval", action="store_true")

    sp_tell = sub.add_parser("tell", help="Append structured message to lane inbox.jsonl")
    sp_tell.add_argument("--lane", default="")
    sp_tell.add_argument("--all", action="store_true")
    sp_tell.add_argument("--kind", default="note")
    sp_tell.add_argument("--summary", required=True)
    sp_tell.add_argument("--action", default="continue")

    sp_close = sub.add_parser("close-lane", help="Mark lane closed after hitting roofline ceiling")
    sp_close.add_argument("--lane", required=True)
    sp_close.add_argument("--reason", required=True)

    sp_retire = sub.add_parser("retire", help="Stop and retire a lane")
    sp_retire.add_argument("--lane", required=True)
    sp_retire.add_argument("--reason", default="retired")

    sp_stop = sub.add_parser("stop", help="Stop all lanes cleanly while preserving state for resume")
    sp_stop.add_argument("--converged", action="store_true")

    sp_wait = sub.add_parser("wait", help="Wait for next submission or lane state change")
    sp_wait.add_argument("--timeout", type=int, default=300)
    sp_wait.add_argument("--poll", type=int, default=5)

    sp_trace = sub.add_parser("trace", help="Generate deterministic trace & efficiency telemetry from logs/transcripts")
    sp_trace.add_argument("--since", default="")
    sp_trace.add_argument("--until", default="")
    sp_trace.add_argument("--harness", default="auto", choices=("auto", "agy", "claude", "codex", "none"))
    sp_trace.add_argument("--session", action="append", default=[])
    sp_trace.add_argument("--transcript", action="append", default=[])
    sp_trace.add_argument("--out", default="", help="Output Markdown path (default: stdout)")
    sp_trace.add_argument("--json-out", default="", help="Optional structured JSON output path")

    sp_mark = sub.add_parser("_mark-lane", help=argparse.SUPPRESS)
    sp_mark.add_argument("--lane", required=True)
    sp_mark.add_argument("--status", required=True)
    sp_mark.add_argument("--detail", default="")

    args = ap.parse_args()
    dispatch = {
        "init": cmd_init,
        "status": cmd_status,
        "spawn": cmd_spawn,
        "resume-lanes": cmd_resume_lanes,
        "submit": cmd_submit,
        "land": cmd_land,
        "tell": cmd_tell,
        "close-lane": cmd_close_lane,
        "retire": cmd_retire,
        "stop": cmd_stop,
        "wait": cmd_wait,
        "trace": cmd_trace,
        "_mark-lane": cmd_mark_lane,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
