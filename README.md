# kern-skills

Agent Skills for GPU kernel development on [`kern`](https://github.com/pegainfer-project/kern)
and the `kern-xx` model repositories.

## Skills

| Skill | Use it for | Source |
| --- | --- | --- |
| `gpu-roofline` | Practical GPU ceilings and speed-of-light scoring. | Vendored (`gpu-roofline/`). |
| `kern-bringup` | Model bringup inside a `kern-<model>` repo (created from [`kern-template`](https://github.com/pegainfer-project/kern-template)). | Vendored (`kern-bringup/`). |
| `kern-optimize` | Multi-agent, resumable kernel optimization loop under `.kern/optimize/`. | Vendored (`kern-optimize/`). |
| `kern-explore` | Frontier exploration (`compression`, `speculation`, etc.) & multi-branch `integrate` under `.kern/explore/`. | Vendored (`kern-explore/`). |
| `KernelWiki` | Blackwell/Hopper kernel techniques and PR references. | `mit-han-lab/KernelWiki` (submodule). |
| `ncu-report-skill` | Nsight Compute collection, metrics, stalls, timelines. | `mit-han-lab/ncu-report-skill` (submodule). |

## Install

Skill directories per harness:

- Claude Code — `~/.claude/skills`
- Codex CLI — `~/.agents/skills`
- Antigravity CLI — `~/.gemini/config/skills`

```bash
git clone --recurse-submodules git@github.com:pegainfer-project/kern-skills.git ~/kern-skills

repo=~/kern-skills
for harness in ~/.claude ~/.agents ~/.gemini/config; do
  mkdir -p "$harness/skills"
  for skill in gpu-roofline kern-bringup kern-optimize kern-explore KernelWiki ncu-report-skill; do
    target="$harness/skills/$skill"
    if [ -e "$target" ] && [ ! -L "$target" ]; then
      echo "skip $target: remove the existing copy first"
      continue
    fi
    ln -sfn "$repo/$skill" "$target"
  done
done
```

Verify with `ls -l ~/.claude/skills`. If a harness does not follow symlinks,
copy the skill directories instead:

```bash
repo=~/kern-skills
for harness in ~/.claude ~/.agents ~/.gemini/config; do
  for skill in gpu-roofline kern-bringup kern-optimize kern-explore KernelWiki ncu-report-skill; do
    mkdir -p "$harness/skills/$skill"
    rsync -a --exclude .git "$repo/$skill/" "$harness/skills/$skill/"
  done
done
```

## Update

```bash
git -C ~/kern-skills pull --ff-only
git -C ~/kern-skills submodule update --init --recursive
```

Symlinked installs follow automatically; copied installs must be re-copied.

## Notes

- Before using `gpu-roofline`, see its [README](gpu-roofline/README.md) for
  optional installs (`nvbandwidth`, `cutlass_profiler`, `nccl-tests`).
- Before using `kern-bringup`, see its [README](kern-bringup/README.md) for
  required tools (`kern`, `kern-serve`, CUDA Toolkit, `lm-eval`).
- Before using `kern-optimize`, see its [README](kern-optimize/README.md) for
  required tools (`hmz`, `tmux`, `kern`).
- Before using `kern-explore`, see its [README](kern-explore/README.md) for
  track selection (`compression`, `speculation`), `integrate` mode, and shared
  GPU locking.
- `git -C ~/kern-skills submodule status` shows the pinned commits.
