# AGENTS.md

Agent Skills for GPU kernel work on `kern` and the `kern-xx` model repositories.
Every skill is a self-contained `<skill-name>/SKILL.md` at the repository root.

## Layout

- `gpu-roofline/`, `kern-bringup/`, `kern-optimize/`, `kern-explore/` — vendored; edit and commit them here.
- `KernelWiki/`, `ncu-report-skill/` — git submodules; do not commit changes
  inside them. Move a pin with `git submodule update --remote <name>`, then
  commit the gitlink.

## Commits

- Conventional Commits: `<type>: <subject>`, scope optional.
- One line only: no body, no `Co-Authored-By` or other trailers.
- Lowercase subject, no trailing period, one logical change per commit.

Example: `chore: add gpu-roofline skill`

## Skills

- Directory name matches the frontmatter `name`.
- Self-contained: no absolute paths, build output, virtualenvs, or caches.
- Adding, removing, or renaming a skill updates `README.md` in the same commit.

## Installation

Installs are user-level (`~/.claude/skills`, `~/.agents/skills`,
`~/.gemini/config/skills`); see `README.md`. This repository is the source of truth:
edit skills here, never an installed copy.
