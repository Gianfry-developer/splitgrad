# Contributing

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # Linux: source .venv/bin/activate
pip install -e ".[dev,examples]"
```

## Before every commit

```powershell
scripts\check-local.ps1             # ruff check, ruff format --check, pytest
```

Tests marked `npu` need real hardware and are skipped by default
(`pytest -m npu` to run them).

## Rules

- Every new backend operation comes with a test comparing it to the
  `reference` backend.
- Benchmarks and experiments write their results to files; no numbers
  quoted from memory.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/)
  (`feat(offload): ...`, `fix(nn): ...`, `docs: ...`) and are signed off
  (`git commit -s`).
- Never commit datasets, models or compiled NPU binaries (`.xclbin`).

## Branches

- `main`: stable code only; every commit passes `scripts\check-local.ps1`
  and, when NPU code changes, `pytest -m npu` in the IRON environment.
- One branch per topic, created from `main` and merged back (or kept apart)
  when it is stable:
  - `paper`: the arXiv draft (`paper/`), regenerated from the benchmark data;
  - `feat/<name>`: new features (e.g. `feat/forward-only-training`);
  - `fix/<name>`, `docs/<name>`, `bench/<name>` for the other kinds of work.
- Merge `main` into a long-lived topic branch to pick up fixes; do not
  rewrite history that has been pushed.

## Line endings

`.gitattributes` stores every text file with LF (PowerShell scripts with
CRLF). Configure editors to keep LF in the working copy so that `git add`
does not warn about conversions.
