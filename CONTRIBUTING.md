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
