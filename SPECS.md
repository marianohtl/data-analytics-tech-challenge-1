# fase-1 — SPECS

## Overview

CLI tool built with Python 3.13+ and uv. Skeleton project — no functionality implemented yet.

## Project layout

```
.
├── pyproject.toml          # project config, build, CLI entry
├── .python-version         # pinned 3.13
├── .gitignore
└── src/
    └── fase_1/
        └── __init__.py     # main() — CLI entry point
```

## Dev commands

| Action           | Command                                                             |
| ---------------- | ------------------------------------------------------------------- |
| Install deps     | `uv sync`                                                           |
| Run CLI          | `uv run fase-1`                                                     |
| Add dep          | `uv add <package>`                                                  |
| Dev dep          | `uv add --dev <package>`                                            |
| Run tests        | `uv run pytest`                                                     |
| Coverage report  | `uv run pytest --cov=fase_1 --cov-report=term-missing`              |
| Mutation testing | `uv run mutatest`                                                   |
| Full gate        | `uv run pytest --cov=fase_1 --cov-fail-under=80 && uv run mutatest` |

## Testing — Classical/Detroit school

- **Style**: tests written before or alongside code; each test is self-contained, isolated, and mirrors production structure. No mocks by default — use real objects.
- **Framework**: `pytest`
- **Coverage gate**: `--cov-fail-under=80` (minimum 80% line coverage)
- **Mutation gate**: `mutatest` — all mutants must be killed (exit code 0)
- **Dev deps**: `pytest`, `pytest-cov`, `coverage[toml]`, `mutatest`

## Current state

- **CLI**: Does nothing
- **Tests**: none
- **Coverage / mutation gates**: not configured
- **Lint / typecheck**: none
- **CI / pre-commit**: none
- **Dependencies**: none

## Next steps

1. Add test tooling: `uv add --dev pytest pytest-cov coverage mutatest`
2. Add `pytest.ini` or `[tool.pytest.ini_options]` to `pyproject.toml` with coverage and mutation config
3. Implement functionality → test → verify gates
