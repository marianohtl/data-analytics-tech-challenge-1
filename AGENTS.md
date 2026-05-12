# engenharia-ia

## Toolchain

- **Package manager**: `uv` (not pip/poetry). Install deps with `uv sync`, run scripts with `uv run`.
- **Python**: 3.13+ (enforced by `pyproject.toml` and `.python-version`).
- **Build backend**: `uv_build>=0.11.8,<0.12.0`.

## Structure

- src-layout: package at `src/fase_1/`
- CLI entry: `fase-1` command resolves to `fase_1:main`

## Gaps (nothing configured yet)

- No test framework, no linting, no typechecking, no CI, no pre-commit.

## Reports

- **Source of truth**: `reports/relatorio_executivo.py` (Python file with `# %%` cell markers)
- **Cell markers**: `# %%` = code cell, `# %% [markdown]` = markdown cell
- **Convert to notebook**: `uv run python reports/convert_py_to_nb.py`
- **Run as script** (generates PNGs): `uv run python reports/relatorio_executivo.py`
- **Generate PDF**: `uv run bash scripts/generate_report.sh`
- **PDF flags**: `--execute` (PNGs only), `--pdf` (PDF only), `--all` (default)

## Planning

- Ask `@planning` to split any feature into atomic, commit-sized tasks.
- Plans are written to `plans/<YYYYMMDDHHMMSS>-<slug>.md` (no separators in timestamp, e.g. `20260508223223-fase-1-demo.md`) with a timestamp header.
- Before implementing, always read the latest plan file — it overrides any verbal instructions.
- After each task, commit with a conventional commit message before proceeding to the next.
