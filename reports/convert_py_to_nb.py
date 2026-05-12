#!/usr/bin/env python3
"""Convert a .py file with # %% cell markers to a Jupyter .ipynb notebook.

Usage:
    python reports/convert_py_to_nb.py                          # default paths
    python reports/convert_py_to_nb.py --input file.py          # custom input
    python reports/convert_py_to_nb.py --input file.py --output file.ipynb

Cell markers:
    # %%          → code cell
    # %% [markdown] → markdown cell

The converter reads the .py file line by line, splits on cell markers,
and builds a valid nbformat notebook object.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import nbformat


def parse_cells(source: str) -> list[tuple[str, str]]:
    """Parse .py source into (cell_type, content) tuples.

    Splits on # %% (code) and # %% [markdown] markers.
    The marker line itself is stripped from the content.
    """
    lines = source.splitlines()
    # Pattern matches: # %%  or # %% [markdown]  (with optional whitespace)
    marker_re = re.compile(
        r"^\s*#\s*%%(\s*\[\s*markdown\s*\])?\s*$"
    )

    cells: list[tuple[str, str]] = []
    current_type: str = "code"  # default first cell is code
    current_lines: list[str] = []

    for line in lines:
        m = marker_re.match(line)
        if m:
            # Save previous cell if non-empty
            if current_lines:
                content = "\n".join(current_lines)
                if current_type == "markdown":
                    content = re.sub(r"^#\s?", "", content, flags=re.MULTILINE)
                cells.append((current_type, content))
            # Determine new cell type
            if m.group(1) is not None:
                current_type = "markdown"
            else:
                current_type = "code"
            current_lines = []
        else:
            current_lines.append(line)

    # Save last cell
    if current_lines:
        content = "\n".join(current_lines)
        if current_type == "markdown":
            content = re.sub(r"^#\s?", "", content, flags=re.MULTILINE)
        cells.append((current_type, content))

    return cells


def build_notebook(cells: list[tuple[str, str]]) -> nbformat.NotebookNode:
    """Build an nbformat notebook from (cell_type, content) tuples."""
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {
        "codemirror_mode": {"name": "ipython", "version": 3},
        "file_extension": ".py",
        "mimetype": "text/x-python",
        "name": "python",
        "nbconvert_exporter": "python",
        "pygments_lexer": "ipython3",
        "version": "3.13.13",
    }

    for cell_type, content in cells:
        if cell_type == "markdown":
            cell = nbformat.v4.new_markdown_cell(content)
        else:
            cell = nbformat.v4.new_code_cell(content)
        nb.cells.append(cell)

    return nb


def convert_py_to_nb(input_path: str, output_path: str) -> None:
    """Convert a .py file to a .ipynb notebook.

    Args:
        input_path: Path to the input .py file.
        output_path: Path for the output .ipynb file.
    """
    src = Path(input_path)
    if not src.exists():
        print(f"Error: {input_path} not found.", file=sys.stderr)
        sys.exit(1)

    source = src.read_text(encoding="utf-8")
    cells = parse_cells(source)

    if not cells:
        print("Warning: No cells found in input file.", file=sys.stderr)

    nb = build_notebook(cells)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(out))

    code_count = sum(1 for t, _ in cells if t == "code")
    md_count = sum(1 for t, _ in cells if t == "markdown")
    print(f"Converted {len(cells)} cells ({code_count} code, {md_count} markdown)")
    print(f"Output: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a .py file with # %% cell markers to a Jupyter .ipynb notebook."
    )
    parser.add_argument(
        "--input", "-i",
        default="reports/relatorio_executivo.py",
        help="Path to the input .py file (default: reports/relatorio_executivo.py)",
    )
    parser.add_argument(
        "--output", "-o",
        default="reports/relatorio_executivo.ipynb",
        help="Path for the output .ipynb file (default: reports/relatorio_executivo.ipynb)",
    )
    args = parser.parse_args()
    convert_py_to_nb(args.input, args.output)


if __name__ == "__main__":
    main()
