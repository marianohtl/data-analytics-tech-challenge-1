#!/usr/bin/env bash
# =============================================================================
# Generate Executive Report PDF from relatorio_executivo.py
# =============================================================================
#
# Usage:
#   uv run bash scripts/generate_report.sh              # full pipeline (default)
#   uv run bash scripts/generate_report.sh --execute    # only generate PNGs
#   uv run bash scripts/generate_report.sh --pdf        # only generate PDF
#
# Steps:
#   1. Check dependencies (xelatex, Python packages)
#   2. Check data files (JSON outputs, shapefile)
#   3. Convert .py → .ipynb
#   4. Execute notebook (generates all PNGs)
#   5. Export to PDF
#
set -euo pipefail

SCRIPT_DIR="$(dirname "${BASH_SOURCE[0]}")"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
PY_FILE="$PROJECT_DIR/reports/relatorio_executivo.py"
NOTEBOOK="$PROJECT_DIR/reports/relatorio_executivo.ipynb"
PDF="$PROJECT_DIR/reports/relatorio_executivo.pdf"
CONVERTER="$PROJECT_DIR/reports/convert_py_to_nb.py"

MODE="all"

for arg in "$@"; do
    case "$arg" in
        --execute) MODE="execute" ;;
        --pdf)     MODE="pdf" ;;
        --all)     MODE="all" ;;
        *) echo "Uso: $0 [--execute|--pdf|--all]" >&2; exit 1 ;;
    esac
done

cd "$PROJECT_DIR"

# ---------------------------------------------------------------------------
# Step 1: Check dependencies
# ---------------------------------------------------------------------------
echo "=== Verificando dependências ==="

if ! command -v xelatex &>/dev/null; then
    echo "  ERRO: xelatex não encontrado no PATH."
    echo "  Instale: sudo apt install texlive-xetex texlive-latex-recommended texlive-fonts-recommended"
    exit 1
fi
echo "  xelatex OK"

uv run python -c "import nbformat, nbconvert, matplotlib, geopandas" 2>/dev/null || {
    echo "  ERRO: dependências Python ausentes (nbformat, nbconvert, matplotlib, geopandas)"
    exit 1
}
echo "  Python packages OK"

# ---------------------------------------------------------------------------
# Step 2: Check data files
# ---------------------------------------------------------------------------
echo ""
echo "=== Verificando dados de entrada ==="

if [ ! -d "data/processed/analysis_output" ]; then
    echo "  ERRO: data/processed/analysis_output/ não encontrado."
    echo "  Execute: uv run fase-1 --all-analyses"
    exit 1
fi

JSON_COUNT=$(find data/processed/analysis_output/ -name "*.json" 2>/dev/null | wc -l)
if [ "$JSON_COUNT" -eq 0 ]; then
    echo "  ERRO: nenhum JSON em data/processed/analysis_output/"
    exit 1
fi
echo "  $JSON_COUNT arquivos JSON OK"

if [ ! -f "data/shapefiles/BrasilUFPolygon.shp" ]; then
    echo "  ERRO: shapefile não encontrado"
    exit 1
fi
echo "  Shapefile OK"

# ---------------------------------------------------------------------------
# Step 3: Convert .py → .ipynb
# ---------------------------------------------------------------------------
echo ""
echo "=== Convertendo .py → .ipynb ==="

if [ ! -f "$PY_FILE" ]; then
    echo "  ERRO: $PY_FILE não encontrado"
    exit 1
fi

if [ ! -f "$CONVERTER" ]; then
    echo "  ERRO: $CONVERTER não encontrado"
    exit 1
fi

uv run python "$CONVERTER" --input "$PY_FILE" --output "$NOTEBOOK"

# ---------------------------------------------------------------------------
# Step 4: Execute notebook (generate PNGs)
# ---------------------------------------------------------------------------
if [ "$MODE" = "execute" ] || [ "$MODE" = "all" ]; then
    echo ""
    echo "=== Executando notebook ==="

    uv run python << 'PYEOF'
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

with open("reports/relatorio_executivo.ipynb") as f:
    nb = nbformat.read(f, as_version=4)

ep = ExecutePreprocessor(timeout=600, kernel_name="python3")
ep.preprocess(nb, {"metadata": {"path": "."}})

with open("reports/relatorio_executivo.ipynb", "w") as f:
    nbformat.write(nb, f)

print("  Notebook executado com sucesso.")
PYEOF
fi

if [ "$MODE" = "execute" ]; then
    echo ""
    echo "=== Concluído (modo --execute) ==="
    echo "  PNGs gerados em reports/"
    exit 0
fi

# ---------------------------------------------------------------------------
# Step 5: Export to PDF
# ---------------------------------------------------------------------------
echo ""
echo "=== Gerando PDF ==="

uv run jupyter nbconvert \
    --to pdf \
    --no-input \
    --template-file scripts/reports_template/index.tex.j2 \
    --output relatorio_executivo.pdf \
    reports/relatorio_executivo.ipynb

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
echo ""
echo "=== Resultado ==="

if [ -f "$PDF" ]; then
    PDF_SIZE=$(du -h "$PDF" | cut -f1)
    echo "  PDF: $PDF"
    echo "  Tamanho: $PDF_SIZE"
    echo ""
    echo "  Relatório pronto!"
else
    echo "  ERRO: PDF não foi gerado."
    exit 1
fi
