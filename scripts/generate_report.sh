#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(dirname "${BASH_SOURCE[0]}")"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
NOTEBOOK="$PROJECT_DIR/reports/relatorio_executivo.ipynb"
PDF="$PROJECT_DIR/reports/relatorio_executivo.pdf"

FORCE=0
NO_EXPORT=0

for arg in "$@"; do
    case "$arg" in
        --force)     FORCE=1 ;;
        --no-export) NO_EXPORT=1 ;;
        *) echo "Argumento desconhecido: $arg" >&2; exit 1 ;;
    esac
done

cd "$PROJECT_DIR"

echo "=== Verificando dados de entrada ==="

if [ ! -d "data/processed/analysis_output" ]; then
    echo "ERRO: diretório data/processed/analysis_output/ não encontrado."
    echo "Execute primeiro: uv run fase-1 --all-analyses"
    exit 1
fi

JSON_COUNT=$(find data/processed/analysis_output/ -name "*.json" | wc -l)
if [ "$JSON_COUNT" -eq 0 ]; then
    echo "ERRO: nenhum arquivo JSON encontrado em data/processed/analysis_output/"
    echo "Execute primeiro: uv run fase-1 --all-analyses"
    exit 1
fi
echo "  $JSON_COUNT arquivos JSON encontrados."

if [ ! -f "data/shapefiles/BrasilUFPolygon.shp" ]; then
    echo "ERRO: shapefile data/shapefiles/BrasilUFPolygon.shp não encontrado."
    exit 1
fi
echo "  Shapefile OK."

echo ""
echo "=== Verificando dependências ==="

uv run python -c "import nbformat, nbconvert, matplotlib, geopandas" 2>/dev/null || {
    echo "ERRO: uma ou mais dependências não estão instaladas (nbformat, nbconvert, matplotlib, geopandas)."
    exit 1
}
echo "  Dependências Python OK"

if ! command -v xelatex &>/dev/null; then
    echo "ERRO: xelatex não encontrado no PATH."
    echo "Instale: sudo apt install texlive-xetex texlive-latex-recommended texlive-fonts-recommended"
    exit 1
fi
echo "  xelatex OK"

echo ""
echo "=== Preparando diretórios ==="

mkdir -p reports

if [ ! -f "$NOTEBOOK" ]; then
    echo "ERRO: notebook não encontrado em $NOTEBOOK"
    exit 1
fi

echo ""
echo "=== Executando notebook ==="

run_notebook() {
    PYTHONWARNINGS=ignore uv run python << 'PYEOF'
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

with open("reports/relatorio_executivo.ipynb") as f:
    nb = nbformat.read(f, as_version=4)

ep = ExecutePreprocessor(timeout=600, kernel_name="python3")
ep.preprocess(nb, {"metadata": {"path": "."}})

with open("reports/relatorio_executivo.ipynb", "w") as f:
    nbformat.write(nb, f)

print("Notebook executado com sucesso.")
PYEOF
}

if [ "$FORCE" -eq 0 ] && [ -f "$PDF" ]; then
    HAS_OUTPUTS=$(uv run python -c "
import nbformat
with open('$NOTEBOOK') as f:
    nb = nbformat.read(f, as_version=4)
code_cells = [c for c in nb.cells if c.cell_type == 'code']
has_outputs = any(c.get('outputs') for c in code_cells)
print('yes' if has_outputs else 'no')
")
    if [ "$HAS_OUTPUTS" = "yes" ]; then
        echo "  Notebook já executado — pulando execução (use --force para re-executar)."
    else
        run_notebook
    fi
else
    if [ "$FORCE" -eq 1 ]; then
        echo "  Modo force — re-executando notebook..."
    fi
    run_notebook
fi

if [ "$NO_EXPORT" -eq 1 ]; then
    echo ""
    echo "=== Geração de PDF pulada (--no-export) ==="
    exit 0
fi

echo ""
echo "=== Gerando PDF ==="

TEMPLATE_FILE="$PROJECT_DIR/scripts/reports_template/index.tex.j2"

uv run jupyter nbconvert \
    --to pdf \
    --no-input \
    --template-file "$TEMPLATE_FILE" \
    --output relatorio_executivo.pdf \
    reports/relatorio_executivo.ipynb

echo ""
echo "=== Resultado ==="

if [ -f "$PDF" ]; then
    PDF_SIZE=$(du -h "$PDF" | cut -f1)
    PDF_PAGES=$(pdfinfo "$PDF" 2>/dev/null | grep "^Pages:" | awk '{print $2}')
    echo "  PDF gerado: $PDF"
    echo "  Tamanho:    $PDF_SIZE"
    echo "  Páginas:    $PDF_PAGES"
    echo ""
    echo "  Relatório pronto!"
else
    echo "  ERRO: PDF não foi gerado."
    exit 1
fi
