"""
Pipeline runner — orquestra load → clean → transform → save.

Gera 5 arquivos parquet em data/processed/:
  - growth_revenue.parquet
  - logistics_sla.parquet
  - behavior_payments.parquet
  - customer_satisfaction.parquet
  - opportunities.parquet

Sem saída em stdout — apenas logging.
"""

import logging
import sys
from pathlib import Path

# Ensure the project root is on sys.path so imports work with `uv run python -m fase_1.run_pipeline`
_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from fase_1.data.load import load_all
from fase_1.data.clean import clean_all
from fase_1.data.transform import transform_all
from fase_1.data.io import generate_pipeline_output

# ---------------------------------------------------------------------------
# Logging setup — file + stderr, no stdout
# ---------------------------------------------------------------------------

LOG_DIR = Path(__file__).resolve().parents[2] / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "pipeline.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stderr),
    ],
)
logger = logging.getLogger(__name__)


def run_pipeline() -> dict[str, Path]:
    """Executa o pipeline completo e retorna os caminhos dos arquivos parquet."""
    logger.info("=== INÍCIO DO PIPELINE ===")

    # 1. Load
    logger.info("Etapa 1/4: Carregando dados brutos")
    data = load_all()
    logger.info("  %d datasets carregados", len(data))

    # 2. Clean
    logger.info("Etapa 2/4: Limpando dados")
    cleaned = clean_all(data)
    logger.info("  %d datasets limpos", len(cleaned))

    # 3. Transform
    logger.info("Etapa 3/4: Transformando dados")
    transformed = transform_all(cleaned)
    row_counts = {k: len(v) for k, v in cleaned.items()}
    logger.info("  %d datasets derivados gerados", len(transformed))

    # 4. Save
    logger.info("Etapa 4/4: Salvando parquet")
    output_files = generate_pipeline_output(transformed, row_counts)
    logger.info("  %d arquivos parquet gerados", len(output_files))

    logger.info("=== PIPELINE CONCLUÍDO ===")
    return output_files


def main():
    """Entry point para `uv run python -m fase_1.run_pipeline`."""
    try:
        output_files = run_pipeline()
        for name, path in output_files.items():
            logger.info("  %s → %s", name, path)
    except Exception:
        logger.exception("Pipeline falhou")
        sys.exit(1)


if __name__ == "__main__":
    main()
