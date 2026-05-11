"""
Fase 1 — CLI entry point para pipeline e análise executiva.

Uso:
    fase-1                          # pipeline + análise (padrão)
    fase-1 --run-pipeline           # apenas pipeline
    fase-1 --analyze-growth         # apenas análise de crescimento
    fase-1 --output DIR             # diretório de saída
    fase-1 --force                  # forçar re-execução do pipeline
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Ensure the project root is on sys.path
_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import pandas as pd

from fase_1.data.load import load_all
from fase_1.data.clean import clean_all
from fase_1.data.transform import transform_all
from fase_1.data.io import generate_pipeline_output
from fase_1.analysis.growth_revenue import (
    monthly_order_evolution,
    revenue_by_category,
    revenue_by_state,
    top_products,
    top_sellers,
    average_ticket_trend,
)
from fase_1.analysis.category_region import (
    category_share_timeline,
    state_share_timeline,
    category_state_matrix,
    region_pivot,
)
from fase_1.analysis.report import (
    generate_executive_summary,
    get_top_performers,
    format_for_presentation,
)

# ---------------------------------------------------------------------------
# Logging — stderr only (stdout reserved for executive summary)
# ---------------------------------------------------------------------------

LOG_DIR = Path(__file__).resolve().parents[2] / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "cli.log"

logger = logging.getLogger("fase_1")
logger.setLevel(logging.INFO)
_fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
_fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s — %(message)s"))
_sh = logging.StreamHandler(sys.stderr)
_sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s — %(message)s"))
logger.addHandler(_fh)
logger.addHandler(_sh)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def _run_pipeline(processed_dir: str = "data/processed", force: bool = False) -> dict[str, pd.DataFrame]:
    """Executa o pipeline completo se dados não existirem ou --force."""
    processed_path = Path(processed_dir)
    growth_file = processed_path / "growth_revenue.parquet"

    if not force and growth_file.exists():
        logger.info("Dados processados já existem — pulando pipeline")
        return None

    logger.info("=== EXECUTANDO PIPELINE ===")

    data = load_all()
    logger.info("  %d datasets carregados", len(data))

    cleaned = clean_all(data)
    logger.info("  %d datasets limpos", len(cleaned))

    transformed = transform_all(cleaned)
    row_counts = {k: len(v) for k, v in cleaned.items()}
    logger.info("  %d datasets derivados gerados", len(transformed))

    output_files = generate_pipeline_output(transformed, row_counts)
    logger.info("  %d arquivos parquet gerados", len(output_files))

    logger.info("=== PIPELINE CONCLUÍDO ===")
    return transformed


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def _run_analysis(df: pd.DataFrame, output_dir: str = "data/processed") -> dict:
    """Executa todas as análises e exporta como JSON."""
    analysis_output = Path(output_dir) / "analysis_output"
    analysis_output.mkdir(parents=True, exist_ok=True)

    # Growth & revenue
    monthly = monthly_order_evolution(df)
    cat_rev = revenue_by_category(df)
    state_rev = revenue_by_state(df)
    prod_top = top_products(df, n=10)
    seller_top = top_sellers(df, n=10)
    ticket_trend = average_ticket_trend(df)

    # Category & region
    cat_timeline = category_share_timeline(df)
    state_timeline = state_share_timeline(df)
    cat_state = category_state_matrix(df)
    region_piv = region_pivot(df)

    # Executive summary
    summary = generate_executive_summary(df)
    performers = get_top_performers(df, n=10)

    # Export JSON
    def _to_serializable(obj):
        """Convert pandas types to JSON-serializable Python types."""
        if isinstance(obj, (pd.Timestamp,)):
            return obj.isoformat()
        if isinstance(obj, (pd.Int64Dtype(), pd.Float64Dtype(), pd.StringDtype())):
            return obj
        return obj

    def _df_to_json_safe(df):
        """Convert DataFrame to list of dicts with JSON-safe types."""
        records = df.to_dict(orient="records")
        for rec in records:
            for k, v in rec.items():
                if isinstance(v, (pd.Timestamp,)):
                    rec[k] = v.isoformat()
                elif pd.isna(v):
                    rec[k] = None
        return records

    results = {
        "monthly_order_evolution": _df_to_json_safe(monthly),
        "revenue_by_category": _df_to_json_safe(cat_rev),
        "revenue_by_state": _df_to_json_safe(state_rev),
        "top_products": _df_to_json_safe(prod_top),
        "top_sellers": _df_to_json_safe(seller_top),
        "average_ticket_trend": _df_to_json_safe(ticket_trend),
        "category_share_timeline": _df_to_json_safe(cat_timeline),
        "state_share_timeline": _df_to_json_safe(state_timeline),
        "category_state_matrix": _df_to_json_safe(cat_state),
        "region_pivot": _df_to_json_safe(region_piv),
        "executive_summary": summary,
        "top_performers": performers,
    }

    # Write each result to a separate JSON file
    for name, data in results.items():
        filepath = analysis_output / f"{name}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        logger.info("  exportado: %s", filepath)

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fase-1",
        description="Pipeline e análise executiva — Olist E-commerce Dataset",
    )
    parser.add_argument(
        "--run-pipeline",
        action="store_true",
        default=False,
        help="Executar pipeline de processamento de dados",
    )
    parser.add_argument(
        "--analyze-growth",
        action="store_true",
        default=False,
        help="Executar análise de crescimento e receita",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/processed",
        help="Diretório de saída (padrão: data/processed)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Forçar re-execução do pipeline mesmo com dados existentes",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    processed_dir = args.output

    # Determine what to run
    run_pipeline = args.run_pipeline or not args.analyze_growth
    run_analysis = args.analyze_growth or not args.run_pipeline

    # Default: run both
    if not args.run_pipeline and not args.analyze_growth:
        run_pipeline = True
        run_analysis = True

    # 1. Pipeline
    transformed = None
    if run_pipeline:
        transformed = _run_pipeline(processed_dir, force=args.force)

    # 2. Analysis
    if run_analysis:
        if transformed is None:
            # Load existing parquet
            from fase_1.analysis.growth_revenue import load_growth_data
            df = load_growth_data(processed_dir)
        else:
            df = transformed["growth_revenue"]

        results = _run_analysis(df, processed_dir)

        # Print executive summary to stdout
        summary = results["executive_summary"]
        presentation = format_for_presentation(summary)
        print(presentation)

    return 0


if __name__ == "__main__":
    sys.exit(main())
