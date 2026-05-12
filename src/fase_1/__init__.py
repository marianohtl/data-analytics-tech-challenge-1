"""
Fase 1 — CLI entry point para pipeline e análise executiva.

Uso:
    fase-1                          # pipeline + análise (padrão)
    fase-1 --run-pipeline           # apenas pipeline
    fase-1 --analyze-growth         # apenas análise de crescimento
    fase-1 --analyze-logistics      # apenas análise logística
    fase-1 --analyze-behavior       # apenas análise de comportamento
    fase-1 --analyze-satisfaction   # apenas análise de satisfação
    fase-1 --analyze-opportunities  # apenas análise de oportunidades
    fase-1 --all-analyses           # todas as análises (growth + logistics + behavior + satisfaction + opportunities)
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
from fase_1.analysis.logistics_sla import (
    lead_time_summary,
    delay_rate_by_month,
    delay_rate_by_state,
    delay_review_correlation,
    avg_lead_time_by_category,
    sla_performance_by_state,
)
from fase_1.analysis.behavior_payments import (
    payment_method_distribution,
    rfm_segments,
    repeat_purchase_rate,
    customer_retention_cohort,
    avg_installments_by_method,
    spending_trend_by_customer_type,
)
from fase_1.analysis.customer_satisfaction import (
    review_score_distribution,
    avg_review_by_category,
    avg_review_by_state,
    negative_review_drivers,
    satisfaction_trend,
    churn_risk_by_state,
    top_complaints_summary,
)
from fase_1.analysis.report import (
    generate_executive_summary,
    generate_logistics_summary,
    generate_behavior_summary,
    generate_satisfaction_summary,
    generate_opportunities_summary,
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


def _run_logistics_analysis(processed_dir: str = "data/processed") -> dict:
    """Executa análise logística e exporta como JSON."""
    from fase_1.analysis.logistics_sla import load_logistics_data

    analysis_output = Path(processed_dir) / "analysis_output"
    analysis_output.mkdir(parents=True, exist_ok=True)

    df = load_logistics_data(processed_dir)

    summary = lead_time_summary(df)
    delay_month = delay_rate_by_month(df)
    delay_state = delay_rate_by_state(df)
    delay_review = delay_review_correlation(df)
    lead_cat = avg_lead_time_by_category(df)
    sla_state = sla_performance_by_state(df)
    log_summary = generate_logistics_summary(df)

    def _df_to_json_safe(df):
        records = df.to_dict(orient="records")
        for rec in records:
            for k, v in rec.items():
                if isinstance(v, (pd.Timestamp,)):
                    rec[k] = v.isoformat()
                elif pd.isna(v):
                    rec[k] = None
        return records

    results = {
        "lead_time_summary": summary,
        "delay_rate_by_month": _df_to_json_safe(delay_month),
        "delay_rate_by_state": _df_to_json_safe(delay_state),
        "delay_review_correlation": _df_to_json_safe(delay_review),
        "avg_lead_time_by_category": _df_to_json_safe(lead_cat),
        "sla_performance_by_state": _df_to_json_safe(sla_state),
        "logistics_summary": log_summary,
    }

    for name, data in results.items():
        filepath = analysis_output / f"{name}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        logger.info("  exportado: %s", filepath)

    return results


def _run_behavior_analysis(processed_dir: str = "data/processed") -> dict:
    """Executa análise de comportamento e exporta como JSON."""
    from fase_1.analysis.behavior_payments import load_behavior_data

    analysis_output = Path(processed_dir) / "analysis_output"
    analysis_output.mkdir(parents=True, exist_ok=True)

    df = load_behavior_data(processed_dir)

    pay_dist = payment_method_distribution(df)
    rfm = rfm_segments(df)
    repeat = repeat_purchase_rate(df)
    retention = customer_retention_cohort(df)
    installments = avg_installments_by_method(df)
    spending = spending_trend_by_customer_type(df)
    beh_summary = generate_behavior_summary(df)

    def _df_to_json_safe(df):
        records = df.to_dict(orient="records")
        for rec in records:
            for k, v in rec.items():
                if isinstance(v, (pd.Timestamp,)):
                    rec[k] = v.isoformat()
                elif pd.isna(v):
                    rec[k] = None
        return records

    results = {
        "payment_method_distribution": _df_to_json_safe(pay_dist),
        "rfm_segments": _df_to_json_safe(rfm),
        "repeat_purchase_rate": _df_to_json_safe(repeat),
        "customer_retention_cohort": _df_to_json_safe(retention),
        "avg_installments_by_method": _df_to_json_safe(installments),
        "spending_trend_by_customer_type": _df_to_json_safe(spending),
        "behavior_summary": beh_summary,
    }

    for name, data in results.items():
        filepath = analysis_output / f"{name}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        logger.info("  exportado: %s", filepath)

    return results


def _run_satisfaction_analysis(processed_dir: str = "data/processed") -> dict:
    """Executa análise de satisfação e exporta como JSON."""
    from fase_1.analysis.customer_satisfaction import load_satisfaction_data

    analysis_output = Path(processed_dir) / "analysis_output"
    analysis_output.mkdir(parents=True, exist_ok=True)

    df = load_satisfaction_data(processed_dir)

    score_dist = review_score_distribution(df)
    cat_review = avg_review_by_category(df)
    state_review = avg_review_by_state(df)
    neg_drivers = negative_review_drivers(df)
    sat_trend = satisfaction_trend(df)
    churn_risk = churn_risk_by_state(df)
    complaints = top_complaints_summary(df, n=15)
    sat_summary = generate_satisfaction_summary(df)

    def _df_to_json_safe(df):
        records = df.to_dict(orient="records")
        for rec in records:
            for k, v in rec.items():
                if isinstance(v, (pd.Timestamp,)):
                    rec[k] = v.isoformat()
                elif pd.isna(v):
                    rec[k] = None
        return records

    results = {
        "review_score_distribution": _df_to_json_safe(score_dist),
        "avg_review_by_category": _df_to_json_safe(cat_review),
        "avg_review_by_state": _df_to_json_safe(state_review),
        "negative_review_drivers": _df_to_json_safe(neg_drivers),
        "satisfaction_trend": _df_to_json_safe(sat_trend),
        "churn_risk_by_state": _df_to_json_safe(churn_risk),
        "top_complaints_summary": _df_to_json_safe(complaints),
        "satisfaction_summary": sat_summary,
    }

    for name, data in results.items():
        filepath = analysis_output / f"{name}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        logger.info("  exportado: %s", filepath)

    return results


def _run_opportunities_analysis(processed_dir: str = "data/processed") -> dict:
    """Executa análise de oportunidades e exporta como JSON."""
    from fase_1.analysis.opportunities import (
        load_opportunities_data,
        freight_optimization_routes,
        cross_sell_opportunities,
        pricing_strategy_by_category,
        pricing_strategy_by_state,
        seller_prioritization,
        seller_tiers,
        state_opportunity_score,
        category_performance_matrix,
    )

    analysis_output = Path(processed_dir) / "analysis_output"
    analysis_output.mkdir(parents=True, exist_ok=True)

    df = load_opportunities_data(processed_dir)

    routes = freight_optimization_routes(df)
    cross_sell = cross_sell_opportunities(df)
    pricing_cat = pricing_strategy_by_category(df)
    pricing_state = pricing_strategy_by_state(df)
    sellers = seller_prioritization(df)
    tiers = seller_tiers(df)
    state_scores = state_opportunity_score(df)
    matrix = category_performance_matrix(df)
    opp_summary = generate_opportunities_summary(df)

    def _df_to_json_safe(df):
        records = df.to_dict(orient="records")
        for rec in records:
            for k, v in rec.items():
                if isinstance(v, (pd.Timestamp,)):
                    rec[k] = v.isoformat()
                elif pd.isna(v):
                    rec[k] = None
        return records

    results = {
        "freight_optimization_routes": _df_to_json_safe(routes),
        "cross_sell_opportunities": _df_to_json_safe(cross_sell),
        "pricing_strategy_by_category": _df_to_json_safe(pricing_cat),
        "pricing_strategy_by_state": _df_to_json_safe(pricing_state),
        "seller_prioritization": _df_to_json_safe(sellers),
        "seller_tiers": _df_to_json_safe(tiers),
        "state_opportunity_score": _df_to_json_safe(state_scores),
        "category_performance_matrix": _df_to_json_safe(matrix),
        "opportunities_summary": opp_summary,
    }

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
        "--analyze-logistics",
        action="store_true",
        default=False,
        help="Executar análise logística e SLA",
    )
    parser.add_argument(
        "--analyze-behavior",
        action="store_true",
        default=False,
        help="Executar análise de comportamento e pagamentos",
    )
    parser.add_argument(
        "--analyze-satisfaction",
        action="store_true",
        default=False,
        help="Executar análise de satisfação do cliente",
    )
    parser.add_argument(
        "--analyze-opportunities",
        action="store_true",
        default=False,
        help="Executar análise de oportunidades e recomendação",
    )
    parser.add_argument(
        "--all-analyses",
        action="store_true",
        default=False,
        help="Executar todas as análises (growth + logistics + behavior + satisfaction + opportunities)",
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
    parser.add_argument(
        "--dashboard",
        action="store_true",
        default=False,
        help="Gerar dashboard KPI em texto",
    )
    parser.add_argument(
        "--pptx",
        action="store_true",
        default=False,
        help="Gerar apresentação PowerPoint (10 slides)",
    )
    parser.add_argument(
        "--output-pptx",
        type=str,
        default="reports/presentation.pptx",
        help="Caminho de saída da apresentação PowerPoint (padrão: reports/presentation.pptx)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    processed_dir = args.output

    # Determine what to run
    run_pipeline = args.run_pipeline
    run_analysis = True  # Analysis always runs by default

    # If only --run-pipeline is set (no analysis flags), skip analysis
    if args.run_pipeline and not args.analyze_growth and not args.analyze_logistics and \
       not args.analyze_behavior and not args.analyze_satisfaction and not args.analyze_opportunities and not args.all_analyses:
        run_analysis = False

    # Default: run pipeline and all analyses
    if not args.run_pipeline and not args.analyze_growth and not args.analyze_logistics and \
       not args.analyze_behavior and not args.analyze_satisfaction and not args.analyze_opportunities and not args.all_analyses:
        run_pipeline = True

    # 1. Pipeline
    transformed = None
    if run_pipeline:
        transformed = _run_pipeline(processed_dir, force=args.force)

    # 2. Analysis
    if run_analysis:
        # Determine which analyses to run
        run_growth = args.analyze_growth or args.all_analyses
        run_logistics = args.analyze_logistics or args.all_analyses
        run_behavior = args.analyze_behavior or args.all_analyses
        run_satisfaction = args.analyze_satisfaction or args.all_analyses
        run_opportunities = args.analyze_opportunities or args.all_analyses

        # If no specific analysis flag, run all (default behavior)
        if not args.analyze_growth and not args.analyze_logistics and \
           not args.analyze_behavior and not args.analyze_satisfaction and not args.analyze_opportunities and not args.all_analyses:
            run_growth = True
            run_logistics = True
            run_behavior = True
            run_satisfaction = True
            run_opportunities = True

        all_summaries = {}

        # Growth analysis
        if run_growth:
            if transformed is None:
                from fase_1.analysis.growth_revenue import load_growth_data
                df = load_growth_data(processed_dir)
            else:
                df = transformed["growth_revenue"]

            results = _run_analysis(df, processed_dir)
            all_summaries.update(results["executive_summary"])

        # Logistics analysis
        if run_logistics:
            log_results = _run_logistics_analysis(processed_dir)
            all_summaries.update(log_results["logistics_summary"])

        # Behavior analysis
        if run_behavior:
            beh_results = _run_behavior_analysis(processed_dir)
            all_summaries.update(beh_results["behavior_summary"])

        # Satisfaction analysis
        if run_satisfaction:
            sat_results = _run_satisfaction_analysis(processed_dir)
            all_summaries.update(sat_results["satisfaction_summary"])

        # Opportunities analysis
        if run_opportunities:
            opp_results = _run_opportunities_analysis(processed_dir)
            all_summaries.update(opp_results["opportunities_summary"])

        # Print executive summary to stdout
        presentation = format_for_presentation(all_summaries)
        print(presentation)

        # KPI Dashboard
        if args.dashboard:
            from fase_1.analysis.report import generate_kpi_dashboard
            dashboard = generate_kpi_dashboard(
                all_summaries,
                log_results["logistics_summary"] if run_logistics else {},
                sat_results["satisfaction_summary"] if run_satisfaction else {},
                beh_results["behavior_summary"] if run_behavior else {},
                opp_results["opportunities_summary"] if run_opportunities else {},
            )
            print("")
            print(dashboard)

        # PowerPoint generation
        if args.pptx:
            from fase_1.presentation.pptx_generator import generate_presentation
            pptx_path = generate_presentation(
                output_path=args.output_pptx,
                exec_summary=all_summaries,
                log_summary=log_results["logistics_summary"] if run_logistics else {},
                sat_summary=sat_results["satisfaction_summary"] if run_satisfaction else {},
                beh_summary=beh_results["behavior_summary"] if run_behavior else {},
                opp_summary=opp_results["opportunities_summary"] if run_opportunities else {},
            )
            print(f"\n✅ Apresentação PowerPoint gerada: {pptx_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
