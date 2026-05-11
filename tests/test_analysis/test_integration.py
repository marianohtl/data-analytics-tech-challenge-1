"""
Integração CLI — teste end-to-end com dados reais processados.

Verifica que `uv run fase-1 --all-analyses` executa sem erro
e exporta todos os JSONs esperados.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fase_1 import main


@pytest.fixture
def test_data_dir(tmp_path: Path) -> Path:
    """Copia dados processados para tmp_path para teste isolado."""
    source = Path("data/processed")
    for f in source.glob("*.parquet"):
        (tmp_path / f.name).write_bytes(f.read_bytes())
    # Also copy metadata files
    for f in source.glob("*.json"):
        (tmp_path / f.name).write_bytes(f.read_bytes())
    return tmp_path


class TestAllAnalysesIntegration:
    """Teste de integracao para a flag --all-analyses com dados reais."""

    def test_all_analyses_succeeds(self, test_data_dir, tmp_path):
        """--all-analyses executa sem erro com dados processados existentes."""
        result = main(["--all-analyses", "--output", str(tmp_path)])
        assert result == 0

    def test_all_json_files_created(self, test_data_dir, tmp_path):
        """Todos os JSONs de analise sao exportados."""
        main(["--all-analyses", "--output", str(tmp_path)])

        analysis_output = tmp_path / "analysis_output"
        expected_files = [
            # Growth
            "monthly_order_evolution.json",
            "revenue_by_category.json",
            "revenue_by_state.json",
            "top_products.json",
            "top_sellers.json",
            "average_ticket_trend.json",
            "executive_summary.json",
            "top_performers.json",
            # Category & Region
            "category_share_timeline.json",
            "state_share_timeline.json",
            "category_state_matrix.json",
            "region_pivot.json",
            # Logistics
            "lead_time_summary.json",
            "delay_rate_by_month.json",
            "delay_rate_by_state.json",
            "delay_review_correlation.json",
            "avg_lead_time_by_category.json",
            "sla_performance_by_state.json",
            "logistics_summary.json",
            # Behavior
            "payment_method_distribution.json",
            "rfm_segments.json",
            "repeat_purchase_rate.json",
            "customer_retention_cohort.json",
            "avg_installments_by_method.json",
            "spending_trend_by_customer_type.json",
            "behavior_summary.json",
            # Satisfaction
            "review_score_distribution.json",
            "avg_review_by_category.json",
            "avg_review_by_state.json",
            "negative_review_drivers.json",
            "satisfaction_trend.json",
            "churn_risk_by_state.json",
            "top_complaints_summary.json",
            "satisfaction_summary.json",
        ]

        for filename in expected_files:
            filepath = analysis_output / filename
            assert filepath.exists(), f"Arquivo ausente: {filename}"

    def test_all_jsons_parseable(self, test_data_dir, tmp_path):
        """Todos os JSONs exportados sao parseaveis."""
        main(["--all-analyses", "--output", str(tmp_path)])

        analysis_output = tmp_path / "analysis_output"
        for json_file in analysis_output.glob("*.json"):
            content = json_file.read_text()
            data = json.loads(content)
            assert isinstance(data, (dict, list))

    def test_executive_summary_metrics(self, test_data_dir, tmp_path):
        """Resumo executivo tem metricas validas."""
        main(["--all-analyses", "--output", str(tmp_path)])

        analysis_output = tmp_path / "analysis_output"

        # Executive summary (growth)
        summary = json.loads(
            (analysis_output / "executive_summary.json").read_text()
        )
        assert "total_orders" in summary
        assert "total_revenue" in summary
        assert summary["total_orders"] > 0

        # Logistics summary
        log_summary = json.loads(
            (analysis_output / "logistics_summary.json").read_text()
        )
        assert "avg_total_lead_time_days" in log_summary
        assert "delay_rate_pct" in log_summary

        # Behavior summary
        beh_summary = json.loads(
            (analysis_output / "behavior_summary.json").read_text()
        )
        assert "payment_methods" in beh_summary
        assert "rfm_distribution" in beh_summary

        # Satisfaction summary
        sat_summary = json.loads(
            (analysis_output / "satisfaction_summary.json").read_text()
        )
        assert "avg_review_score" in sat_summary
        assert "nps_approx" in sat_summary
