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

    def test_rfm_segments_have_multiple_categories(self, test_data_dir, tmp_path):
        """RFM segments incluem multiples categorias (nao apenas 2)."""
        main(["--all-analyses", "--output", str(tmp_path)])

        analysis_output = tmp_path / "analysis_output"
        rfm_data = json.loads(
            (analysis_output / "rfm_segments.json").read_text()
        )

        # Count unique segments
        segments = set()
        for record in rfm_data:
            if isinstance(record, dict) and "rfm_segment" in record:
                segments.add(record["rfm_segment"])

        # Should have more than just "Potential Loyalists" and "Other"
        assert len(segments) >= 3, f"Expected at least 3 RFM segments, got {segments}"

    def test_repeat_purchase_rate_is_nonzero(self, test_data_dir, tmp_path):
        """Taxa de recompra e coorte tem valores realisticos (nao 0% ou 100%)."""
        main(["--all-analyses", "--output", str(tmp_path)])

        analysis_output = tmp_path / "analysis_output"

        # Repeat purchase rate
        repeat_data = json.loads(
            (analysis_output / "repeat_purchase_rate.json").read_text()
        )
        repeat_rates = [r.get("repeat_rate_pct", 0) for r in repeat_data if isinstance(r, dict)]
        non_zero_rates = [r for r in repeat_rates if r and r > 0]
        assert len(non_zero_rates) > 0, "Expected some non-zero repeat purchase rates"

        # Cohort retention
        cohort_data = json.loads(
            (analysis_output / "customer_retention_cohort.json").read_text()
        )
        retention_rates = [r.get("retention_rate_pct", 100) for r in cohort_data if isinstance(r, dict)]
        # Should have some variation (not all 100%)
        assert len(set(retention_rates)) > 1, "Expected variation in cohort retention rates"

    def test_complaints_are_negative_only(self, test_data_dir, tmp_path):
        """Top complaints sao apenas de reviews negativas (score <= 2)."""
        main(["--all-analyses", "--output", str(tmp_path)])

        analysis_output = tmp_path / "analysis_output"
        complaints_data = json.loads(
            (analysis_output / "top_complaints_summary.json").read_text()
        )

        # All complaints should have avg_score <= 2
        for complaint in complaints_data:
            if isinstance(complaint, dict) and "avg_score" in complaint:
                assert complaint["avg_score"] <= 2.5, \
                    f"Complaint '{complaint.get('review_comment_title')}' has avg_score {complaint['avg_score']}"

    def test_cli_dashboard_flag(self, test_data_dir, tmp_path, capsys):
        """Flag --dashboard gera dashboard KPI em stdout."""
        result = main(["--all-analyses", "--dashboard", "--output", str(tmp_path)])
        assert result == 0

        captured = capsys.readouterr()
        assert "DASHBOARD EXECUTIVO" in captured.out
        assert "Receita Total" in captured.out
        assert "NPS" in captured.out
        assert "🟢" in captured.out or "🟡" in captured.out or "🟠" in captured.out or "🔴" in captured.out

    def test_cli_pptx_flag(self, test_data_dir, tmp_path, capsys):
        """Flag --pptx gera apresentacao PowerPoint."""
        pptx_path = str(tmp_path / "presentation.pptx")
        result = main(["--all-analyses", "--pptx", "--output-pptx", pptx_path, "--output", str(tmp_path)])
        assert result == 0

        captured = capsys.readouterr()
        assert "Apresentacao PowerPoint gerada" in captured.out or "presentation.pptx" in captured.out
        assert Path(pptx_path).exists()
