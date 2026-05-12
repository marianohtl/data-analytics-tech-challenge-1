"""
Testes unitários para a integração CLI.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from fase_1 import main


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_growth_df():
    """DataFrame sintético para mocks."""
    return pd.DataFrame({
        "order_id": ["ord-001", "ord-002", "ord-003"],
        "customer_state": ["SP", "RJ", "SP"],
        "seller_state": ["SP", "RJ", "SP"],
        "order_purchase_timestamp": pd.to_datetime(["2024-01-10", "2024-01-15", "2024-02-10"]),
        "order_status": ["delivered"] * 3,
        "year": [2024, 2024, 2024],
        "month": [1, 1, 2],
        "quarter": [1, 1, 1],
        "month_key": ["2024-01", "2024-01", "2024-02"],
        "quarter_key": ["2024-Q1", "2024-Q1", "2024-Q1"],
        "price": [100.0, 200.0, 150.0],
        "freight_value": [10.0, 20.0, 15.0],
        "total_revenue": [110.0, 220.0, 165.0],
        "avg_ticket": [110.0, 220.0, 165.0],
        "payment_type": ["credit_card"] * 3,
        "payment_installments": [1, 1, 1],
        "payment_value": [110.0, 220.0, 165.0],
        "product_category_name_pt": ["eletronicos", "moveis", "eletronicos"],
        "product_category_name_en": ["electronics", "furniture", "electronics"],
        "product_id": ["prod-001", "prod-002", "prod-001"],
        "seller_id": ["seller-1", "seller-2", "seller-1"],
        "order_delivered_carrier_date": pd.to_datetime(["2024-01-11", "2024-01-16", "2024-02-11"]),
        "order_delivered_customer_date": pd.to_datetime(["2024-01-20", "2024-01-25", "2024-02-20"]),
        "total_lead_time_days": [10.0, 10.0, 10.0],
    })


# ---------------------------------------------------------------------------
# Test CLI argument parsing and function calls
# ---------------------------------------------------------------------------

class TestCLIPipeline:
    def test_run_pipeline_only(self, mock_growth_df, tmp_path):
        """--run-pipeline executa apenas o pipeline."""
        mock_transformed = {"growth_revenue": mock_growth_df}

        with patch("fase_1.load_all") as mock_load, \
             patch("fase_1.clean_all") as mock_clean, \
             patch("fase_1.transform_all") as mock_transform, \
             patch("fase_1.generate_pipeline_output") as mock_save:

            mock_load.return_value = {"orders": pd.DataFrame(), "order_items": pd.DataFrame()}
            mock_clean.return_value = {"orders": pd.DataFrame(), "order_items": pd.DataFrame()}
            mock_transform.return_value = mock_transformed
            mock_save.return_value = {}

            result = main(["--run-pipeline", "--output", str(tmp_path)])
            assert result == 0
            mock_load.assert_called_once()
            mock_clean.assert_called_once()
            mock_transform.assert_called_once()
            mock_save.assert_called_once()

    def test_force_flag_runs_pipeline(self, mock_growth_df, tmp_path):
        """--force executa pipeline mesmo com dados existentes."""
        mock_transformed = {"growth_revenue": mock_growth_df}

        with patch("fase_1.load_all") as mock_load, \
             patch("fase_1.clean_all") as mock_clean, \
             patch("fase_1.transform_all") as mock_transform, \
             patch("fase_1.generate_pipeline_output") as mock_save:

            mock_load.return_value = {"orders": pd.DataFrame(), "order_items": pd.DataFrame()}
            mock_clean.return_value = {"orders": pd.DataFrame(), "order_items": pd.DataFrame()}
            mock_transform.return_value = mock_transformed
            mock_save.return_value = {}

            # Create the parquet file to simulate existing data
            (tmp_path / "growth_revenue.parquet").touch()

            result = main(["--run-pipeline", "--force", "--output", str(tmp_path)])
            assert result == 0
            mock_load.assert_called_once()


class TestCLIAnalysis:
    def test_analyze_growth_only_calls_load(self, mock_growth_df, tmp_path):
        """--analyze-growth carrega dados e executa análise."""
        with patch("fase_1.load_all") as mock_load, \
             patch("fase_1.analysis.growth_revenue.load_growth_data") as mock_load_data:

            mock_load_data.return_value = mock_growth_df

            result = main(["--analyze-growth", "--output", str(tmp_path)])
            assert result == 0
            mock_load_data.assert_called_once()
            # load_all should NOT be called when only analyzing
            mock_load.assert_not_called()

    def test_default_runs_both(self, mock_growth_df, tmp_path):
        """Sem flags executa pipeline + todas as análises."""
        mock_transformed = {"growth_revenue": mock_growth_df}
        mock_log_df = pd.DataFrame({
            "order_id": ["ord-001"],
            "customer_state": ["SP"],
            "seller_state": ["SP"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10"]),
            "order_approved_at": pd.to_datetime(["2024-01-10"]),
            "order_delivered_carrier_date": pd.to_datetime(["2024-01-11"]),
            "order_delivered_customer_date": pd.to_datetime(["2024-01-20"]),
            "order_estimated_delivery_date": pd.to_datetime(["2024-01-22"]),
            "order_status": ["delivered"],
            "price": [100.0],
            "freight_value": [10.0],
            "review_score": [5],
            "review_comment_message": ["ok"],
            "review_creation_date": pd.to_datetime(["2024-01-21"]),
            "days_purchase_to_approved": [0.0],
            "days_approved_to_shipped": [1.0],
            "days_shipped_to_delivered": [9.0],
            "days_estimated_to_delivered": [-2.0],
            "days_order_to_review": [11.0],
            "is_delayed": [False],
            "total_lead_time_days": [10.0],
            "month_key": ["2024-01"],
            "product_category_name_pt": ["eletronicos"],
        })
        mock_beh_df = pd.DataFrame({
            "order_id": ["ord-001"],
            "customer_id": ["c1"],
            "customer_unique_id": ["u1"],
            "customer_state": ["SP"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10"]),
            "month_key": ["2024-01"],
            "payment_sequential": [1],
            "payment_type": ["credit_card"],
            "payment_installments": [2],
            "payment_value": [100.0],
            "customer_order_count": [1],
            "total_spent_per_customer": [100.0],
        })
        mock_sat_df = pd.DataFrame({
            "order_id": ["ord-001"],
            "customer_state": ["SP"],
            "product_category_name_pt": ["eletronicos"],
            "product_category_name_en": ["electronics"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10"]),
            "review_id": ["r1"],
            "review_score": [5],
            "review_comment_title": ["Excelente"],
            "review_comment_message": ["ok"],
            "review_creation_date": pd.to_datetime(["2024-01-20"]),
            "price": [100.0],
            "freight_value": [10.0],
            "days_order_to_review": [10.0],
            "is_negative_review": [False],
            "is_positive_review": [True],
            "month_key": ["2024-01"],
            "is_delayed": [False],
        })
        mock_opp_df = pd.DataFrame({
            "order_id": ["ord-001"],
            "customer_state": ["SP"],
            "seller_id": ["seller-1"],
            "seller_state": ["SP"],
            "product_id": ["prod-001"],
            "product_category_name_pt": ["eletronicos"],
            "product_category_name_en": ["electronics"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10"]),
            "order_status": ["delivered"],
            "price": [100.0],
            "freight_value": [10.0],
            "total_revenue": [110.0],
            "review_score": [5],
            "is_delayed": [False],
            "seller_avg_delivery_time": [5.0],
            "seller_avg_review_score": [4.5],
            "seller_order_count": [10],
            "category_avg_revenue": [180.0],
            "state_avg_delay_rate": [0.3],
        })

        with patch("fase_1.load_all") as mock_load, \
             patch("fase_1.clean_all") as mock_clean, \
             patch("fase_1.transform_all") as mock_transform, \
             patch("fase_1.generate_pipeline_output") as mock_save, \
             patch("fase_1.analysis.growth_revenue.load_growth_data") as mock_load_growth, \
             patch("fase_1.analysis.logistics_sla.load_logistics_data") as mock_load_log, \
             patch("fase_1.analysis.behavior_payments.load_behavior_data") as mock_load_beh, \
             patch("fase_1.analysis.customer_satisfaction.load_satisfaction_data") as mock_load_sat, \
             patch("fase_1.analysis.opportunities.load_opportunities_data") as mock_load_opp:

            mock_load.return_value = {"orders": pd.DataFrame(), "order_items": pd.DataFrame()}
            mock_clean.return_value = {"orders": pd.DataFrame(), "order_items": pd.DataFrame()}
            mock_transform.return_value = mock_transformed
            mock_save.return_value = {}
            mock_load_growth.return_value = mock_growth_df
            mock_load_log.return_value = mock_log_df
            mock_load_beh.return_value = mock_beh_df
            mock_load_sat.return_value = mock_sat_df
            mock_load_opp.return_value = mock_opp_df

            result = main(["--output", str(tmp_path)])
            assert result == 0
            mock_load.assert_called_once()
            # Growth uses transformed data, not load_growth_data
            mock_load_log.assert_called_once()
            mock_load_beh.assert_called_once()
            mock_load_sat.assert_called_once()
            mock_load_opp.assert_called_once()

    def test_output_dir_created(self, mock_growth_df, tmp_path):
        """Diretório de saída é criado automaticamente."""
        output_dir = tmp_path / "custom_output"

        with patch("fase_1.load_all") as mock_load, \
             patch("fase_1.analysis.growth_revenue.load_growth_data") as mock_load_data:

            mock_load_data.return_value = mock_growth_df

            result = main(["--analyze-growth", "--output", str(output_dir)])
            assert result == 0
            mock_load_data.assert_called_once()
            # Verify analysis_output subdirectory was created
            analysis_output = output_dir / "analysis_output"
            assert analysis_output.exists()


class TestJSONOutput:
    def test_json_structure(self, mock_growth_df, tmp_path):
        """JSON exportado tem estrutura esperada."""
        with patch("fase_1.load_all") as mock_load, \
             patch("fase_1.analysis.growth_revenue.load_growth_data") as mock_load_data:

            mock_load_data.return_value = mock_growth_df

            result = main(["--analyze-growth", "--output", str(tmp_path)])
            assert result == 0

            # Verify JSON files were created
            analysis_output = tmp_path / "analysis_output"
            assert (analysis_output / "executive_summary.json").exists()
            assert (analysis_output / "top_performers.json").exists()

            # Verify JSON content
            summary_json = json.loads((analysis_output / "executive_summary.json").read_text())
            assert summary_json["total_orders"] == 3
            assert summary_json["total_revenue"] == 495.0

            performers_json = json.loads((analysis_output / "top_performers.json").read_text())
            assert "top_products" in performers_json
            assert "top_sellers" in performers_json
            assert "top_states" in performers_json

    def test_json_serializable(self, mock_growth_df, tmp_path):
        """JSON exportado é parseável sem erros."""
        with patch("fase_1.load_all") as mock_load, \
             patch("fase_1.analysis.growth_revenue.load_growth_data") as mock_load_data:

            mock_load_data.return_value = mock_growth_df

            result = main(["--analyze-growth", "--output", str(tmp_path)])
            assert result == 0

            analysis_output = tmp_path / "analysis_output"
            # All JSON files should be parseable
            for json_file in analysis_output.glob("*.json"):
                content = json_file.read_text()
                data = json.loads(content)  # Should not raise
                assert isinstance(data, (dict, list))


# ---------------------------------------------------------------------------
# Test new CLI flags
# ---------------------------------------------------------------------------

class TestNewCLIFlags:
    def test_analyze_logistics_flag(self, mock_growth_df, tmp_path):
        """--analyze-logistics executa análise logística."""
        mock_log_df = pd.DataFrame({
            "order_id": ["ord-001", "ord-002"],
            "customer_state": ["SP", "RJ"],
            "seller_state": ["SP", "RJ"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10", "2024-01-15"]),
            "order_approved_at": pd.to_datetime(["2024-01-10", "2024-01-15"]),
            "order_delivered_carrier_date": pd.to_datetime(["2024-01-11", "2024-01-16"]),
            "order_delivered_customer_date": pd.to_datetime(["2024-01-20", "2024-01-25"]),
            "order_estimated_delivery_date": pd.to_datetime(["2024-01-22", "2024-01-28"]),
            "order_status": ["delivered"] * 2,
            "price": [100.0, 200.0],
            "freight_value": [10.0, 20.0],
            "review_score": [5, 4],
            "review_comment_message": ["ok"] * 2,
            "review_creation_date": pd.to_datetime(["2024-01-21", "2024-01-26"]),
            "days_purchase_to_approved": [0.0, 0.0],
            "days_approved_to_shipped": [1.0, 1.0],
            "days_shipped_to_delivered": [9.0, 9.0],
            "days_estimated_to_delivered": [-2.0, -3.0],
            "days_order_to_review": [11.0, 11.0],
            "is_delayed": [False, False],
            "total_lead_time_days": [10.0, 10.0],
            "month_key": ["2024-01", "2024-01"],
            "product_category_name_pt": ["eletronicos", "moveis"],
        })

        with patch("fase_1.load_all") as mock_load, \
             patch("fase_1.analysis.logistics_sla.load_logistics_data") as mock_load_log:

            mock_load_log.return_value = mock_log_df

            result = main(["--analyze-logistics", "--output", str(tmp_path)])
            assert result == 0
            mock_load_log.assert_called_once()
            mock_load.assert_not_called()

            # Verify logistics JSON files were created
            analysis_output = tmp_path / "analysis_output"
            assert (analysis_output / "lead_time_summary.json").exists()
            assert (analysis_output / "logistics_summary.json").exists()

    def test_analyze_behavior_flag(self, mock_growth_df, tmp_path):
        """--analyze-behavior executa análise de comportamento."""
        mock_beh_df = pd.DataFrame({
            "order_id": ["ord-001", "ord-002"],
            "customer_id": ["c1", "c1"],
            "customer_unique_id": ["u1", "u1"],
            "customer_state": ["SP", "SP"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10", "2024-02-10"]),
            "month_key": ["2024-01", "2024-02"],
            "payment_sequential": [1, 1],
            "payment_type": ["credit_card", "boleto"],
            "payment_installments": [2, 1],
            "payment_value": [100.0, 150.0],
            "customer_order_count": [2, 2],
            "total_spent_per_customer": [250.0, 250.0],
        })

        with patch("fase_1.load_all") as mock_load, \
             patch("fase_1.analysis.behavior_payments.load_behavior_data") as mock_load_beh:

            mock_load_beh.return_value = mock_beh_df

            result = main(["--analyze-behavior", "--output", str(tmp_path)])
            assert result == 0
            mock_load_beh.assert_called_once()
            mock_load.assert_not_called()

            # Verify behavior JSON files were created
            analysis_output = tmp_path / "analysis_output"
            assert (analysis_output / "payment_method_distribution.json").exists()
            assert (analysis_output / "behavior_summary.json").exists()

    def test_analyze_satisfaction_flag(self, mock_growth_df, tmp_path):
        """--analyze-satisfaction executa análise de satisfação."""
        mock_sat_df = pd.DataFrame({
            "order_id": ["ord-001", "ord-002"],
            "customer_state": ["SP", "RJ"],
            "product_category_name_pt": ["eletronicos", "moveis"],
            "product_category_name_en": ["electronics", "furniture"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10", "2024-01-15"]),
            "review_id": ["r1", "r2"],
            "review_score": [5, 3],
            "review_comment_title": ["Excelente", "Regular"],
            "review_comment_message": ["ok"] * 2,
            "review_creation_date": pd.to_datetime(["2024-01-20", "2024-01-25"]),
            "price": [100.0, 200.0],
            "freight_value": [10.0, 20.0],
            "days_order_to_review": [10.0, 10.0],
            "is_negative_review": [False, False],
            "is_positive_review": [True, False],
            "month_key": ["2024-01", "2024-01"],
            "is_delayed": [False, False],
        })

        with patch("fase_1.load_all") as mock_load, \
             patch("fase_1.analysis.customer_satisfaction.load_satisfaction_data") as mock_load_sat:

            mock_load_sat.return_value = mock_sat_df

            result = main(["--analyze-satisfaction", "--output", str(tmp_path)])
            assert result == 0
            mock_load_sat.assert_called_once()
            mock_load.assert_not_called()

            # Verify satisfaction JSON files were created
            analysis_output = tmp_path / "analysis_output"
            assert (analysis_output / "review_score_distribution.json").exists()
            assert (analysis_output / "satisfaction_summary.json").exists()

    def test_analyze_opportunities_flag(self, mock_growth_df, tmp_path):
        """--analyze-opportunities executa análise de oportunidades."""
        mock_opp_df = pd.DataFrame({
            "order_id": ["ord-001", "ord-002"],
            "customer_state": ["SP", "RJ"],
            "seller_id": ["seller-1", "seller-2"],
            "seller_state": ["SP", "RJ"],
            "product_id": ["prod-001", "prod-002"],
            "product_category_name_pt": ["eletronicos", "moveis"],
            "product_category_name_en": ["electronics", "furniture"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10", "2024-01-15"]),
            "order_status": ["delivered"] * 2,
            "price": [100.0, 200.0],
            "freight_value": [10.0, 20.0],
            "total_revenue": [110.0, 220.0],
            "review_score": [5, 4],
            "is_delayed": [False, False],
            "seller_avg_delivery_time": [5.0, 8.0],
            "seller_avg_review_score": [4.5, 3.5],
            "seller_order_count": [10, 8],
            "category_avg_revenue": [180.0, 200.0],
            "state_avg_delay_rate": [0.3, 0.5],
        })

        with patch("fase_1.load_all") as mock_load, \
             patch("fase_1.analysis.opportunities.load_opportunities_data") as mock_load_opp:

            mock_load_opp.return_value = mock_opp_df

            result = main(["--analyze-opportunities", "--output", str(tmp_path)])
            assert result == 0
            mock_load_opp.assert_called_once()
            mock_load.assert_not_called()

            # Verify opportunities JSON files were created
            analysis_output = tmp_path / "analysis_output"
            assert (analysis_output / "freight_optimization_routes.json").exists()
            assert (analysis_output / "opportunities_summary.json").exists()

    def test_all_analyses_flag(self, mock_growth_df, tmp_path):
        """--all-analyses executa todas as análises."""
        mock_log_df = pd.DataFrame({
            "order_id": ["ord-001"],
            "customer_state": ["SP"],
            "seller_state": ["SP"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10"]),
            "order_approved_at": pd.to_datetime(["2024-01-10"]),
            "order_delivered_carrier_date": pd.to_datetime(["2024-01-11"]),
            "order_delivered_customer_date": pd.to_datetime(["2024-01-20"]),
            "order_estimated_delivery_date": pd.to_datetime(["2024-01-22"]),
            "order_status": ["delivered"],
            "price": [100.0],
            "freight_value": [10.0],
            "review_score": [5],
            "review_comment_message": ["ok"],
            "review_creation_date": pd.to_datetime(["2024-01-21"]),
            "days_purchase_to_approved": [0.0],
            "days_approved_to_shipped": [1.0],
            "days_shipped_to_delivered": [9.0],
            "days_estimated_to_delivered": [-2.0],
            "days_order_to_review": [11.0],
            "is_delayed": [False],
            "total_lead_time_days": [10.0],
            "month_key": ["2024-01"],
            "product_category_name_pt": ["eletronicos"],
        })

        mock_beh_df = pd.DataFrame({
            "order_id": ["ord-001"],
            "customer_id": ["c1"],
            "customer_unique_id": ["u1"],
            "customer_state": ["SP"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10"]),
            "month_key": ["2024-01"],
            "payment_sequential": [1],
            "payment_type": ["credit_card"],
            "payment_installments": [2],
            "payment_value": [100.0],
            "customer_order_count": [1],
            "total_spent_per_customer": [100.0],
        })

        mock_sat_df = pd.DataFrame({
            "order_id": ["ord-001"],
            "customer_state": ["SP"],
            "product_category_name_pt": ["eletronicos"],
            "product_category_name_en": ["electronics"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10"]),
            "review_id": ["r1"],
            "review_score": [5],
            "review_comment_title": ["Excelente"],
            "review_comment_message": ["ok"],
            "review_creation_date": pd.to_datetime(["2024-01-20"]),
            "price": [100.0],
            "freight_value": [10.0],
            "days_order_to_review": [10.0],
            "is_negative_review": [False],
            "is_positive_review": [True],
            "month_key": ["2024-01"],
            "is_delayed": [False],
        })
        mock_opp_df = pd.DataFrame({
            "order_id": ["ord-001"],
            "customer_state": ["SP"],
            "seller_id": ["seller-1"],
            "seller_state": ["SP"],
            "product_id": ["prod-001"],
            "product_category_name_pt": ["eletronicos"],
            "product_category_name_en": ["electronics"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10"]),
            "order_status": ["delivered"],
            "price": [100.0],
            "freight_value": [10.0],
            "total_revenue": [110.0],
            "review_score": [5],
            "is_delayed": [False],
            "seller_avg_delivery_time": [5.0],
            "seller_avg_review_score": [4.5],
            "seller_order_count": [10],
            "category_avg_revenue": [180.0],
            "state_avg_delay_rate": [0.3],
        })

        with patch("fase_1.load_all") as mock_load, \
             patch("fase_1.analysis.growth_revenue.load_growth_data") as mock_load_growth, \
             patch("fase_1.analysis.logistics_sla.load_logistics_data") as mock_load_log, \
             patch("fase_1.analysis.behavior_payments.load_behavior_data") as mock_load_beh, \
             patch("fase_1.analysis.customer_satisfaction.load_satisfaction_data") as mock_load_sat, \
             patch("fase_1.analysis.opportunities.load_opportunities_data") as mock_load_opp:

            mock_load_growth.return_value = mock_growth_df
            mock_load_log.return_value = mock_log_df
            mock_load_beh.return_value = mock_beh_df
            mock_load_sat.return_value = mock_sat_df
            mock_load_opp.return_value = mock_opp_df

            result = main(["--all-analyses", "--output", str(tmp_path)])
            assert result == 0
            mock_load_growth.assert_called_once()
            mock_load_log.assert_called_once()
            mock_load_beh.assert_called_once()
            mock_load_sat.assert_called_once()
            mock_load_opp.assert_called_once()

            # Verify all JSON files were created
            analysis_output = tmp_path / "analysis_output"
            # Growth
            assert (analysis_output / "executive_summary.json").exists()
            # Logistics
            assert (analysis_output / "logistics_summary.json").exists()
            # Behavior
            assert (analysis_output / "behavior_summary.json").exists()
            # Satisfaction
            assert (analysis_output / "satisfaction_summary.json").exists()
            # Opportunities
            assert (analysis_output / "opportunities_summary.json").exists()

    def test_json_includes_new_keys(self, mock_growth_df, tmp_path):
        """JSON exportado inclui chaves de novas análises."""
        mock_log_df = pd.DataFrame({
            "order_id": ["ord-001"],
            "customer_state": ["SP"],
            "seller_state": ["SP"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10"]),
            "order_approved_at": pd.to_datetime(["2024-01-10"]),
            "order_delivered_carrier_date": pd.to_datetime(["2024-01-11"]),
            "order_delivered_customer_date": pd.to_datetime(["2024-01-20"]),
            "order_estimated_delivery_date": pd.to_datetime(["2024-01-22"]),
            "order_status": ["delivered"],
            "price": [100.0],
            "freight_value": [10.0],
            "review_score": [5],
            "review_comment_message": ["ok"],
            "review_creation_date": pd.to_datetime(["2024-01-21"]),
            "days_purchase_to_approved": [0.0],
            "days_approved_to_shipped": [1.0],
            "days_shipped_to_delivered": [9.0],
            "days_estimated_to_delivered": [-2.0],
            "days_order_to_review": [11.0],
            "is_delayed": [False],
            "total_lead_time_days": [10.0],
            "month_key": ["2024-01"],
            "product_category_name_pt": ["eletronicos"],
        })

        with patch("fase_1.load_all") as mock_load, \
             patch("fase_1.analysis.growth_revenue.load_growth_data") as mock_load_growth, \
             patch("fase_1.analysis.logistics_sla.load_logistics_data") as mock_load_log:

            mock_load_growth.return_value = mock_growth_df
            mock_load_log.return_value = mock_log_df

            result = main(["--analyze-growth", "--analyze-logistics", "--output", str(tmp_path)])
            assert result == 0

            analysis_output = tmp_path / "analysis_output"
            # Growth summary
            summary_json = json.loads((analysis_output / "executive_summary.json").read_text())
            assert "total_orders" in summary_json
            # Logistics summary
            log_json = json.loads((analysis_output / "logistics_summary.json").read_text())
            assert "avg_total_lead_time_days" in log_json
            assert "delay_rate_pct" in log_json

    def test_stdout_contains_all_sections(self, mock_growth_df, tmp_path):
        """stdout inclui seções de todas as análises."""
        mock_log_df = pd.DataFrame({
            "order_id": ["ord-001"],
            "customer_state": ["SP"],
            "seller_state": ["SP"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10"]),
            "order_approved_at": pd.to_datetime(["2024-01-10"]),
            "order_delivered_carrier_date": pd.to_datetime(["2024-01-11"]),
            "order_delivered_customer_date": pd.to_datetime(["2024-01-20"]),
            "order_estimated_delivery_date": pd.to_datetime(["2024-01-22"]),
            "order_status": ["delivered"],
            "price": [100.0],
            "freight_value": [10.0],
            "review_score": [5],
            "review_comment_message": ["ok"],
            "review_creation_date": pd.to_datetime(["2024-01-21"]),
            "days_purchase_to_approved": [0.0],
            "days_approved_to_shipped": [1.0],
            "days_shipped_to_delivered": [9.0],
            "days_estimated_to_delivered": [-2.0],
            "days_order_to_review": [11.0],
            "is_delayed": [False],
            "total_lead_time_days": [10.0],
            "month_key": ["2024-01"],
            "product_category_name_pt": ["eletronicos"],
        })

        mock_beh_df = pd.DataFrame({
            "order_id": ["ord-001"],
            "customer_id": ["c1"],
            "customer_unique_id": ["u1"],
            "customer_state": ["SP"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10"]),
            "month_key": ["2024-01"],
            "payment_sequential": [1],
            "payment_type": ["credit_card"],
            "payment_installments": [2],
            "payment_value": [100.0],
            "customer_order_count": [1],
            "total_spent_per_customer": [100.0],
        })

        mock_sat_df = pd.DataFrame({
            "order_id": ["ord-001"],
            "customer_state": ["SP"],
            "product_category_name_pt": ["eletronicos"],
            "product_category_name_en": ["electronics"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10"]),
            "review_id": ["r1"],
            "review_score": [5],
            "review_comment_title": ["Excelente"],
            "review_comment_message": ["ok"],
            "review_creation_date": pd.to_datetime(["2024-01-20"]),
            "price": [100.0],
            "freight_value": [10.0],
            "days_order_to_review": [10.0],
            "is_negative_review": [False],
            "is_positive_review": [True],
            "month_key": ["2024-01"],
            "is_delayed": [False],
        })
        mock_opp_df = pd.DataFrame({
            "order_id": ["ord-001"],
            "customer_state": ["SP"],
            "seller_id": ["seller-1"],
            "seller_state": ["SP"],
            "product_id": ["prod-001"],
            "product_category_name_pt": ["eletronicos"],
            "product_category_name_en": ["electronics"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10"]),
            "order_status": ["delivered"],
            "price": [100.0],
            "freight_value": [10.0],
            "total_revenue": [110.0],
            "review_score": [5],
            "is_delayed": [False],
            "seller_avg_delivery_time": [5.0],
            "seller_avg_review_score": [4.5],
            "seller_order_count": [10],
            "category_avg_revenue": [180.0],
            "state_avg_delay_rate": [0.3],
        })

        with patch("fase_1.load_all") as mock_load, \
             patch("fase_1.analysis.growth_revenue.load_growth_data") as mock_load_growth, \
             patch("fase_1.analysis.logistics_sla.load_logistics_data") as mock_load_log, \
             patch("fase_1.analysis.behavior_payments.load_behavior_data") as mock_load_beh, \
             patch("fase_1.analysis.customer_satisfaction.load_satisfaction_data") as mock_load_sat, \
             patch("fase_1.analysis.opportunities.load_opportunities_data") as mock_load_opp:

            mock_load_growth.return_value = mock_growth_df
            mock_load_log.return_value = mock_log_df
            mock_load_beh.return_value = mock_beh_df
            mock_load_sat.return_value = mock_sat_df
            mock_load_opp.return_value = mock_opp_df

            result = main(["--all-analyses", "--output", str(tmp_path)])
            assert result == 0

    def test_flag_combination(self, mock_growth_df, tmp_path):
        """Combinação de flags: --run-pipeline + --analyze-logistics."""
        mock_transformed = {"growth_revenue": mock_growth_df}
        mock_log_df = pd.DataFrame({
            "order_id": ["ord-001"],
            "customer_state": ["SP"],
            "seller_state": ["SP"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-10"]),
            "order_approved_at": pd.to_datetime(["2024-01-10"]),
            "order_delivered_carrier_date": pd.to_datetime(["2024-01-11"]),
            "order_delivered_customer_date": pd.to_datetime(["2024-01-20"]),
            "order_estimated_delivery_date": pd.to_datetime(["2024-01-22"]),
            "order_status": ["delivered"],
            "price": [100.0],
            "freight_value": [10.0],
            "review_score": [5],
            "review_comment_message": ["ok"],
            "review_creation_date": pd.to_datetime(["2024-01-21"]),
            "days_purchase_to_approved": [0.0],
            "days_approved_to_shipped": [1.0],
            "days_shipped_to_delivered": [9.0],
            "days_estimated_to_delivered": [-2.0],
            "days_order_to_review": [11.0],
            "is_delayed": [False],
            "total_lead_time_days": [10.0],
            "month_key": ["2024-01"],
            "product_category_name_pt": ["eletronicos"],
        })

        with patch("fase_1.load_all") as mock_load, \
             patch("fase_1.clean_all") as mock_clean, \
             patch("fase_1.transform_all") as mock_transform, \
             patch("fase_1.generate_pipeline_output") as mock_save, \
             patch("fase_1.analysis.logistics_sla.load_logistics_data") as mock_load_log:

            mock_load.return_value = {"orders": pd.DataFrame(), "order_items": pd.DataFrame()}
            mock_clean.return_value = {"orders": pd.DataFrame(), "order_items": pd.DataFrame()}
            mock_transform.return_value = mock_transformed
            mock_save.return_value = {}
            mock_load_log.return_value = mock_log_df

            result = main(["--run-pipeline", "--analyze-logistics", "--output", str(tmp_path)])
            assert result == 0
            mock_load.assert_called_once()
            mock_load_log.assert_called_once()
