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
        """Sem flags executa pipeline + análise."""
        mock_transformed = {"growth_revenue": mock_growth_df}

        with patch("fase_1.load_all") as mock_load, \
             patch("fase_1.clean_all") as mock_clean, \
             patch("fase_1.transform_all") as mock_transform, \
             patch("fase_1.generate_pipeline_output") as mock_save:

            mock_load.return_value = {"orders": pd.DataFrame(), "order_items": pd.DataFrame()}
            mock_clean.return_value = {"orders": pd.DataFrame(), "order_items": pd.DataFrame()}
            mock_transform.return_value = mock_transformed
            mock_save.return_value = {}

            result = main(["--output", str(tmp_path)])
            assert result == 0
            mock_load.assert_called_once()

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
