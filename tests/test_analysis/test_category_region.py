"""
Testes unitários para o módulo de análise de categoria e região.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fase_1.analysis.category_region import (
    category_share_timeline,
    category_state_matrix,
    region_pivot,
    state_share_timeline,
)


# ---------------------------------------------------------------------------
# Fixtures — synthetic data matching growth_revenue parquet schema
# ---------------------------------------------------------------------------

@pytest.fixture
def growth_df():
    """DataFrame sintético com dados variados por mês, categoria e estado."""
    return pd.DataFrame({
        "order_id": [
            "ord-001", "ord-002", "ord-003", "ord-004", "ord-005",
            "ord-006", "ord-007", "ord-008", "ord-009", "ord-010",
            "ord-011", "ord-012", "ord-013", "ord-014", "ord-015",
        ],
        "customer_state": [
            "SP", "RJ", "SP", "MG", "RS",
            "SP", "RJ", "PR", "SP", "MG",
            "SP", "RJ", "MG", "RS", "SP",
        ],
        "seller_state": [
            "SP", "RJ", "SP", "MG", "RS",
            "SP", "RJ", "PR", "SP", "MG",
            "SP", "RJ", "MG", "RS", "SP",
        ],
        "order_purchase_timestamp": pd.to_datetime([
            "2024-01-10", "2024-01-15", "2024-01-20", "2024-02-10", "2024-02-20",
            "2024-02-25", "2024-03-05", "2024-03-15", "2024-03-20", "2024-04-01",
            "2024-04-10", "2024-04-15", "2024-04-20", "2024-05-05", "2024-05-15",
        ]),
        "order_status": ["delivered"] * 15,
        "year": [2024] * 15,
        "month": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5],
        "quarter": [1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2],
        "month_key": [
            "2024-01", "2024-01", "2024-01", "2024-02", "2024-02",
            "2024-02", "2024-03", "2024-03", "2024-03", "2024-04",
            "2024-04", "2024-04", "2024-04", "2024-05", "2024-05",
        ],
        "quarter_key": [
            "2024-Q1", "2024-Q1", "2024-Q1", "2024-Q1", "2024-Q1",
            "2024-Q1", "2024-Q1", "2024-Q1", "2024-Q1", "2024-Q2",
            "2024-Q2", "2024-Q2", "2024-Q2", "2024-Q2", "2024-Q2",
        ],
        "price": [100.0, 200.0, 150.0, 300.0, 50.0,
                  120.0, 180.0, 250.0, 90.0, 270.0,
                  110.0, 190.0, 280.0, 60.0, 130.0],
        "freight_value": [10.0, 20.0, 15.0, 30.0, 5.0,
                          12.0, 18.0, 25.0, 9.0, 27.0,
                          11.0, 19.0, 28.0, 6.0, 13.0],
        "total_revenue": [110.0, 220.0, 165.0, 330.0, 55.0,
                          132.0, 198.0, 275.0, 99.0, 297.0,
                          121.0, 209.0, 308.0, 66.0, 143.0],
        "avg_ticket": [110.0, 220.0, 165.0, 330.0, 55.0,
                       132.0, 198.0, 275.0, 99.0, 297.0,
                       121.0, 209.0, 308.0, 66.0, 143.0],
        "payment_type": ["credit_card"] * 15,
        "payment_installments": [1] * 15,
        "payment_value": [110.0, 220.0, 165.0, 330.0, 55.0,
                          132.0, 198.0, 275.0, 99.0, 297.0,
                          121.0, 209.0, 308.0, 66.0, 143.0],
        "product_category_name_pt": [
            "eletronicos", "moveis", "eletronicos", "livros", "esporte_e_lazer",
            "beleza", "moveis", "eletronicos", "livros", "livros",
            "eletronicos", "moveis", "livros", "esporte_e_lazer", "beleza",
        ],
        "product_category_name_en": [
            "electronics", "furniture", "electronics", "books", "sport_and_leisure",
            "beauty", "furniture", "electronics", "books", "books",
            "electronics", "furniture", "books", "sport_and_leisure", "beauty",
        ],
        "product_id": [
            "prod-001", "prod-002", "prod-003", "prod-004", "prod-005",
            "prod-006", "prod-002", "prod-001", "prod-003", "prod-004",
            "prod-001", "prod-002", "prod-004", "prod-005", "prod-006",
        ],
        "seller_id": [
            "seller-1", "seller-2", "seller-1", "seller-3", "seller-4",
            "seller-1", "seller-2", "seller-1", "seller-3", "seller-3",
            "seller-1", "seller-2", "seller-3", "seller-4", "seller-1",
        ],
        "order_delivered_carrier_date": pd.to_datetime([
            "2024-01-11", "2024-01-16", "2024-01-21", "2024-02-11", "2024-02-21",
            "2024-02-26", "2024-03-06", "2024-03-16", "2024-03-21", "2024-04-02",
            "2024-04-11", "2024-04-16", "2024-04-21", "2024-05-06", "2024-05-16",
        ]),
        "order_delivered_customer_date": pd.to_datetime([
            "2024-01-20", "2024-01-25", "2024-01-30", "2024-02-20", "2024-03-01",
            "2024-03-06", "2024-03-15", "2024-03-25", "2024-03-30", "2024-04-10",
            "2024-04-20", "2024-04-25", "2024-05-01", "2024-05-15", "2024-05-25",
        ]),
    })


@pytest.fixture
def empty_df():
    """DataFrame vazio com as colunas corretas."""
    return pd.DataFrame({
        "order_id": pd.Series(dtype="str"),
        "customer_state": pd.Series(dtype="str"),
        "seller_state": pd.Series(dtype="str"),
        "order_purchase_timestamp": pd.Series(dtype="datetime64[ms]"),
        "total_revenue": pd.Series(dtype="float32"),
        "avg_ticket": pd.Series(dtype="float32"),
        "product_category_name_pt": pd.Series(dtype="str"),
        "product_id": pd.Series(dtype="str"),
        "seller_id": pd.Series(dtype="str"),
        "month_key": pd.Series(dtype="str"),
        "quarter_key": pd.Series(dtype="str"),
    })


# ---------------------------------------------------------------------------
# category_share_timeline
# ---------------------------------------------------------------------------

class TestCategoryShareTimeline:
    def test_returns_correct_columns(self, growth_df):
        result = category_share_timeline(growth_df)
        expected_cols = {"month_key", "product_category_name_pt", "revenue", "pct_of_month"}
        assert set(result.columns) == expected_cols

    def test_percentages_sum_to_100_per_month(self, growth_df):
        result = category_share_timeline(growth_df)
        for month in result["month_key"].unique():
            month_mask = result["month_key"] == month
            pct_sum = result.loc[month_mask, "pct_of_month"].sum()
            assert pct_sum == pytest.approx(100.0, abs=0.1)

    def test_sorted_correctly(self, growth_df):
        result = category_share_timeline(growth_df)
        # Sort by month_key ascending, then revenue descending within each month
        for month in result["month_key"].unique():
            month_data = result[result["month_key"] == month]
            revenues = month_data["revenue"].tolist()
            assert revenues == sorted(revenues, reverse=True)

    def test_empty_dataframe(self, empty_df):
        result = category_share_timeline(empty_df)
        assert result.empty
        assert set(result.columns) == {"month_key", "product_category_name_pt", "revenue", "pct_of_month"}


# ---------------------------------------------------------------------------
# state_share_timeline
# ---------------------------------------------------------------------------

class TestStateShareTimeline:
    def test_returns_correct_columns(self, growth_df):
        result = state_share_timeline(growth_df)
        expected_cols = {"month_key", "customer_state", "revenue", "pct_of_month"}
        assert set(result.columns) == expected_cols

    def test_percentages_sum_to_100_per_month(self, growth_df):
        result = state_share_timeline(growth_df)
        for month in result["month_key"].unique():
            month_mask = result["month_key"] == month
            pct_sum = result.loc[month_mask, "pct_of_month"].sum()
            assert pct_sum == pytest.approx(100.0, abs=0.1)

    def test_sorted_correctly(self, growth_df):
        result = state_share_timeline(growth_df)
        for month in result["month_key"].unique():
            month_data = result[result["month_key"] == month]
            revenues = month_data["revenue"].tolist()
            assert revenues == sorted(revenues, reverse=True)

    def test_empty_dataframe(self, empty_df):
        result = state_share_timeline(empty_df)
        assert result.empty
        assert set(result.columns) == {"month_key", "customer_state", "revenue", "pct_of_month"}


# ---------------------------------------------------------------------------
# category_state_matrix
# ---------------------------------------------------------------------------

class TestCategoryStateMatrix:
    def test_returns_correct_columns(self, growth_df):
        result = category_state_matrix(growth_df)
        expected_cols = {"product_category_name_pt", "customer_state", "revenue"}
        assert set(result.columns) == expected_cols

    def test_cross_tab_populated(self, growth_df):
        result = category_state_matrix(growth_df)
        # Should have multiple category-state combinations
        assert len(result) > 0

    def test_revenue_positive(self, growth_df):
        result = category_state_matrix(growth_df)
        assert (result["revenue"] > 0).all()

    def test_sorted_by_category_and_revenue(self, growth_df):
        result = category_state_matrix(growth_df)
        # Within each category, revenue should be descending
        for cat in result["product_category_name_pt"].unique():
            cat_data = result[result["product_category_name_pt"] == cat]
            revenues = cat_data["revenue"].tolist()
            assert revenues == sorted(revenues, reverse=True)

    def test_empty_dataframe(self, empty_df):
        result = category_state_matrix(empty_df)
        assert result.empty
        assert set(result.columns) == {"product_category_name_pt", "customer_state", "revenue"}


# ---------------------------------------------------------------------------
# region_pivot
# ---------------------------------------------------------------------------

class TestRegionPivot:
    def test_returns_correct_columns(self, growth_df):
        result = region_pivot(growth_df)
        expected_cols = {"quarter_key", "category", "revenue", "order_count", "avg_ticket"}
        assert set(result.columns) == expected_cols

    def test_aggregation_by_quarter_and_category(self, growth_df):
        result = region_pivot(growth_df)
        # Should have entries for Q1 and Q2
        quarters = result["quarter_key"].unique()
        assert "2024-Q1" in quarters
        assert "2024-Q2" in quarters

    def test_sorted_correctly(self, growth_df):
        result = region_pivot(growth_df)
        for quarter in result["quarter_key"].unique():
            quarter_data = result[result["quarter_key"] == quarter]
            revenues = quarter_data["revenue"].tolist()
            assert revenues == sorted(revenues, reverse=True)

    def test_order_count_positive(self, growth_df):
        result = region_pivot(growth_df)
        assert (result["order_count"] > 0).all()

    def test_empty_dataframe(self, empty_df):
        result = region_pivot(empty_df)
        assert result.empty
        assert set(result.columns) == {"quarter_key", "category", "revenue", "order_count", "avg_ticket"}
