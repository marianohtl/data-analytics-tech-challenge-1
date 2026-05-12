"""
Testes unitários para o módulo de análise de crescimento e receita.
"""

from __future__ import annotations

import datetime

import pandas as pd
import pytest

from fase_1.analysis.growth_revenue import (
    average_ticket_trend,
    category_profitability,
    load_growth_data,
    monthly_order_evolution,
    revenue_by_category,
    revenue_by_state,
    top_products,
    top_sellers,
)


# ---------------------------------------------------------------------------
# Fixtures — synthetic data matching growth_revenue parquet schema
# ---------------------------------------------------------------------------

@pytest.fixture
def growth_df():
    """DataFrame sintético com colunas do growth_revenue parquet."""
    return pd.DataFrame({
        "order_id": [
            "ord-001", "ord-002", "ord-003", "ord-004", "ord-005",
            "ord-006", "ord-007", "ord-008", "ord-009", "ord-010",
        ],
        "customer_state": [
            "SP", "RJ", "SP", "MG", "RS",
            "SP", "RJ", "PR", "SP", "MG",
        ],
        "seller_state": [
            "SP", "RJ", "SP", "MG", "RS",
            "SP", "RJ", "PR", "SP", "MG",
        ],
        "order_purchase_timestamp": pd.to_datetime([
            "2024-01-10", "2024-01-15", "2024-02-10", "2024-02-20", "2024-03-05",
            "2024-03-15", "2024-03-20", "2024-04-01", "2024-04-10", "2024-04-20",
        ]),
        "order_status": ["delivered"] * 10,
        "year": [2024] * 10,
        "month": [1, 1, 2, 2, 3, 3, 3, 4, 4, 4],
        "quarter": [1, 1, 1, 1, 1, 1, 1, 2, 2, 2],
        "month_key": [
            "2024-01", "2024-01", "2024-02", "2024-02", "2024-03",
            "2024-03", "2024-03", "2024-04", "2024-04", "2024-04",
        ],
        "quarter_key": [
            "2024-Q1", "2024-Q1", "2024-Q1", "2024-Q1", "2024-Q1",
            "2024-Q1", "2024-Q1", "2024-Q2", "2024-Q2", "2024-Q2",
        ],
        "price": [100.0, 200.0, 150.0, 300.0, 50.0,
                  120.0, 180.0, 250.0, 90.0, 270.0],
        "freight_value": [10.0, 20.0, 15.0, 30.0, 5.0,
                          12.0, 18.0, 25.0, 9.0, 27.0],
        "total_revenue": [110.0, 220.0, 165.0, 330.0, 55.0,
                          132.0, 198.0, 275.0, 99.0, 297.0],
        "avg_ticket": [110.0, 220.0, 165.0, 330.0, 55.0,
                       132.0, 198.0, 275.0, 99.0, 297.0],
        "payment_type": ["credit_card"] * 10,
        "payment_installments": [1] * 10,
        "payment_value": [110.0, 220.0, 165.0, 330.0, 55.0,
                          132.0, 198.0, 275.0, 99.0, 297.0],
        "product_category_name_pt": [
            "eletronicos", "moveis", "eletronicos", "livros", "esporte_e_lazer",
            "beleza", "moveis", "eletronicos", "livros", "livros",
        ],
        "product_category_name_en": [
            "electronics", "furniture", "electronics", "books", "sport_and_leisure",
            "beauty", "furniture", "electronics", "books", "books",
        ],
        "product_id": [
            "prod-001", "prod-002", "prod-001", "prod-003", "prod-004",
            "prod-005", "prod-002", "prod-001", "prod-003", "prod-006",
        ],
        "seller_id": [
            "seller-1", "seller-2", "seller-1", "seller-3", "seller-4",
            "seller-1", "seller-2", "seller-1", "seller-3", "seller-3",
        ],
        "order_delivered_carrier_date": pd.to_datetime([
            "2024-01-11", "2024-01-16", "2024-02-11", "2024-02-21", "2024-03-06",
            "2024-03-16", "2024-03-21", "2024-04-02", "2024-04-11", "2024-04-21",
        ]),
      "order_delivered_customer_date": pd.to_datetime([
            "2024-01-20", "2024-01-25", "2024-02-20", "2024-03-01", "2024-03-15",
            "2024-03-25", "2024-03-30", "2024-04-10", "2024-04-20", "2024-05-01",
        ]),
        "total_lead_time_days": [10.0, 10.0, 10.0, 10.0, 10.0,
                                  10.0, 10.0, 10.0, 10.0, 10.0],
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
            "order_delivered_carrier_date": pd.Series(dtype="datetime64[ms]"),
            "order_delivered_customer_date": pd.Series(dtype="datetime64[ms]"),
            "total_lead_time_days": pd.Series(dtype="float32"),
            "month_key": pd.Series(dtype="str"),
        })


# ---------------------------------------------------------------------------
# load_growth_data
# ---------------------------------------------------------------------------

class TestLoadGrowthData:
    def test_load_existing_file(self, tmp_path):
        """Carrega parquet existente sem erro."""
        df = pd.DataFrame({"order_id": ["a"], "total_revenue": [10.0]})
        parquet_path = tmp_path / "growth_revenue.parquet"
        df.to_parquet(parquet_path, engine="pyarrow")

        result = load_growth_data(processed_dir=str(tmp_path))
        assert len(result) == 1
        assert "order_id" in result.columns

    def test_missing_file_raises(self, tmp_path):
        """Arquivo inexistente levanta FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_growth_data(processed_dir=str(tmp_path))


# ---------------------------------------------------------------------------
# monthly_order_evolution
# ---------------------------------------------------------------------------

class TestMonthlyOrderEvolution:
    def test_returns_correct_columns(self, growth_df):
        result = monthly_order_evolution(growth_df)
        expected_cols = {"month_key", "order_count", "total_revenue", "avg_ticket"}
        assert set(result.columns) == expected_cols

    def test_aggregation_correct(self, growth_df):
        result = monthly_order_evolution(growth_df)
        # 2024-01 has 2 orders
        jan = result[result["month_key"] == "2024-01"]
        assert len(jan) == 1
        assert jan.iloc[0]["order_count"] == 2
        assert jan.iloc[0]["total_revenue"] == pytest.approx(330.0)  # 110 + 220

    def test_sorted_by_month(self, growth_df):
        result = monthly_order_evolution(growth_df)
        months = result["month_key"].tolist()
        assert months == sorted(months)

    def test_empty_dataframe(self, empty_df):
        result = monthly_order_evolution(empty_df)
        assert result.empty
        assert set(result.columns) == {"month_key", "order_count", "total_revenue", "avg_ticket"}


# ---------------------------------------------------------------------------
# revenue_by_category
# ---------------------------------------------------------------------------

class TestRevenueByCategory:
    def test_returns_correct_columns(self, growth_df):
        result = revenue_by_category(growth_df)
        expected_cols = {"category", "revenue", "order_count", "pct_of_total"}
        assert set(result.columns) == expected_cols

    def test_percentages_sum_to_100(self, growth_df):
        result = revenue_by_category(growth_df)
        assert result["pct_of_total"].sum() == pytest.approx(100.0, abs=0.1)

    def test_sorted_by_revenue_desc(self, growth_df):
        result = revenue_by_category(growth_df)
        revenues = result["revenue"].tolist()
        assert revenues == sorted(revenues, reverse=True)

    def test_single_category(self):
        df = pd.DataFrame({
            "order_id": ["a", "b"],
            "customer_state": ["SP", "RJ"],
            "seller_state": ["SP", "RJ"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "total_revenue": [100.0, 200.0],
            "avg_ticket": [100.0, 200.0],
            "product_category_name_pt": ["eletronicos", "eletronicos"],
            "product_id": ["p1", "p2"],
            "seller_id": ["s1", "s2"],
            "month_key": ["2024-01", "2024-01"],
        })
        result = revenue_by_category(df)
        assert len(result) == 1
        assert result.iloc[0]["category"] == "eletronicos"
        assert result.iloc[0]["pct_of_total"] == pytest.approx(100.0)

    def test_empty_dataframe(self, empty_df):
        result = revenue_by_category(empty_df)
        assert result.empty
        assert set(result.columns) == {"category", "revenue", "order_count", "pct_of_total"}


# ---------------------------------------------------------------------------
# revenue_by_state
# ---------------------------------------------------------------------------

class TestRevenueByState:
    def test_returns_correct_columns(self, growth_df):
        result = revenue_by_state(growth_df)
        expected_cols = {"uf", "revenue", "order_count", "pct_of_total"}
        assert set(result.columns) == expected_cols

    def test_percentages_sum_to_100(self, growth_df):
        result = revenue_by_state(growth_df)
        assert result["pct_of_total"].sum() == pytest.approx(100.0, abs=0.1)

    def test_sorted_by_revenue_desc(self, growth_df):
        result = revenue_by_state(growth_df)
        revenues = result["revenue"].tolist()
        assert revenues == sorted(revenues, reverse=True)

    def test_mg_is_top(self, growth_df):
        result = revenue_by_state(growth_df)
        # MG has 2 high-value orders (330 + 297 = 627), more than SP (506)
        assert result.iloc[0]["uf"] == "MG"

    def test_empty_dataframe(self, empty_df):
        result = revenue_by_state(empty_df)
        assert result.empty
        assert set(result.columns) == {"uf", "revenue", "order_count", "pct_of_total"}


# ---------------------------------------------------------------------------
# top_products
# ---------------------------------------------------------------------------

class TestTopProducts:
    def test_returns_correct_columns(self, growth_df):
        result = top_products(growth_df)
        expected_cols = {"product_id", "category", "revenue", "order_count"}
        assert set(result.columns) == expected_cols

    def test_limit_n(self, growth_df):
        result = top_products(growth_df, n=3)
        assert len(result) == 3

    def test_sorted_by_revenue_desc(self, growth_df):
        result = top_products(growth_df)
        revenues = result["revenue"].tolist()
        assert revenues == sorted(revenues, reverse=True)

    def test_default_n(self, growth_df):
        result = top_products(growth_df)
        assert len(result) == len(growth_df["product_id"].unique())

    def test_empty_dataframe(self, empty_df):
        result = top_products(empty_df)
        assert result.empty
        assert set(result.columns) == {"product_id", "category", "revenue", "order_count"}


# ---------------------------------------------------------------------------
# top_sellers
# ---------------------------------------------------------------------------

class TestTopSellers:
    def test_returns_correct_columns(self, growth_df):
        result = top_sellers(growth_df)
        expected_cols = {"seller_id", "seller_state", "total_revenue", "order_count", "avg_delivery_time"}
        assert set(result.columns) == expected_cols

    def test_limit_n(self, growth_df):
        result = top_sellers(growth_df, n=3)
        assert len(result) == 3

    def test_sorted_by_revenue_desc(self, growth_df):
        result = top_sellers(growth_df)
        revenues = result["total_revenue"].tolist()
        assert revenues == sorted(revenues, reverse=True)

    def test_avg_delivery_time_computed(self, growth_df):
        result = top_sellers(growth_df)
        # Should have avg_delivery_time column with numeric values
        assert "avg_delivery_time" in result.columns

    def test_empty_dataframe(self, empty_df):
        result = top_sellers(empty_df)
        assert result.empty
        assert set(result.columns) == {"seller_id", "seller_state", "total_revenue", "order_count", "avg_delivery_time"}


# ---------------------------------------------------------------------------
# average_ticket_trend
# ---------------------------------------------------------------------------

class TestAverageTicketTrend:
    def test_returns_correct_columns(self, growth_df):
        result = average_ticket_trend(growth_df)
        expected_cols = {"month_key", "avg_ticket"}
        assert set(result.columns) == expected_cols

    def test_sorted_by_month(self, growth_df):
        result = average_ticket_trend(growth_df)
        months = result["month_key"].tolist()
        assert months == sorted(months)

    def test_values_are_numeric(self, growth_df):
        result = average_ticket_trend(growth_df)
        assert result["avg_ticket"].dtype in [float, "float32", "float64"]

    def test_empty_dataframe(self, empty_df):
        result = average_ticket_trend(empty_df)
        assert result.empty
        assert set(result.columns) == {"month_key", "avg_ticket"}


# ---------------------------------------------------------------------------
# category_profitability
# ---------------------------------------------------------------------------

class TestCategoryProfitability:
    def test_returns_correct_columns(self, growth_df):
        result = category_profitability(growth_df)
        expected_cols = {"category", "total_revenue", "total_freight", "margin_proxy_pct",
                         "order_count", "avg_price", "avg_freight_pct"}
        assert set(result.columns) == expected_cols

    def test_margin_is_between_0_and_100(self, growth_df):
        result = category_profitability(growth_df)
        assert all(0 <= m <= 100 for m in result["margin_proxy_pct"])

    def test_sorted_by_margin_desc(self, growth_df):
        result = category_profitability(growth_df)
        margins = result["margin_proxy_pct"].tolist()
        assert margins == sorted(margins, reverse=True)

    def test_freight_pct_positive(self, growth_df):
        result = category_profitability(growth_df)
        assert all(f >= 0 for f in result["avg_freight_pct"])

    def test_empty_dataframe(self, empty_df):
        result = category_profitability(empty_df)
        assert result.empty
        assert set(result.columns) == {"category", "total_revenue", "total_freight", "margin_proxy_pct",
                                       "order_count", "avg_price", "avg_freight_pct"}
