"""
Testes unitários para o módulo de resumo executivo e top performers.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fase_1.analysis.report import (
    format_for_presentation,
    generate_executive_summary,
    get_top_performers,
)


# ---------------------------------------------------------------------------
# Fixtures — synthetic data matching growth_revenue parquet schema
# ---------------------------------------------------------------------------

@pytest.fixture
def growth_df():
    """DataFrame sintético com dados variados para testes."""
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
    })


@pytest.fixture
def single_month_df():
    """DataFrame com dados de um único mês — para testar edge cases."""
    return pd.DataFrame({
        "order_id": ["ord-001", "ord-002"],
        "customer_state": ["SP", "RJ"],
        "seller_state": ["SP", "RJ"],
        "order_purchase_timestamp": pd.to_datetime(["2024-01-10", "2024-01-15"]),
        "order_status": ["delivered"] * 2,
        "year": [2024, 2024],
        "month": [1, 1],
        "quarter": [1, 1],
        "month_key": ["2024-01", "2024-01"],
        "quarter_key": ["2024-Q1", "2024-Q1"],
        "price": [100.0, 200.0],
        "freight_value": [10.0, 20.0],
        "total_revenue": [110.0, 220.0],
        "avg_ticket": [110.0, 220.0],
        "payment_type": ["credit_card"] * 2,
        "payment_installments": [1, 1],
        "payment_value": [110.0, 220.0],
        "product_category_name_pt": ["eletronicos", "moveis"],
        "product_category_name_en": ["electronics", "furniture"],
        "product_id": ["prod-001", "prod-002"],
        "seller_id": ["seller-1", "seller-2"],
        "order_delivered_carrier_date": pd.to_datetime(["2024-01-11", "2024-01-16"]),
        "order_delivered_customer_date": pd.to_datetime(["2024-01-20", "2024-01-25"]),
    })


@pytest.fixture
def negative_growth_df():
    """DataFrame com crescimento negativo mês a mês."""
    return pd.DataFrame({
        "order_id": ["ord-001", "ord-002"],
        "customer_state": ["SP", "SP"],
        "seller_state": ["SP", "SP"],
        "order_purchase_timestamp": pd.to_datetime(["2024-01-10", "2024-02-10"]),
        "order_status": ["delivered"] * 2,
        "year": [2024, 2024],
        "month": [1, 2],
        "quarter": [1, 1],
        "month_key": ["2024-01", "2024-02"],
        "quarter_key": ["2024-Q1", "2024-Q1"],
        "price": [500.0, 100.0],
        "freight_value": [50.0, 10.0],
        "total_revenue": [550.0, 110.0],
        "avg_ticket": [550.0, 110.0],
        "payment_type": ["credit_card"] * 2,
        "payment_installments": [1, 1],
        "payment_value": [550.0, 110.0],
        "product_category_name_pt": ["eletronicos", "eletronicos"],
        "product_category_name_en": ["electronics", "electronics"],
        "product_id": ["prod-001", "prod-001"],
        "seller_id": ["seller-1", "seller-1"],
        "order_delivered_carrier_date": pd.to_datetime(["2024-01-11", "2024-02-11"]),
        "order_delivered_customer_date": pd.to_datetime(["2024-01-20", "2024-02-20"]),
    })


# ---------------------------------------------------------------------------
# generate_executive_summary
# ---------------------------------------------------------------------------

class TestGenerateExecutiveSummary:
    def test_returns_dict(self, growth_df):
        result = generate_executive_summary(growth_df)
        assert isinstance(result, dict)

    def test_required_keys(self, growth_df):
        result = generate_executive_summary(growth_df)
        required_keys = {
            "total_orders", "total_revenue", "avg_ticket_overall",
            "best_month", "worst_month", "top_category", "top_state",
            "revenue_growth_mom",
        }
        assert required_keys.issubset(result.keys())

    def test_total_orders(self, growth_df):
        result = generate_executive_summary(growth_df)
        assert result["total_orders"] == 10

    def test_total_revenue(self, growth_df):
        result = generate_executive_summary(growth_df)
        # Sum of all total_revenue values
        expected = sum(growth_df["total_revenue"])
        assert result["total_revenue"] == pytest.approx(expected)

    def test_avg_ticket_overall(self, growth_df):
        result = generate_executive_summary(growth_df)
        expected = growth_df["total_revenue"].mean()
        assert result["avg_ticket_overall"] == pytest.approx(expected, abs=0.01)

    def test_best_month(self, growth_df):
        result = generate_executive_summary(growth_df)
        # 2024-04 has highest revenue (275 + 99 + 297 = 671)
        assert result["best_month"] == "2024-04"

    def test_worst_month(self, growth_df):
        result = generate_executive_summary(growth_df)
        # 2024-01 has lowest revenue (110 + 220 = 330)
        assert result["worst_month"] == "2024-01"

    def test_top_category(self, growth_df):
        result = generate_executive_summary(growth_df)
        # livros: 330 + 99 + 297 = 726
        # eletronicos: 110 + 165 + 275 = 550
        assert result["top_category"] == "livros"

    def test_top_state(self, growth_df):
        result = generate_executive_summary(growth_df)
        # MG: 330 + 297 = 627
        # SP: 110 + 165 + 132 + 99 = 506
        assert result["top_state"] == "MG"

    def test_revenue_growth_mom(self, growth_df):
        result = generate_executive_summary(growth_df)
        # Last 2 months: 2024-03 (198+275+99=572), 2024-04 (121+209+308=638)
        # Wait, let me recalculate: 2024-03 = 198+275+99 = 572, 2024-04 = 121+209+308 = 638
        # Actually the data is: 2024-03 = 198+275+99=572, 2024-04 = 121+209+308=638
        # But wait, the data has: 2024-04 orders with values 121, 209, 308? No.
        # Let me check: ord-009 is 2024-04 with 99, ord-010 is 2024-04 with 297
        # Actually from the fixture: ord-008 (2024-04, 275), ord-009 (2024-04, 99), ord-010 (2024-04, 297)
        # 2024-03 = 198+275+99 = 572, 2024-04 = 275+99+297 = 671
        # Growth = (671 - 572) / 572 * 100 = 17.31%
        assert result["revenue_growth_mom"] is not None
        assert result["revenue_growth_mom"] > 0

    def test_negative_growth(self, negative_growth_df):
        result = generate_executive_summary(negative_growth_df)
        # 2024-01 = 550, 2024-02 = 110
        # Growth = (110 - 550) / 550 * 100 = -80%
        assert result["revenue_growth_mom"] == pytest.approx(-80.0)

    def test_single_month_no_growth(self, single_month_df):
        result = generate_executive_summary(single_month_df)
        # Only one month, so no MoM growth possible
        assert result["revenue_growth_mom"] is None

    def test_best_month_is_string(self, growth_df):
        result = generate_executive_summary(growth_df)
        assert isinstance(result["best_month"], str)


# ---------------------------------------------------------------------------
# get_top_performers
# ---------------------------------------------------------------------------

class TestGetTopPerformers:
    def test_returns_dict_with_three_keys(self, growth_df):
        result = get_top_performers(growth_df)
        expected_keys = {"top_products", "top_sellers", "top_states"}
        assert set(result.keys()) == expected_keys

    def test_top_products_list(self, growth_df):
        result = get_top_performers(growth_df)
        assert isinstance(result["top_products"], list)
        assert len(result["top_products"]) > 0

    def test_top_sellers_list(self, growth_df):
        result = get_top_performers(growth_df)
        assert isinstance(result["top_sellers"], list)
        assert len(result["top_sellers"]) > 0

    def test_top_states_list(self, growth_df):
        result = get_top_performers(growth_df)
        assert isinstance(result["top_states"], list)
        assert len(result["top_states"]) > 0

    def test_n_limit(self, growth_df):
        result = get_top_performers(growth_df, n=3)
        assert len(result["top_products"]) == 3
        assert len(result["top_sellers"]) == 3
        assert len(result["top_states"]) == 3

    def test_top_products_columns(self, growth_df):
        result = get_top_performers(growth_df)
        if result["top_products"]:
            product = result["top_products"][0]
            assert "product_id" in product
            assert "category" in product
            assert "revenue" in product
            assert "order_count" in product

    def test_top_sellers_columns(self, growth_df):
        result = get_top_performers(growth_df)
        if result["top_sellers"]:
            seller = result["top_sellers"][0]
            assert "seller_id" in seller
            assert "seller_state" in seller
            assert "revenue" in seller
            assert "order_count" in seller
            assert "avg_delivery_time" in seller

    def test_top_states_columns(self, growth_df):
        result = get_top_performers(growth_df)
        if result["top_states"]:
            state = result["top_states"][0]
            assert "uf" in state
            assert "revenue" in state
            assert "order_count" in state
            assert "pct_of_total" in state


# ---------------------------------------------------------------------------
# format_for_presentation
# ---------------------------------------------------------------------------

class TestFormatForPresentation:
    def test_returns_string(self, growth_df):
        summary = generate_executive_summary(growth_df)
        result = format_for_presentation(summary)
        assert isinstance(result, str)

    def test_contains_revenue_section(self, growth_df):
        summary = generate_executive_summary(growth_df)
        result = format_for_presentation(summary)
        assert "RECEITA E VOLUMES" in result
        assert "R$" in result

    def test_contains_monthly_section(self, growth_df):
        summary = generate_executive_summary(growth_df)
        result = format_for_presentation(summary)
        assert "DESEMPENHO MENSAL" in result

    def test_contains_growth_section(self, growth_df):
        summary = generate_executive_summary(growth_df)
        result = format_for_presentation(summary)
        assert "CRESCIMENTO" in result or "CRES" in result

    def test_contains_top_sources(self, growth_df):
        summary = generate_executive_summary(growth_df)
        result = format_for_presentation(summary)
        assert "PRINCIPAIS FONTES" in result or "CATEGORIA" in result

    def test_no_technical_jargon(self, growth_df):
        summary = generate_executive_summary(growth_df)
        result = format_for_presentation(summary)
        # Should not contain technical terms
        technical_terms = ["DataFram", "parquet", "join", "merge", "groupby"]
        for term in technical_terms:
            assert term not in result, f"Technical term found: {term}"

    def test_format_with_negative_growth(self, negative_growth_df):
        summary = generate_executive_summary(negative_growth_df)
        result = format_for_presentation(summary)
        assert "redução" in result or "negativo" in result

    def test_format_readable(self, growth_df):
        summary = generate_executive_summary(growth_df)
        result = format_for_presentation(summary)
        # Should have multiple lines
        lines = result.split("\n")
        assert len(lines) > 5
