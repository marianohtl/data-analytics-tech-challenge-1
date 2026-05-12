"""
Testes unitários para o módulo de resumo executivo e top performers.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fase_1.analysis.report import (
    format_for_presentation,
    generate_actionable_recommendations,
    generate_behavior_summary,
    generate_executive_summary,
    generate_kpi_dashboard,
    generate_logistics_summary,
    generate_opportunities_summary,
    generate_satisfaction_summary,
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
        "total_lead_time_days": [10.0, 10.0, 10.0, 10.0, 10.0,
                                  10.0, 10.0, 10.0, 10.0, 10.0],
    })


@pytest.fixture
def logistics_df():
    """DataFrame sintético para testes de logística."""
    return pd.DataFrame({
        "order_id": ["ord-001", "ord-002", "ord-003", "ord-004", "ord-005"],
        "customer_state": ["SP", "RJ", "SP", "MG", "RS"],
        "seller_state": ["SP", "RJ", "SP", "MG", "RS"],
        "order_purchase_timestamp": pd.to_datetime([
            "2024-01-10", "2024-01-15", "2024-02-10", "2024-02-20", "2024-03-05"]),
        "order_approved_at": pd.to_datetime([
            "2024-01-10", "2024-01-15", "2024-02-10", "2024-02-20", "2024-03-05"]),
        "order_delivered_carrier_date": pd.to_datetime([
            "2024-01-11", "2024-01-16", "2024-02-11", "2024-02-21", "2024-03-06"]),
        "order_delivered_customer_date": pd.to_datetime([
            "2024-01-20", "2024-01-25", "2024-02-20", "2024-03-01", "2024-03-15"]),
        "order_estimated_delivery_date": pd.to_datetime([
            "2024-01-22", "2024-01-28", "2024-02-22", "2024-03-03", "2024-03-18"]),
        "order_status": ["delivered"] * 5,
        "price": [100.0, 200.0, 150.0, 300.0, 50.0],
        "freight_value": [10.0, 20.0, 15.0, 30.0, 5.0],
        "review_score": [5, 4, 3, 2, 5],
        "review_comment_message": ["ok"] * 5,
        "review_creation_date": pd.to_datetime([
            "2024-01-21", "2024-01-26", "2024-02-21", "2024-03-02", "2024-03-16"]),
        "days_purchase_to_approved": [0.0] * 5,
        "days_approved_to_shipped": [1.0] * 5,
        "days_shipped_to_delivered": [9.0, 9.0, 9.0, 9.0, 9.0],
        "days_estimated_to_delivered": [-2.0, -3.0, -2.0, -2.0, -3.0],
        "days_order_to_review": [11.0, 11.0, 11.0, 11.0, 11.0],
        "is_delayed": [False, False, False, False, False],
        "total_lead_time_days": [10.0, 10.0, 10.0, 10.0, 10.0],
        "month_key": ["2024-01", "2024-01", "2024-02", "2024-02", "2024-03"],
        "product_category_name_pt": [
            "eletronicos", "moveis", "eletronicos", "livros", "esporte_e_lazer"],
    })


@pytest.fixture
def behavior_df():
    """DataFrame sintético para testes de comportamento."""
    return pd.DataFrame({
        "order_id": ["ord-001", "ord-002", "ord-003"],
        "customer_id": ["c1", "c1", "c2"],
        "customer_unique_id": ["u1", "u1", "u2"],
        "customer_state": ["SP", "SP", "RJ"],
        "order_purchase_timestamp": pd.to_datetime([
            "2024-01-10", "2024-02-10", "2024-01-15"]),
        "month_key": ["2024-01", "2024-02", "2024-01"],
        "payment_sequential": [1, 1, 1],
        "payment_type": ["credit_card", "credit_card", "boleto"],
        "payment_installments": [2, 3, 1],
        "payment_value": [100.0, 200.0, 150.0],
        "customer_order_count": [2, 2, 1],
        "total_spent_per_customer": [300.0, 300.0, 150.0],
    })


@pytest.fixture
def satisfaction_df():
    """DataFrame sintético para testes de satisfação."""
    return pd.DataFrame({
        "order_id": ["ord-001", "ord-002", "ord-003", "ord-004", "ord-005"],
        "customer_state": ["SP", "RJ", "SP", "MG", "RS"],
        "product_category_name_pt": [
            "eletronicos", "moveis", "eletronicos", "livros", "esporte_e_lazer"],
        "product_category_name_en": ["electronics", "furniture", "electronics", "books", "sport"],
        "order_purchase_timestamp": pd.to_datetime([
            "2024-01-10", "2024-01-15", "2024-02-10", "2024-02-20", "2024-03-05"]),
        "review_id": ["r1", "r2", "r3", "r4", "r5"],
        "review_score": [5, 4, 3, 2, 5],
        "review_comment_title": ["Excelente", "Bom", "Regular", "Ruim", "Excelente"],
        "review_comment_message": ["ok"] * 5,
        "review_creation_date": pd.to_datetime([
            "2024-01-20", "2024-01-25", "2024-02-20", "2024-03-01", "2024-03-15"]),
        "price": [100.0, 200.0, 150.0, 300.0, 50.0],
        "freight_value": [10.0, 20.0, 15.0, 30.0, 5.0],
        "days_order_to_review": [10.0, 10.0, 10.0, 10.0, 10.0],
        "is_negative_review": [False, False, False, True, False],
        "is_positive_review": [True, True, False, False, True],
        "month_key": ["2024-01", "2024-01", "2024-02", "2024-02", "2024-03"],
        "is_delayed": [False, False, False, False, False],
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


@pytest.fixture
def opportunity_df():
    """DataFrame sintético para testes de oportunidades."""
    return pd.DataFrame({
        "order_id": [
            "ord-001", "ord-002", "ord-003", "ord-004", "ord-005",
            "ord-006", "ord-007", "ord-008", "ord-009", "ord-010",
            "ord-011", "ord-012", "ord-013", "ord-014", "ord-015",
        ],
        "customer_state": [
            "SP", "RJ", "SP", "MG", "RS",
            "SP", "RJ", "PR", "SP", "MG",
            "RS", "RJ", "SP", "MG", "PR",
        ],
        "seller_id": [
            "seller-1", "seller-2", "seller-1", "seller-3", "seller-4",
            "seller-1", "seller-2", "seller-1", "seller-3", "seller-3",
            "seller-4", "seller-2", "seller-1", "seller-3", "seller-1",
        ],
        "seller_state": [
            "SP", "RJ", "SP", "MG", "RS",
            "SP", "RJ", "SP", "SP", "MG",
            "RS", "RJ", "SP", "MG", "SP",
        ],
        "product_id": [
            "prod-001", "prod-002", "prod-001", "prod-003", "prod-004",
            "prod-005", "prod-002", "prod-001", "prod-003", "prod-006",
            "prod-004", "prod-002", "prod-001", "prod-003", "prod-005",
        ],
        "product_category_name_pt": [
            "eletronicos", "moveis", "eletronicos", "livros", "esporte_e_lazer",
            "beleza", "moveis", "eletronicos", "livros", "livros",
            "esporte_e_lazer", "moveis", "eletronicos", "livros", "beleza",
        ],
        "product_category_name_en": [
            "electronics", "furniture", "electronics", "books", "sport_and_leisure",
            "beauty", "furniture", "electronics", "books", "books",
            "sport_and_leisure", "furniture", "electronics", "books", "beauty",
        ],
        "order_purchase_timestamp": pd.to_datetime([
            "2024-01-10", "2024-01-15", "2024-02-10", "2024-02-20", "2024-03-05",
            "2024-03-15", "2024-03-20", "2024-04-01", "2024-04-10", "2024-04-20",
            "2024-01-25", "2024-02-15", "2024-03-10", "2024-04-05", "2024-01-30",
        ]),
        "order_status": ["delivered"] * 15,
        "price": [
            100.0, 200.0, 150.0, 300.0, 50.0,
            120.0, 180.0, 250.0, 90.0, 270.0,
            60.0, 210.0, 130.0, 280.0, 140.0,
        ],
        "freight_value": [
            10.0, 20.0, 15.0, 30.0, 5.0,
            12.0, 18.0, 25.0, 9.0, 27.0,
            6.0, 21.0, 13.0, 28.0, 14.0,
        ],
        "total_revenue": [
            110.0, 220.0, 165.0, 330.0, 55.0,
            132.0, 198.0, 275.0, 99.0, 297.0,
            66.0, 231.0, 143.0, 308.0, 154.0,
        ],
        "review_score": [
            5, 4, 3, 2, 5,
            4, 3, 5, 2, 4,
            5, 3, 4, 2, 3,
        ],
        "is_delayed": [
            False, False, True, True, False,
            True, False, False, True, False,
            False, True, False, True, False,
        ],
        "seller_avg_delivery_time": [
            5.0, 8.0, 5.0, 10.0, 12.0,
            5.0, 8.0, 5.0, 10.0, 10.0,
            12.0, 8.0, 5.0, 10.0, 5.0,
        ],
        "seller_avg_review_score": [
            4.2, 3.5, 4.2, 2.8, 4.5,
            4.2, 3.5, 4.2, 2.8, 2.8,
            4.5, 3.5, 4.2, 2.8, 4.2,
        ],
        "seller_order_count": [
            10, 8, 10, 5, 4,
            10, 8, 10, 5, 5,
            4, 8, 10, 5, 10,
        ],
        "category_avg_revenue": [
            180.0, 200.0, 180.0, 280.0, 70.0,
            150.0, 200.0, 180.0, 280.0, 280.0,
            70.0, 200.0, 180.0, 280.0, 150.0,
        ],
        "state_avg_delay_rate": [
            0.3, 0.5, 0.3, 0.6, 0.1,
            0.3, 0.5, 0.3, 0.3, 0.6,
            0.1, 0.5, 0.3, 0.6, 0.3,
        ],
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
        expected = sum(growth_df["total_revenue"])
        assert result["total_revenue"] == pytest.approx(expected)

    def test_avg_ticket_overall(self, growth_df):
        result = generate_executive_summary(growth_df)
        expected = growth_df["total_revenue"].mean()
        assert result["avg_ticket_overall"] == pytest.approx(expected, abs=0.01)

    def test_best_month(self, growth_df):
        result = generate_executive_summary(growth_df)
        assert result["best_month"] == "2024-04"

    def test_worst_month(self, growth_df):
        result = generate_executive_summary(growth_df)
        assert result["worst_month"] == "2024-01"

    def test_top_category(self, growth_df):
        result = generate_executive_summary(growth_df)
        assert result["top_category"] == "livros"

    def test_top_state(self, growth_df):
        result = generate_executive_summary(growth_df)
        assert result["top_state"] == "MG"

    def test_revenue_growth_mom(self, growth_df):
        result = generate_executive_summary(growth_df)
        assert result["revenue_growth_mom"] is not None
        assert result["revenue_growth_mom"] > 0

    def test_negative_growth(self, negative_growth_df):
        result = generate_executive_summary(negative_growth_df)
        assert result["revenue_growth_mom"] == pytest.approx(-80.0)

    def test_single_month_no_growth(self, single_month_df):
        result = generate_executive_summary(single_month_df)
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
            assert "total_revenue" in seller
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
# generate_logistics_summary
# ---------------------------------------------------------------------------

class TestGenerateLogisticsSummary:
    def test_returns_dict(self, logistics_df):
        result = generate_logistics_summary(logistics_df)
        assert isinstance(result, dict)

    def test_required_keys(self, logistics_df):
        result = generate_logistics_summary(logistics_df)
        required_keys = {
            "avg_total_lead_time_days", "delay_rate_pct",
            "best_state", "worst_state", "top_delay_category",
            "avg_review_score_delayed", "avg_review_score_on_time",
        }
        assert required_keys.issubset(result.keys())

    def test_avg_lead_time(self, logistics_df):
        result = generate_logistics_summary(logistics_df)
        assert result["avg_total_lead_time_days"] == 10.0

    def test_delay_rate_zero(self, logistics_df):
        result = generate_logistics_summary(logistics_df)
        assert result["delay_rate_pct"] == 0.0

    def test_best_state_exists(self, logistics_df):
        result = generate_logistics_summary(logistics_df)
        assert result["best_state"] is not None

    def test_worst_state_exists(self, logistics_df):
        result = generate_logistics_summary(logistics_df)
        assert result["worst_state"] is not None

    def test_review_scores_computed(self, logistics_df):
        result = generate_logistics_summary(logistics_df)
        assert result["avg_review_score_delayed"] is not None
        assert result["avg_review_score_on_time"] is not None

    def test_all_on_time(self, logistics_df):
        """Todos adiantados: delay_rate deve ser 0."""
        result = generate_logistics_summary(logistics_df)
        assert result["delay_rate_pct"] == 0.0


# ---------------------------------------------------------------------------
# generate_behavior_summary
# ---------------------------------------------------------------------------

class TestGenerateBehaviorSummary:
    def test_returns_dict(self, behavior_df):
        result = generate_behavior_summary(behavior_df)
        assert isinstance(result, dict)

    def test_required_keys(self, behavior_df):
        result = generate_behavior_summary(behavior_df)
        required_keys = {
            "payment_methods", "rfm_distribution",
            "repeat_purchase_rate", "avg_customer_lifetime_value",
        }
        assert required_keys.issubset(result.keys())

    def test_payment_methods_list(self, behavior_df):
        result = generate_behavior_summary(behavior_df)
        assert isinstance(result["payment_methods"], list)
        assert len(result["payment_methods"]) > 0

    def test_rfm_distribution_dict(self, behavior_df):
        result = generate_behavior_summary(behavior_df)
        assert isinstance(result["rfm_distribution"], dict)
        assert len(result["rfm_distribution"]) > 0

    def test_repeat_rate_numeric(self, behavior_df):
        result = generate_behavior_summary(behavior_df)
        assert isinstance(result["repeat_purchase_rate"], (int, float))

    def test_clv_numeric(self, behavior_df):
        result = generate_behavior_summary(behavior_df)
        assert isinstance(result["avg_customer_lifetime_value"], (int, float))

    def test_payment_methods_sorted_by_volume(self, behavior_df):
        result = generate_behavior_summary(behavior_df)
        methods = result["payment_methods"]
        if len(methods) > 1:
            counts = [m["order_count"] for m in methods]
            assert counts == sorted(counts, reverse=True)


# ---------------------------------------------------------------------------
# generate_satisfaction_summary
# ---------------------------------------------------------------------------

class TestGenerateSatisfactionSummary:
    def test_returns_dict(self, satisfaction_df):
        result = generate_satisfaction_summary(satisfaction_df)
        assert isinstance(result, dict)

    def test_required_keys(self, satisfaction_df):
        result = generate_satisfaction_summary(satisfaction_df)
        required_keys = {
            "avg_review_score", "nps_approx",
            "top_category_satisfaction", "worst_category_satisfaction",
            "negative_review_rate", "churn_risk_states",
        }
        assert required_keys.issubset(result.keys())

    def test_avg_score_range(self, satisfaction_df):
        result = generate_satisfaction_summary(satisfaction_df)
        assert 1.0 <= result["avg_review_score"] <= 5.0

    def test_nps_range(self, satisfaction_df):
        result = generate_satisfaction_summary(satisfaction_df)
        assert -100 <= result["nps_approx"] <= 100

    def test_top_category_exists(self, satisfaction_df):
        result = generate_satisfaction_summary(satisfaction_df)
        assert result["top_category_satisfaction"] is not None

    def test_worst_category_exists(self, satisfaction_df):
        result = generate_satisfaction_summary(satisfaction_df)
        assert result["worst_category_satisfaction"] is not None

    def test_negative_rate_range(self, satisfaction_df):
        result = generate_satisfaction_summary(satisfaction_df)
        assert 0 <= result["negative_review_rate"] <= 100

    def test_churn_risk_states_list(self, satisfaction_df):
        result = generate_satisfaction_summary(satisfaction_df)
        assert isinstance(result["churn_risk_states"], list)
        assert len(result["churn_risk_states"]) <= 3

    def test_nps_with_extreme_scores(self):
        """NPS com todas notas 5 = 100, todas notas 1 = -100."""
        df = pd.DataFrame({
            "order_id": ["a", "b"],
            "customer_state": ["SP", "RJ"],
            "product_category_name_pt": ["cat1", "cat2"],
            "product_category_name_en": ["cat1", "cat2"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "review_id": ["r1", "r2"],
            "review_score": [5, 5],
            "review_comment_title": ["ok", "ok"],
            "review_comment_message": ["ok", "ok"],
            "review_creation_date": pd.to_datetime(["2024-01-03", "2024-01-04"]),
            "price": [100.0, 200.0],
            "freight_value": [10.0, 20.0],
            "days_order_to_review": [2.0, 2.0],
            "is_negative_review": [False, False],
            "is_positive_review": [True, True],
            "month_key": ["2024-01", "2024-01"],
            "is_delayed": [False, False],
        })
        result = generate_satisfaction_summary(df)
        assert result["nps_approx"] == 100.0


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
        lines = result.split("\n")
        assert len(lines) > 5

    def test_contains_logistics_section(self, growth_df, logistics_df):
        summary = generate_executive_summary(growth_df)
        logistics = generate_logistics_summary(logistics_df)
        combined = {**summary, **logistics}
        result = format_for_presentation(combined)
        assert "DESEMPENHO LOGÍSTICO" in result

    def test_contains_behavior_section(self, growth_df, behavior_df):
        summary = generate_executive_summary(growth_df)
        behavior = generate_behavior_summary(behavior_df)
        combined = {**summary, **behavior}
        result = format_for_presentation(combined)
        assert "COMPORTAMENTO DO CLIENTE" in result

    def test_contains_satisfaction_section(self, satisfaction_df):
        summary = generate_satisfaction_summary(satisfaction_df)
        result = format_for_presentation(summary)
        assert "SATISFAÇÃO DO CLIENTE" in result

    def test_four_sections_combined(self, growth_df, logistics_df, behavior_df, satisfaction_df):
        """Formato completo com 4 seções."""
        summary = generate_executive_summary(growth_df)
        logistics = generate_logistics_summary(logistics_df)
        behavior = generate_behavior_summary(behavior_df)
        satisfaction = generate_satisfaction_summary(satisfaction_df)

        combined = {**summary, **logistics, **behavior, **satisfaction}
        result = format_for_presentation(combined)

        assert "RECEITA E VOLUMES" in result
        assert "DESEMPENHO LOGÍSTICO" in result
        assert "COMPORTAMENTO DO CLIENTE" in result
        assert "SATISFAÇÃO DO CLIENTE" in result

    def test_format_with_minimum_data(self):
        """Dados mínimos: apenas receita."""
        summary = {"total_revenue": 1000.0, "total_orders": 10}
        result = format_for_presentation(summary)
        assert isinstance(result, str)
        assert "RECEITA E VOLUMES" in result

    def test_format_with_extreme_scores(self, satisfaction_df):
        """Scores extremos: NPS 100."""
        summary = generate_satisfaction_summary(satisfaction_df)
        summary["avg_review_score"] = 5.0
        summary["nps_approx"] = 100.0
        result = format_for_presentation(summary)
        assert "SATISFAÇÃO DO CLIENTE" in result

    def test_opportunities_section(self, opportunity_df):
        """Seção de oportunidades aparece no formato."""
        opp_summary = generate_opportunities_summary(opportunity_df)
        result = format_for_presentation(opp_summary)
        assert "OPORTUNIDADES E RECOMENDAÇÕES" in result

    def test_opportunities_section_combined(self, growth_df, logistics_df, behavior_df, satisfaction_df, opportunity_df):
        """Formato completo com 5 seções."""
        summary = generate_executive_summary(growth_df)
        logistics = generate_logistics_summary(logistics_df)
        behavior = generate_behavior_summary(behavior_df)
        satisfaction = generate_satisfaction_summary(satisfaction_df)
        opportunities = generate_opportunities_summary(opportunity_df)

        combined = {**summary, **logistics, **behavior, **satisfaction, **opportunities}
        result = format_for_presentation(combined)

        assert "RECEITA E VOLUMES" in result
        assert "DESEMPENHO LOGÍSTICO" in result
        assert "COMPORTAMENTO DO CLIENTE" in result
        assert "SATISFAÇÃO DO CLIENTE" in result
        assert "OPORTUNIDADES E RECOMENDAÇÕES" in result


# ---------------------------------------------------------------------------
# generate_opportunities_summary
# ---------------------------------------------------------------------------

class TestGenerateOpportunitiesSummary:
    def test_returns_dict(self, opportunity_df):
        result = generate_opportunities_summary(opportunity_df)
        assert isinstance(result, dict)

    def test_required_keys(self, opportunity_df):
        result = generate_opportunities_summary(opportunity_df)
        required_keys = {
            "top_opportunity_routes", "top_opportunity_sellers",
            "category_quadrant_distribution", "avg_freight_optimization_potential",
            "high_potential_states", "pricing_recommendations",
        }
        assert required_keys.issubset(result.keys())

    def test_top_opportunity_routes_list(self, opportunity_df):
        result = generate_opportunities_summary(opportunity_df)
        assert isinstance(result["top_opportunity_routes"], list)
        assert len(result["top_opportunity_routes"]) <= 5

    def test_top_opportunity_routes_has_keys(self, opportunity_df):
        result = generate_opportunities_summary(opportunity_df)
        if result["top_opportunity_routes"]:
            route = result["top_opportunity_routes"][0]
            assert "route" in route
            assert "delay_rate_pct" in route
            assert "total_revenue" in route

    def test_top_opportunity_sellers_list(self, opportunity_df):
        result = generate_opportunities_summary(opportunity_df)
        assert isinstance(result["top_opportunity_sellers"], list)
        assert len(result["top_opportunity_sellers"]) <= 5

    def test_top_opportunity_sellers_has_keys(self, opportunity_df):
        result = generate_opportunities_summary(opportunity_df)
        if result["top_opportunity_sellers"]:
            seller = result["top_opportunity_sellers"][0]
            assert "seller_id" in seller
            assert "nps_score" in seller
            assert "total_revenue" in seller
            assert "order_count" in seller

    def test_category_quadrant_distribution_dict(self, opportunity_df):
        result = generate_opportunities_summary(opportunity_df)
        assert isinstance(result["category_quadrant_distribution"], dict)
        assert len(result["category_quadrant_distribution"]) > 0

    def test_quadrant_values(self, opportunity_df):
        result = generate_opportunities_summary(opportunity_df)
        valid_quadrants = {"Star", "Question", "Cash Cow", "Problem"}
        for q in result["category_quadrant_distribution"]:
            assert q in valid_quadrants

    def test_avg_freight_optimization_potential_numeric(self, opportunity_df):
        result = generate_opportunities_summary(opportunity_df)
        assert result["avg_freight_optimization_potential"] is not None
        assert isinstance(result["avg_freight_optimization_potential"], (int, float))

    def test_high_potential_states_list(self, opportunity_df):
        result = generate_opportunities_summary(opportunity_df)
        assert isinstance(result["high_potential_states"], list)
        assert len(result["high_potential_states"]) <= 3

    def test_high_potential_states_has_keys(self, opportunity_df):
        result = generate_opportunities_summary(opportunity_df)
        if result["high_potential_states"]:
            state = result["high_potential_states"][0]
            assert "uf" in state
            assert "opportunity_score" in state

    def test_pricing_recommendations_dict(self, opportunity_df):
        result = generate_opportunities_summary(opportunity_df)
        assert isinstance(result["pricing_recommendations"], dict)
        assert len(result["pricing_recommendations"]) > 0

    def test_pricing_action_values(self, opportunity_df):
        result = generate_opportunities_summary(opportunity_df)
        valid_actions = {"premium", "volume", "competitive", "review"}
        for action in result["pricing_recommendations"]:
            assert action in valid_actions

    def test_empty_dataframe(self):
        df = pd.DataFrame({
            "order_id": pd.Series(dtype="str"),
            "customer_state": pd.Series(dtype="str"),
            "seller_id": pd.Series(dtype="str"),
            "seller_state": pd.Series(dtype="str"),
            "product_id": pd.Series(dtype="str"),
            "product_category_name_pt": pd.Series(dtype="str"),
            "product_category_name_en": pd.Series(dtype="str"),
            "order_purchase_timestamp": pd.Series(dtype="datetime64[ms]"),
            "order_status": pd.Series(dtype="str"),
            "price": pd.Series(dtype="float32"),
            "freight_value": pd.Series(dtype="float32"),
            "total_revenue": pd.Series(dtype="float32"),
            "review_score": pd.Series(dtype="int32"),
            "is_delayed": pd.Series(dtype="bool"),
            "seller_avg_delivery_time": pd.Series(dtype="float32"),
            "seller_avg_review_score": pd.Series(dtype="float32"),
            "seller_order_count": pd.Series(dtype="int32"),
            "category_avg_revenue": pd.Series(dtype="float32"),
            "state_avg_delay_rate": pd.Series(dtype="float32"),
        })
        result = generate_opportunities_summary(df)
        assert isinstance(result, dict)
        assert result["top_opportunity_routes"] == []
        assert result["top_opportunity_sellers"] == []
        assert result["category_quadrant_distribution"] == {}
        assert result["pricing_recommendations"] == {}


# ---------------------------------------------------------------------------
# generate_actionable_recommendations
# ---------------------------------------------------------------------------

class TestGenerateActionableRecommendations:
    def test_returns_six_recommendations(self):
        opp_summary = {
            "top_opportunity_routes": [{"route": "CE → AM", "delay_rate_pct": 24.9, "total_revenue": 500000}],
            "high_potential_states": [{"uf": "AL"}, {"uf": "SE"}, {"uf": "PI"}],
            "seller_tier_distribution": {"Platinum": 41.7, "Gold": 44.2, "Silver": 6.1, "Bronze": 7.9},
            "cross_sell_opportunities": [{"category": "Pcs"}, {"category": "Portáteis"}],
        }
        log_summary = {"delay_rate_pct": 7.7}
        beh_summary = {"repeat_purchase_rate": 2.5, "rfm_distribution": {"Champions": 1000}}
        sat_summary = {"nps_approx": 58}

        result = generate_actionable_recommendations(opp_summary, log_summary, beh_summary, sat_summary)
        assert len(result) == 6

    def test_recommendations_have_required_fields(self):
        opp_summary = {
            "top_opportunity_routes": [{"route": "SP → RJ", "delay_rate_pct": 16.6, "total_revenue": 1000000}],
            "high_potential_states": [{"uf": "SP"}],
            "seller_tier_distribution": {"Platinum": 41.7, "Gold": 44.2},
            "cross_sell_opportunities": [{"category": "Test"}],
        }
        log_summary = {}
        beh_summary = {"repeat_purchase_rate": 0.0, "rfm_distribution": {}}
        sat_summary = {}

        result = generate_actionable_recommendations(opp_summary, log_summary, beh_summary, sat_summary)
        for rec in result:
            assert "priority" in rec
            assert "action" in rec
            assert "target_metric" in rec
            assert "estimated_impact" in rec
            assert "rationale" in rec

    def test_recommendations_are_prioritized(self):
        opp_summary = {
            "top_opportunity_routes": [{"route": "A → B", "delay_rate_pct": 20.0, "total_revenue": 100000}],
            "high_potential_states": [{"uf": "X"}],
            "seller_tier_distribution": {"Platinum": 50.0, "Gold": 30.0},
            "cross_sell_opportunities": [{"category": "Cat"}],
        }
        beh_summary = {"repeat_purchase_rate": 1.0, "rfm_distribution": {}}
        log_summary = {}
        sat_summary = {}

        result = generate_actionable_recommendations(opp_summary, log_summary, beh_summary, sat_summary)
        priorities = [rec["priority"] for rec in result]
        assert priorities == sorted(priorities)

    def test_includes_route_recommendation(self):
        opp_summary = {
            "top_opportunity_routes": [{"route": "CE → AM", "delay_rate_pct": 24.9, "total_revenue": 500000}],
            "high_potential_states": [],
            "seller_tier_distribution": {},
            "cross_sell_opportunities": [],
        }
        beh_summary = {"repeat_purchase_rate": 0.0, "rfm_distribution": {}}
        log_summary = {}
        sat_summary = {}

        result = generate_actionable_recommendations(opp_summary, log_summary, beh_summary, sat_summary)
        first_rec = result[0]
        assert "CE → AM" in first_rec["action"]
        assert "logística" in first_rec["action"].lower()


# ---------------------------------------------------------------------------
# generate_kpi_dashboard
# ---------------------------------------------------------------------------

class TestGenerateKpiDashboard:
    def test_returns_non_empty_string(self):
        summary = {"total_revenue": 16570000, "avg_ticket_overall": 140.87, "total_orders": 99441}
        log_summary = {"avg_total_lead_time_days": 12.5, "delay_rate_pct": 7.7}
        sat_summary = {"nps_approx": 58, "negative_review_rate": 16.4,
                       "score_distribution": {"5": 57.3, "4": 19.2, "3": 8.2, "2": 3.2, "1": 11.4}}
        beh_summary = {"payment_methods": [{"payment_type": "credit_card", "pct_of_total": 75.2}]}
        opp_summary = {"seller_tier_distribution": {"Platinum": 41.7, "Gold": 44.2},
                       "delay_by_state": [{"uf": "AL", "delay_rate_pct": 24.9}],
                       "top_opportunity_routes": [{"route": "CE → AM"}]}

        result = generate_kpi_dashboard(summary, log_summary, sat_summary, beh_summary, opp_summary)
        assert len(result) > 100
        assert "DASHBOARD EXECUTIVO" in result

    def test_contains_all_kpis(self):
        summary = {"total_revenue": 16570000, "avg_ticket_overall": 140.87, "total_orders": 99441}
        log_summary = {"avg_total_lead_time_days": 12.5, "delay_rate_pct": 7.7}
        sat_summary = {"nps_approx": 58, "negative_review_rate": 16.4,
                       "score_distribution": {"5": 57.3}}
        beh_summary = {"payment_methods": [{"payment_type": "credit_card", "pct_of_total": 75.2}]}
        opp_summary = {"seller_tier_distribution": {"Platinum": 41.7, "Gold": 44.2},
                       "delay_by_state": [], "top_opportunity_routes": []}

        result = generate_kpi_dashboard(summary, log_summary, sat_summary, beh_summary, opp_summary)
        assert "Receita Total" in result
        assert "Ticket Médio" in result
        assert "NPS" in result
        assert "Lead Time Médio" in result
        assert "Taxa de Atraso" in result
        assert "5 estrelas" in result
        assert "1-2 estrelas" in result
        assert "Cartão de Crédito" in result
        assert "Platinum/Gold" in result
        assert "estados com atraso" in result
        assert "Rotas mais críticas" in result

    def test_status_indicators_present(self):
        summary = {"total_revenue": 16570000, "avg_ticket_overall": 140.87, "total_orders": 99441}
        log_summary = {"avg_total_lead_time_days": 12.5, "delay_rate_pct": 7.7}
        sat_summary = {"nps_approx": 58, "negative_review_rate": 16.4,
                       "score_distribution": {"5": 57.3}}
        beh_summary = {"payment_methods": [{"payment_type": "credit_card", "pct_of_total": 75.2}]}
        opp_summary = {"seller_tier_distribution": {"Platinum": 41.7, "Gold": 44.2},
                       "delay_by_state": [], "top_opportunity_routes": []}

        result = generate_kpi_dashboard(summary, log_summary, sat_summary, beh_summary, opp_summary)
        assert "🟢" in result
        assert "🟠" in result
        assert "🔴" in result

    def test_legend_includes_all_statuses(self):
        summary = {"total_revenue": 16570000, "avg_ticket_overall": 140.87, "total_orders": 99441}
        log_summary = {"avg_total_lead_time_days": 12.5, "delay_rate_pct": 7.7}
        sat_summary = {"nps_approx": 58, "negative_review_rate": 16.4,
                       "score_distribution": {"5": 57.3}}
        beh_summary = {"payment_methods": [{"payment_type": "credit_card", "pct_of_total": 75.2}]}
        opp_summary = {"seller_tier_distribution": {"Platinum": 41.7, "Gold": 44.2},
                       "delay_by_state": [], "top_opportunity_routes": []}

        result = generate_kpi_dashboard(summary, log_summary, sat_summary, beh_summary, opp_summary)
        assert "Legenda" in result
        assert "🟢=Bom" in result
        assert "🟡=Atenção" in result
        assert "🟠=Risco moderado" in result
        assert "🔴=Crítico" in result
