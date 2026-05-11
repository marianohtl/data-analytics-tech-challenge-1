"""
Testes unitários para o módulo de oportunidades e recomendação.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fase_1.analysis.opportunities import (
    category_performance_matrix,
    cross_sell_opportunities,
    freight_optimization_routes,
    load_opportunities_data,
    pricing_strategy_by_category,
    pricing_strategy_by_state,
    seller_prioritization,
    seller_tiers,
    state_opportunity_score,
)


# ---------------------------------------------------------------------------
# Fixtures — synthetic data matching opportunities parquet schema
# ---------------------------------------------------------------------------

@pytest.fixture
def opportunity_df():
    """DataFrame sintético com dados variados para testes."""
    return pd.DataFrame({
        "order_id": [
            "ord-001", "ord-002", "ord-003", "ord-004", "ord-005",
            "ord-006", "ord-007", "ord-008", "ord-009", "ord-010",
            "ord-011", "ord-012", "ord-013", "ord-014", "ord-015",
            "ord-016", "ord-017", "ord-018", "ord-019", "ord-020",
            "ord-021", "ord-022", "ord-023", "ord-024", "ord-025",
        ],
        "customer_state": [
            "SP", "RJ", "SP", "MG", "RS",
            "SP", "RJ", "PR", "SP", "MG",
            "RS", "RJ", "SP", "MG", "PR",
            "SP", "RJ", "MG", "RS", "SP",
            "RJ", "SP", "MG", "PR", "RS",
        ],
        "seller_id": [
            "seller-1", "seller-2", "seller-1", "seller-3", "seller-4",
            "seller-1", "seller-2", "seller-1", "seller-3", "seller-3",
            "seller-4", "seller-2", "seller-1", "seller-3", "seller-1",
            "seller-1", "seller-2", "seller-3", "seller-4", "seller-1",
            "seller-2", "seller-1", "seller-3", "seller-1", "seller-4",
        ],
        "seller_state": [
            "SP", "RJ", "SP", "MG", "RS",
            "SP", "RJ", "SP", "SP", "MG",
            "RS", "RJ", "SP", "MG", "SP",
            "SP", "RJ", "MG", "RS", "SP",
            "RJ", "SP", "MG", "SP", "RS",
        ],
        "product_id": [
            "prod-001", "prod-002", "prod-001", "prod-003", "prod-004",
            "prod-005", "prod-002", "prod-001", "prod-003", "prod-006",
            "prod-004", "prod-002", "prod-001", "prod-003", "prod-005",
            "prod-001", "prod-002", "prod-003", "prod-004", "prod-001",
            "prod-002", "prod-001", "prod-003", "prod-005", "prod-004",
        ],
        "product_category_name_pt": [
            "eletronicos", "moveis", "eletronicos", "livros", "esporte_e_lazer",
            "beleza", "moveis", "eletronicos", "livros", "livros",
            "esporte_e_lazer", "moveis", "eletronicos", "livros", "beleza",
            "eletronicos", "moveis", "livros", "esporte_e_lazer", "eletronicos",
            "moveis", "eletronicos", "livros", "beleza", "esporte_e_lazer",
        ],
        "product_category_name_en": [
            "electronics", "furniture", "electronics", "books", "sport_and_leisure",
            "beauty", "furniture", "electronics", "books", "books",
            "sport_and_leisure", "furniture", "electronics", "books", "beauty",
            "electronics", "furniture", "books", "sport_and_leisure", "electronics",
            "furniture", "electronics", "books", "beauty", "sport_and_leisure",
        ],
        "order_purchase_timestamp": pd.to_datetime([
            "2024-01-10", "2024-01-15", "2024-02-10", "2024-02-20", "2024-03-05",
            "2024-03-15", "2024-03-20", "2024-04-01", "2024-04-10", "2024-04-20",
            "2024-01-25", "2024-02-15", "2024-03-10", "2024-04-05", "2024-01-30",
            "2024-02-20", "2024-03-25", "2024-04-15", "2024-05-01", "2024-05-10",
            "2024-05-15", "2024-05-20", "2024-06-01", "2024-06-05", "2024-06-10",
        ]),
        "order_status": ["delivered"] * 25,
        "price": [
            100.0, 200.0, 150.0, 300.0, 50.0,
            120.0, 180.0, 250.0, 90.0, 270.0,
            60.0, 210.0, 130.0, 280.0, 140.0,
            110.0, 190.0, 260.0, 55.0, 105.0,
            220.0, 145.0, 290.0, 135.0, 65.0,
        ],
        "freight_value": [
            10.0, 20.0, 15.0, 30.0, 5.0,
            12.0, 18.0, 25.0, 9.0, 27.0,
            6.0, 21.0, 13.0, 28.0, 14.0,
            11.0, 19.0, 26.0, 5.5, 10.5,
            22.0, 14.5, 29.0, 13.5, 6.5,
        ],
        "total_revenue": [
            110.0, 220.0, 165.0, 330.0, 55.0,
            132.0, 198.0, 275.0, 99.0, 297.0,
            66.0, 231.0, 143.0, 308.0, 154.0,
            121.0, 209.0, 286.0, 60.5, 115.5,
            242.0, 159.5, 319.0, 148.5, 71.5,
        ],
        "review_score": [
            5, 4, 3, 2, 5,
            4, 3, 5, 2, 4,
            5, 3, 4, 2, 3,
            5, 4, 3, 5, 4,
            3, 5, 2, 4, 5,
        ],
        "is_delayed": [
            False, False, True, True, False,
            True, False, False, True, False,
            False, True, False, True, False,
            False, False, True, False, False,
            True, False, True, False, False,
        ],
        "seller_avg_delivery_time": [
            5.0, 8.0, 5.0, 10.0, 12.0,
            5.0, 8.0, 5.0, 10.0, 10.0,
            12.0, 8.0, 5.0, 10.0, 5.0,
            5.0, 8.0, 10.0, 12.0, 5.0,
            8.0, 5.0, 10.0, 5.0, 12.0,
        ],
        "seller_avg_review_score": [
            4.2, 3.5, 4.2, 2.8, 4.5,
            4.2, 3.5, 4.2, 2.8, 2.8,
            4.5, 3.5, 4.2, 2.8, 4.2,
            4.2, 3.5, 2.8, 4.5, 4.2,
            3.5, 4.2, 2.8, 4.2, 4.5,
        ],
        "seller_order_count": [
            10, 8, 10, 5, 4,
            10, 8, 10, 5, 5,
            4, 8, 10, 5, 10,
            10, 8, 5, 4, 10,
            8, 10, 5, 10, 4,
        ],
        "category_avg_revenue": [
            180.0, 200.0, 180.0, 280.0, 70.0,
            150.0, 200.0, 180.0, 280.0, 280.0,
            70.0, 200.0, 180.0, 280.0, 150.0,
            180.0, 200.0, 280.0, 70.0, 180.0,
            200.0, 180.0, 280.0, 150.0, 70.0,
        ],
        "state_avg_delay_rate": [
            0.3, 0.5, 0.3, 0.6, 0.1,
            0.3, 0.5, 0.3, 0.3, 0.6,
            0.1, 0.5, 0.3, 0.6, 0.3,
            0.3, 0.5, 0.6, 0.1, 0.3,
            0.5, 0.3, 0.6, 0.3, 0.1,
        ],
    })


@pytest.fixture
def empty_df():
    """DataFrame vazio com as colunas corretas."""
    return pd.DataFrame({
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


# ---------------------------------------------------------------------------
# load_opportunities_data
# ---------------------------------------------------------------------------

class TestLoadOpportunitiesData:
    def test_load_existing_file(self, tmp_path):
        """Carrega parquet existente sem erro."""
        df = pd.DataFrame({"order_id": ["a"], "total_revenue": [10.0]})
        parquet_path = tmp_path / "opportunities.parquet"
        df.to_parquet(parquet_path, engine="pyarrow")

        result = load_opportunities_data(processed_dir=str(tmp_path))
        assert len(result) == 1
        assert "order_id" in result.columns

    def test_missing_file_raises(self, tmp_path):
        """Arquivo inexistente levanta FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_opportunities_data(processed_dir=str(tmp_path))


# ---------------------------------------------------------------------------
# freight_optimization_routes
# ---------------------------------------------------------------------------

class TestFreightOptimizationRoutes:
    def test_returns_correct_columns(self, opportunity_df):
        result = freight_optimization_routes(opportunity_df)
        expected_cols = {"route", "order_count", "avg_freight_value",
                         "avg_delivery_time_days", "delay_rate_pct", "total_revenue"}
        assert set(result.columns) == expected_cols

    def test_route_format(self, opportunity_df):
        result = freight_optimization_routes(opportunity_df)
        for route in result["route"]:
            assert " \u2192 " in route

    def test_sorted_by_delay_rate_desc(self, opportunity_df):
        result = freight_optimization_routes(opportunity_df)
        delay_rates = result["delay_rate_pct"].tolist()
        assert delay_rates == sorted(delay_rates, reverse=True)

    def test_aggregation_correct(self, opportunity_df):
        result = freight_optimization_routes(opportunity_df)
        assert len(result) > 0
        assert result["order_count"].sum() == 25

    def test_empty_dataframe(self, empty_df):
        result = freight_optimization_routes(empty_df)
        assert result.empty
        assert set(result.columns) == {"route", "order_count", "avg_freight_value",
                                       "avg_delivery_time_days", "delay_rate_pct",
                                       "total_revenue"}


# ---------------------------------------------------------------------------
# cross_sell_opportunities
# ---------------------------------------------------------------------------

class TestCrossSellOpportunities:
    def test_returns_correct_columns(self, opportunity_df):
        result = cross_sell_opportunities(opportunity_df)
        expected_cols = {"category", "avg_revenue", "avg_order_count",
                         "avg_review_score", "revenue_potential_score"}
        assert set(result.columns) == expected_cols

    def test_sorted_by_potential_score_desc(self, opportunity_df):
        result = cross_sell_opportunities(opportunity_df)
        scores = result["revenue_potential_score"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_score_range(self, opportunity_df):
        result = cross_sell_opportunities(opportunity_df)
        assert all(0 <= s <= 1.01 for s in result["revenue_potential_score"])

    def test_empty_dataframe(self, empty_df):
        result = cross_sell_opportunities(empty_df)
        assert result.empty
        assert set(result.columns) == {"category", "avg_revenue", "avg_order_count",
                                       "avg_review_score", "revenue_potential_score"}


# ---------------------------------------------------------------------------
# pricing_strategy_by_category
# ---------------------------------------------------------------------------

class TestPricingStrategyByCategory:
    def test_returns_correct_columns(self, opportunity_df):
        result = pricing_strategy_by_category(opportunity_df)
        expected_cols = {"category", "avg_price", "avg_freight_pct",
                         "avg_review_score", "avg_delay_rate",
                         "revenue_per_order", "recommended_action"}
        assert set(result.columns) == expected_cols

    def test_recommended_action_values(self, opportunity_df):
        result = pricing_strategy_by_category(opportunity_df)
        valid_actions = {"premium", "volume", "competitive", "review"}
        for action in result["recommended_action"]:
            assert action in valid_actions

    def test_sorted_by_revenue_per_order_desc(self, opportunity_df):
        result = pricing_strategy_by_category(opportunity_df)
        revenues = result["revenue_per_order"].tolist()
        assert revenues == sorted(revenues, reverse=True)

    def test_empty_dataframe(self, empty_df):
        result = pricing_strategy_by_category(empty_df)
        assert result.empty
        assert set(result.columns) == {"category", "avg_price", "avg_freight_pct",
                                       "avg_review_score", "avg_delay_rate",
                                       "revenue_per_order", "recommended_action"}


# ---------------------------------------------------------------------------
# pricing_strategy_by_state
# ---------------------------------------------------------------------------

class TestPricingStrategyByState:
    def test_returns_correct_columns(self, opportunity_df):
        result = pricing_strategy_by_state(opportunity_df)
        expected_cols = {"uf", "avg_price", "avg_freight_pct", "avg_review_score",
                         "avg_delay_rate", "order_count", "recommended_action"}
        assert set(result.columns) == expected_cols

    def test_recommended_action_values(self, opportunity_df):
        result = pricing_strategy_by_state(opportunity_df)
        valid_actions = {"premium", "volume", "competitive", "review"}
        for action in result["recommended_action"]:
            assert action in valid_actions

    def test_sorted_by_order_count_desc(self, opportunity_df):
        result = pricing_strategy_by_state(opportunity_df)
        counts = result["order_count"].tolist()
        assert counts == sorted(counts, reverse=True)

    def test_uf_values(self, opportunity_df):
        result = pricing_strategy_by_state(opportunity_df)
        ufs = set(result["uf"])
        expected_ufs = {"SP", "RJ", "MG", "RS", "PR"}
        assert ufs == expected_ufs

    def test_empty_dataframe(self, empty_df):
        result = pricing_strategy_by_state(empty_df)
        assert result.empty
        assert set(result.columns) == {"uf", "avg_price", "avg_freight_pct",
                                       "avg_review_score", "avg_delay_rate",
                                       "order_count", "recommended_action"}


# ---------------------------------------------------------------------------
# seller_prioritization
# ---------------------------------------------------------------------------

class TestSellerPrioritization:
    def test_returns_correct_columns(self, opportunity_df):
        result = seller_prioritization(opportunity_df)
        expected_cols = {"seller_id", "seller_state", "avg_delivery_time",
                         "avg_review_score", "order_count", "total_revenue",
                         "nps_score", "priority_rank"}
        assert set(result.columns) == expected_cols

    def test_priority_rank_1_based(self, opportunity_df):
        result = seller_prioritization(opportunity_df)
        assert result["priority_rank"].iloc[0] == 1
        assert result["priority_rank"].max() == len(result)

    def test_sorted_by_nps_desc(self, opportunity_df):
        result = seller_prioritization(opportunity_df)
        nps_scores = result["nps_score"].tolist()
        assert nps_scores == sorted(nps_scores, reverse=True)

    def test_nps_range(self, opportunity_df):
        result = seller_prioritization(opportunity_df)
        assert all(-100 <= n <= 100 for n in result["nps_score"])

    def test_empty_dataframe(self, empty_df):
        result = seller_prioritization(empty_df)
        assert result.empty
        assert set(result.columns) == {"seller_id", "seller_state", "avg_delivery_time",
                                       "avg_review_score", "order_count", "total_revenue",
                                       "nps_score", "priority_rank"}


# ---------------------------------------------------------------------------
# seller_tiers
# ---------------------------------------------------------------------------

class TestSellerTiers:
    def test_returns_correct_columns(self, opportunity_df):
        result = seller_tiers(opportunity_df)
        expected_cols = {"seller_id", "seller_state", "total_revenue",
                         "avg_review_score", "avg_delivery_time", "tier"}
        assert set(result.columns) == expected_cols

    def test_tier_values(self, opportunity_df):
        result = seller_tiers(opportunity_df)
        valid_tiers = {"Platinum", "Gold", "Silver", "Bronze"}
        for tier in result["tier"]:
            assert tier in valid_tiers

    def test_sorted_by_revenue_desc(self, opportunity_df):
        result = seller_tiers(opportunity_df)
        revenues = result["total_revenue"].tolist()
        assert revenues == sorted(revenues, reverse=True)

    def test_all_sellers_classified(self, opportunity_df):
        result = seller_tiers(opportunity_df)
        assert len(result) == opportunity_df["seller_id"].nunique()

    def test_empty_dataframe(self, empty_df):
        result = seller_tiers(empty_df)
        assert result.empty
        assert set(result.columns) == {"seller_id", "seller_state", "total_revenue",
                                       "avg_review_score", "avg_delivery_time", "tier"}


# ---------------------------------------------------------------------------
# state_opportunity_score
# ---------------------------------------------------------------------------

class TestStateOpportunityScore:
    def test_returns_correct_columns(self, opportunity_df):
        result = state_opportunity_score(opportunity_df)
        expected_cols = {"uf", "market_size", "avg_delay_rate", "avg_review_score",
                         "freight_efficiency", "opportunity_score"}
        assert set(result.columns) == expected_cols

    def test_sorted_by_opportunity_score_desc(self, opportunity_df):
        result = state_opportunity_score(opportunity_df)
        scores = result["opportunity_score"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_uf_values(self, opportunity_df):
        result = state_opportunity_score(opportunity_df)
        ufs = set(result["uf"])
        expected_ufs = {"SP", "RJ", "MG", "RS", "PR"}
        assert ufs == expected_ufs

    def test_market_size_positive(self, opportunity_df):
        result = state_opportunity_score(opportunity_df)
        assert all(m > 0 for m in result["market_size"])

    def test_empty_dataframe(self, empty_df):
        result = state_opportunity_score(empty_df)
        assert result.empty
        assert set(result.columns) == {"uf", "market_size", "avg_delay_rate",
                                       "avg_review_score", "freight_efficiency",
                                       "opportunity_score"}


# ---------------------------------------------------------------------------
# category_performance_matrix
# ---------------------------------------------------------------------------

class TestCategoryPerformanceMatrix:
    def test_returns_correct_columns(self, opportunity_df):
        result = category_performance_matrix(opportunity_df)
        expected_cols = {"category", "avg_revenue", "avg_delay_rate",
                         "avg_review_score", "market_share_pct", "quadrant"}
        assert set(result.columns) == expected_cols

    def test_quadrant_values(self, opportunity_df):
        result = category_performance_matrix(opportunity_df)
        valid_quadrants = {"Star", "Question", "Cash Cow", "Problem"}
        for q in result["quadrant"]:
            assert q in valid_quadrants

    def test_sorted_by_avg_revenue_desc(self, opportunity_df):
        result = category_performance_matrix(opportunity_df)
        revenues = result["avg_revenue"].tolist()
        assert revenues == sorted(revenues, reverse=True)

    def test_market_share_sum(self, opportunity_df):
        result = category_performance_matrix(opportunity_df)
        # Market shares should sum close to 100%
        total_share = result["market_share_pct"].sum()
        assert 99 <= total_share <= 101

    def test_empty_dataframe(self, empty_df):
        result = category_performance_matrix(empty_df)
        assert result.empty
        assert set(result.columns) == {"category", "avg_revenue", "avg_delay_rate",
                                       "avg_review_score", "market_share_pct",
                                       "quadrant"}
