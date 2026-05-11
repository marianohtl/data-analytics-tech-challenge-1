"""
Testes unitários para o módulo de análise de satisfação do cliente.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fase_1.analysis.customer_satisfaction import (
    avg_review_by_category,
    avg_review_by_state,
    churn_risk_by_state,
    load_satisfaction_data,
    negative_review_drivers,
    review_score_distribution,
    satisfaction_trend,
    top_complaints_summary,
)


# ---------------------------------------------------------------------------
# Fixtures — synthetic data matching customer_satisfaction parquet schema
# ---------------------------------------------------------------------------

@pytest.fixture
def satisfaction_df():
    """DataFrame sintético com colunas do customer_satisfaction parquet."""
    return pd.DataFrame({
        "order_id": [
            "ord-001", "ord-002", "ord-003", "ord-004", "ord-005",
            "ord-006", "ord-007", "ord-008", "ord-009", "ord-010",
            "ord-011", "ord-012", "ord-013", "ord-014", "ord-015",
            "ord-016", "ord-017", "ord-018", "ord-019", "ord-020",
        ],
        "customer_state": [
            "SP", "RJ", "SP", "MG", "RS",
            "SP", "RJ", "PR", "SP", "MG",
            "RS", "RJ", "SP", "MG", "PR",
            "SP", "RJ", "MG", "SP", "RJ",
        ],
        "product_category_name_pt": [
            "eletronicos", "moveis", "eletronicos", "livros", "esporte_e_lazer",
            "beleza", "moveis", "eletronicos", "livros", "livros",
            "esporte_e_lazer", "moveis", "eletronicos", "livros", "beleza",
            "eletronicos", "moveis", "livros", "eletronicos", "moveis",
        ],
        "product_category_name_en": [
            "electronics", "furniture", "electronics", "books", "sport_and_leisure",
            "beauty", "furniture", "electronics", "books", "books",
            "sport_and_leisure", "furniture", "electronics", "books", "beauty",
            "electronics", "furniture", "books", "electronics", "furniture",
        ],
        "order_purchase_timestamp": pd.to_datetime([
            "2024-01-10", "2024-01-15", "2024-02-10", "2024-02-20", "2024-03-05",
            "2024-03-15", "2024-03-20", "2024-04-01", "2024-04-10", "2024-04-20",
            "2024-03-10", "2024-04-05", "2024-01-20", "2024-02-25", "2024-04-15",
            "2024-01-25", "2024-03-25", "2024-02-15", "2024-04-25", "2024-03-01",
        ]),
        "review_id": [f"rev-{i:03d}" for i in range(1, 21)],
        "review_score": [5, 4, 3, 2, 5,
                         4, 3, 1, 5, 4,
                         3, 2, 5, 3, 4,
                         2, 1, 4, 5, 3],
        "review_comment_title": [
            "Excelente", "Bom", "Regular", "Ruim", "Excelente",
            "Bom", "Regular", "Péssimo", "Excelente", "Bom",
            "Regular", "Ruim", "Excelente", "Regular", "Bom",
            "Ruim", "Péssimo", "Bom", "Excelente", "Regular",
        ],
        "review_comment_message": ["ok"] * 20,
        "review_creation_date": pd.to_datetime([
            "2024-01-21", "2024-01-26", "2024-02-21", "2024-03-02", "2024-03-16",
            "2024-03-26", "2024-03-31", "2024-04-11", "2024-04-21", "2024-05-02",
            "2024-03-15", "2024-04-16", "2024-01-29", "2024-03-06", "2024-04-21",
            "2024-02-01", "2024-04-02", "2024-02-22", "2024-05-01", "2024-03-12",
        ]),
        "price": [100.0, 200.0, 150.0, 300.0, 50.0,
                  120.0, 180.0, 250.0, 90.0, 270.0,
                  60.0, 210.0, 110.0, 280.0, 190.0,
                  130.0, 170.0, 240.0, 85.0, 220.0],
        "freight_value": [10.0, 20.0, 15.0, 30.0, 5.0,
                          12.0, 18.0, 25.0, 9.0, 27.0,
                          6.0, 21.0, 11.0, 28.0, 19.0,
                          13.0, 17.0, 24.0, 8.5, 22.0],
        "days_order_to_review": [11.0, 11.0, 11.0, 11.0, 11.0,
                                  11.0, 11.0, 10.0, 11.0, 12.0,
                                  5.0, 11.0, 9.0, 9.0, 6.0,
                                  7.0, 32.0, 7.0, 6.0, 11.0],
        "is_negative_review": [False, False, False, True, False,
                                False, False, True, False, False,
                                False, True, False, False, False,
                                True, True, False, False, False],
        "is_positive_review": [True, True, False, False, True,
                                True, False, False, True, True,
                                False, False, True, False, True,
                                False, False, True, True, False],
        "month_key": [
            "2024-01", "2024-01", "2024-02", "2024-02", "2024-03",
            "2024-03", "2024-03", "2024-04", "2024-04", "2024-04",
            "2024-03", "2024-04", "2024-01", "2024-02", "2024-04",
            "2024-01", "2024-03", "2024-02", "2024-04", "2024-03",
        ],
    })


@pytest.fixture
def empty_df():
    """DataFrame vazio com as colunas corretas."""
    return pd.DataFrame({
        "order_id": pd.Series(dtype="str"),
        "customer_state": pd.Series(dtype="str"),
        "product_category_name_pt": pd.Series(dtype="str"),
        "product_category_name_en": pd.Series(dtype="str"),
        "order_purchase_timestamp": pd.Series(dtype="datetime64[ms]"),
        "review_id": pd.Series(dtype="str"),
        "review_score": pd.Series(dtype="int32"),
        "review_comment_title": pd.Series(dtype="str"),
        "review_comment_message": pd.Series(dtype="str"),
        "review_creation_date": pd.Series(dtype="datetime64[ms]"),
        "price": pd.Series(dtype="float32"),
        "freight_value": pd.Series(dtype="float32"),
        "days_order_to_review": pd.Series(dtype="float32"),
        "is_negative_review": pd.Series(dtype="bool"),
        "is_positive_review": pd.Series(dtype="bool"),
        "month_key": pd.Series(dtype="str"),
        "is_delayed": pd.Series(dtype="bool"),
    })


@pytest.fixture
def single_review_df():
    """DataFrame com um único review."""
    return pd.DataFrame({
        "order_id": ["ord-001"],
        "customer_state": ["SP"],
        "product_category_name_pt": ["eletronicos"],
        "product_category_name_en": ["electronics"],
        "order_purchase_timestamp": pd.to_datetime(["2024-01-10"]),
        "review_id": ["rev-001"],
        "review_score": [3],
        "review_comment_title": ["Regular"],
        "review_comment_message": ["ok"],
        "review_creation_date": pd.to_datetime(["2024-01-20"]),
        "price": [100.0],
        "freight_value": [10.0],
        "days_order_to_review": [10.0],
        "is_negative_review": [False],
        "is_positive_review": [False],
        "month_key": ["2024-01"],
        "is_delayed": [False],
    })


@pytest.fixture
def no_negative_df():
    """DataFrame sem reviews negativos."""
    return pd.DataFrame({
        "order_id": ["ord-001", "ord-002", "ord-003"],
        "customer_state": ["SP", "RJ", "SP"],
        "product_category_name_pt": ["eletronicos", "moveis", "eletronicos"],
        "product_category_name_en": ["electronics", "furniture", "electronics"],
        "order_purchase_timestamp": pd.to_datetime(["2024-01-10", "2024-01-15", "2024-02-10"]),
        "review_id": ["rev-001", "rev-002", "rev-003"],
        "review_score": [5, 4, 5],
        "review_comment_title": ["Excelente", "Bom", "Excelente"],
        "review_comment_message": ["ok"] * 3,
        "review_creation_date": pd.to_datetime(["2024-01-20", "2024-01-25", "2024-02-20"]),
        "price": [100.0, 200.0, 150.0],
        "freight_value": [10.0, 20.0, 15.0],
        "days_order_to_review": [10.0, 10.0, 10.0],
        "is_negative_review": [False, False, False],
        "is_positive_review": [True, True, True],
        "month_key": ["2024-01", "2024-01", "2024-02"],
        "is_delayed": [False, False, False],
    })


# ---------------------------------------------------------------------------
# load_satisfaction_data
# ---------------------------------------------------------------------------

class TestLoadSatisfactionData:
    def test_load_existing_file(self, tmp_path):
        """Carrega parquet existente sem erro."""
        df = pd.DataFrame({
            "order_id": ["a"],
            "customer_state": ["SP"],
            "product_category_name_pt": ["eletronicos"],
            "product_category_name_en": ["electronics"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-01"]),
            "review_id": ["r1"],
            "review_score": [5],
            "review_comment_title": ["ok"],
            "review_comment_message": ["ok"],
            "review_creation_date": pd.to_datetime(["2024-01-02"]),
            "price": [100.0],
            "freight_value": [10.0],
            "days_order_to_review": [1.0],
            "is_negative_review": [False],
            "is_positive_review": [True],
            "month_key": ["2024-01"],
            "is_delayed": [False],
        })
        parquet_path = tmp_path / "customer_satisfaction.parquet"
        df.to_parquet(parquet_path, engine="pyarrow")

        result = load_satisfaction_data(processed_dir=str(tmp_path))
        assert len(result) == 1
        assert "order_id" in result.columns

    def test_missing_file_raises(self, tmp_path):
        """Arquivo inexistente levanta FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_satisfaction_data(processed_dir=str(tmp_path))


# ---------------------------------------------------------------------------
# review_score_distribution
# ---------------------------------------------------------------------------

class TestReviewScoreDistribution:
    def test_returns_correct_columns(self, satisfaction_df):
        result = review_score_distribution(satisfaction_df)
        expected_cols = {"score", "count", "pct_of_total"}
        assert set(result.columns) == expected_cols

    def test_percentages_sum_to_100(self, satisfaction_df):
        result = review_score_distribution(satisfaction_df)
        assert result["pct_of_total"].sum() == pytest.approx(100.0, abs=0.1)

    def test_five_scores(self, satisfaction_df):
        result = review_score_distribution(satisfaction_df)
        assert len(result) == 5  # scores 1-5

    def test_sorted_by_score(self, satisfaction_df):
        result = review_score_distribution(satisfaction_df)
        scores = result["score"].tolist()
        assert scores == sorted(scores)

    def test_count_matches(self, satisfaction_df):
        result = review_score_distribution(satisfaction_df)
        total = result["count"].sum()
        assert total == len(satisfaction_df)

    def test_empty_dataframe(self, empty_df):
        result = review_score_distribution(empty_df)
        assert result.empty
        assert set(result.columns) == {"score", "count", "pct_of_total"}


# ---------------------------------------------------------------------------
# avg_review_by_category
# ---------------------------------------------------------------------------

class TestAvgReviewByCategory:
    def test_returns_correct_columns(self, satisfaction_df):
        result = avg_review_by_category(satisfaction_df)
        expected_cols = {"category", "avg_score", "review_count"}
        assert set(result.columns) == expected_cols

    def test_sorted_by_avg_score_desc(self, satisfaction_df):
        result = avg_review_by_category(satisfaction_df)
        scores = result["avg_score"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_categories_present(self, satisfaction_df):
        result = avg_review_by_category(satisfaction_df)
        categories = set(result["category"].tolist())
        expected = {"eletronicos", "moveis", "livros", "esporte_e_lazer", "beleza"}
        assert expected.issubset(categories)

    def test_review_count_matches(self, satisfaction_df):
        result = avg_review_by_category(satisfaction_df)
        total = result["review_count"].sum()
        assert total == len(satisfaction_df)

    def test_empty_dataframe(self, empty_df):
        result = avg_review_by_category(empty_df)
        assert result.empty
        assert set(result.columns) == {"category", "avg_score", "review_count"}


# ---------------------------------------------------------------------------
# avg_review_by_state
# ---------------------------------------------------------------------------

class TestAvgReviewByState:
    def test_returns_correct_columns(self, satisfaction_df):
        result = avg_review_by_state(satisfaction_df)
        expected_cols = {"uf", "avg_score", "review_count"}
        assert set(result.columns) == expected_cols

    def test_sorted_by_avg_score_desc(self, satisfaction_df):
        result = avg_review_by_state(satisfaction_df)
        scores = result["avg_score"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_states_present(self, satisfaction_df):
        result = avg_review_by_state(satisfaction_df)
        states = set(result["uf"].tolist())
        expected = {"SP", "RJ", "MG", "RS", "PR"}
        assert expected.issubset(states)

    def test_empty_dataframe(self, empty_df):
        result = avg_review_by_state(empty_df)
        assert result.empty
        assert set(result.columns) == {"uf", "avg_score", "review_count"}


# ---------------------------------------------------------------------------
# negative_review_drivers
# ---------------------------------------------------------------------------

class TestNegativeReviewDrivers:
    def test_returns_correct_columns(self, satisfaction_df):
        result = negative_review_drivers(satisfaction_df)
        expected_cols = {"category", "negative_rate", "avg_lead_time"}
        assert set(result.columns) == expected_cols

    def test_sorted_by_negative_rate_desc(self, satisfaction_df):
        result = negative_review_drivers(satisfaction_df)
        rates = result["negative_rate"].tolist()
        assert rates == sorted(rates, reverse=True)

    def test_negative_rate_range(self, satisfaction_df):
        result = negative_review_drivers(satisfaction_df)
        assert all(0.0 <= r <= 100.0 for r in result["negative_rate"])

    def test_no_negative_reviews(self, no_negative_df):
        result = negative_review_drivers(no_negative_df)
        assert all(result["negative_rate"] == 0.0)

    def test_empty_dataframe(self, empty_df):
        result = negative_review_drivers(empty_df)
        assert result.empty
        assert set(result.columns) == {"category", "negative_rate", "avg_lead_time"}


# ---------------------------------------------------------------------------
# satisfaction_trend
# ---------------------------------------------------------------------------

class TestSatisfactionTrend:
    def test_returns_correct_columns(self, satisfaction_df):
        result = satisfaction_trend(satisfaction_df)
        expected_cols = {"month_key", "avg_score", "review_count", "negative_rate_pct"}
        assert set(result.columns) == expected_cols

    def test_sorted_by_month(self, satisfaction_df):
        result = satisfaction_trend(satisfaction_df)
        months = result["month_key"].tolist()
        assert months == sorted(months)

    def test_avg_score_range(self, satisfaction_df):
        result = satisfaction_trend(satisfaction_df)
        assert all(1.0 <= s <= 5.0 for s in result["avg_score"])

    def test_negative_rate_range(self, satisfaction_df):
        result = satisfaction_trend(satisfaction_df)
        assert all(0.0 <= r <= 100.0 for r in result["negative_rate_pct"])

    def test_empty_dataframe(self, empty_df):
        result = satisfaction_trend(empty_df)
        assert result.empty
        assert set(result.columns) == {"month_key", "avg_score", "review_count", "negative_rate_pct"}


# ---------------------------------------------------------------------------
# churn_risk_by_state
# ---------------------------------------------------------------------------

class TestChurnRiskByState:
    def test_returns_correct_columns(self, satisfaction_df):
        result = churn_risk_by_state(satisfaction_df)
        expected_cols = {"uf", "avg_score", "delay_rate_pct", "churn_risk_score"}
        assert set(result.columns) == expected_cols

    def test_sorted_by_churn_risk_desc(self, satisfaction_df):
        result = churn_risk_by_state(satisfaction_df)
        scores = result["churn_risk_score"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_churn_risk_non_negative(self, satisfaction_df):
        result = churn_risk_by_state(satisfaction_df)
        assert all(s >= 0.0 for s in result["churn_risk_score"])

    def test_states_present(self, satisfaction_df):
        result = churn_risk_by_state(satisfaction_df)
        states = set(result["uf"].tolist())
        expected = {"SP", "RJ", "MG", "RS", "PR"}
        assert expected.issubset(states)

    def test_empty_dataframe(self, empty_df):
        result = churn_risk_by_state(empty_df)
        assert result.empty
        assert set(result.columns) == {"uf", "avg_score", "delay_rate_pct", "churn_risk_score"}


# ---------------------------------------------------------------------------
# top_complaints_summary
# ---------------------------------------------------------------------------

class TestTopComplaintsSummary:
    def test_returns_correct_columns(self, satisfaction_df):
        result = top_complaints_summary(satisfaction_df)
        expected_cols = {"review_comment_title", "count", "avg_score"}
        assert set(result.columns) == expected_cols

    def test_sorted_by_count_desc(self, satisfaction_df):
        result = top_complaints_summary(satisfaction_df)
        counts = result["count"].tolist()
        assert counts == sorted(counts, reverse=True)

    def test_n_limit(self, satisfaction_df):
        result = top_complaints_summary(satisfaction_df, n=3)
        assert len(result) <= 3

    def test_default_n(self, satisfaction_df):
        result = top_complaints_summary(satisfaction_df)
        assert len(result) <= 15

    def test_empty_dataframe(self, empty_df):
        result = top_complaints_summary(empty_df)
        assert result.empty
        assert set(result.columns) == {"review_comment_title", "count", "avg_score"}

    def test_only_negative_reviews(self):
        """Apenas reviews com score <= 2 são incluídas."""
        df = pd.DataFrame({
            "order_id": ["ord-001", "ord-002", "ord-003", "ord-004", "ord-005"],
            "review_score": [1, 2, 3, 4, 5],
            "review_comment_title": ["Ruim", "Péssimo", "Bom", "Excelente", "Ótimo"],
        })
        result = top_complaints_summary(df)
        assert len(result) == 2
        assert set(result["review_comment_title"].tolist()) == {"Ruim", "Péssimo"}
        assert all(result["avg_score"] <= 2.0)

    def test_positive_reviews_excluded(self):
        """Reviews positivas (score >= 3) não aparecem nos resultados."""
        df = pd.DataFrame({
            "order_id": [f"ord-{i:03d}" for i in range(1, 12)],
            "review_score": [5, 5, 4, 4, 3, 3, 2, 2, 2, 1, 1],
            "review_comment_title": ["Bom"] * 6 + ["Ruim"] * 5,
        })
        result = top_complaints_summary(df)
        assert len(result) == 1
        assert result.iloc[0]["review_comment_title"] == "Ruim"
        assert result.iloc[0]["count"] == 5
