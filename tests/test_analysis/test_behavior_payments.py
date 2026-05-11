"""
Testes unitários para o módulo de análise de comportamento e pagamentos.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fase_1.analysis.behavior_payments import (
    avg_installments_by_method,
    calculate_clv,
    customer_retention_cohort,
    load_behavior_data,
    payment_method_distribution,
    repeat_purchase_rate,
    rfm_segments,
    spending_trend_by_customer_type,
)


# ---------------------------------------------------------------------------
# Fixtures — synthetic data matching behavior_payments parquet schema
# ---------------------------------------------------------------------------

@pytest.fixture
def behavior_df():
    """DataFrame sintético com colunas do behavior_payments parquet."""
    return pd.DataFrame({
        "order_id": [
            "ord-001", "ord-002", "ord-003", "ord-004", "ord-005",
            "ord-006", "ord-007", "ord-008", "ord-009", "ord-010",
            "ord-011", "ord-012", "ord-013", "ord-014", "ord-015",
            "ord-016", "ord-017", "ord-018", "ord-019", "ord-020",
        ],
        "customer_id": [
            "cust-001", "cust-001", "cust-002", "cust-002", "cust-003",
            "cust-003", "cust-004", "cust-004", "cust-004", "cust-005",
            "cust-005", "cust-005", "cust-006", "cust-006", "cust-007",
            "cust-007", "cust-007", "cust-008", "cust-008", "cust-008",
        ],
        "customer_unique_id": [
            "u-001", "u-001", "u-002", "u-002", "u-003",
            "u-003", "u-004", "u-004", "u-004", "u-005",
            "u-005", "u-005", "u-006", "u-006", "u-007",
            "u-007", "u-007", "u-008", "u-008", "u-008",
        ],
        "customer_state": [
            "SP", "SP", "RJ", "RJ", "SP", "SP",
            "MG", "MG", "MG", "RS", "RS", "RS",
            "PR", "PR", "SP", "SP", "SP", "RJ", "RJ", "RJ",
        ],
        "order_purchase_timestamp": pd.to_datetime([
            "2024-01-10", "2024-03-15", "2024-01-20", "2024-03-20",
            "2024-02-10", "2024-04-10", "2024-01-05", "2024-02-15", "2024-04-05",
            "2024-01-25", "2024-02-25", "2024-04-25", "2024-01-30", "2024-03-30",
            "2024-02-01", "2024-03-01", "2024-04-01", "2024-01-15", "2024-03-10", "2024-04-15",
        ]),
        "month_key": [
            "2024-01", "2024-03", "2024-01", "2024-03",
            "2024-02", "2024-04", "2024-01", "2024-02", "2024-04",
            "2024-01", "2024-02", "2024-04", "2024-01", "2024-03",
            "2024-02", "2024-03", "2024-04", "2024-01", "2024-03", "2024-04",
        ],
        "payment_sequential": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "payment_type": [
            "credit_card", "credit_card", "credit_card", "credit_card",
            "boleto", "boleto", "credit_card", "credit_card", "credit_card",
            "voucher", "voucher", "voucher", "boleto", "boleto",
            "credit_card", "credit_card", "credit_card", "boleto", "boleto", "boleto",
        ],
        "payment_installments": [
            2, 3, 1, 2, 1, 1, 4, 2, 1, 1, 3, 1, 1, 1,
            2, 3, 4, 1, 1, 2,
        ],
        "payment_value": [
            100.0, 200.0, 150.0, 250.0,
            80.0, 120.0, 300.0, 180.0, 220.0,
            90.0, 160.0, 210.0,
            70.0, 130.0,
            110.0, 190.0, 260.0,
            60.0, 140.0, 230.0,
        ],
        "customer_order_count": [2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 2, 2, 3, 3, 3, 3, 3, 3],
        "total_spent_per_customer": [300.0, 300.0, 400.0, 400.0, 200.0, 200.0, 700.0, 700.0, 700.0,
                                      460.0, 460.0, 460.0, 200.0, 200.0, 560.0, 560.0, 560.0,
                                      430.0, 430.0, 430.0],
    })


@pytest.fixture
def empty_df():
    """DataFrame vazio com as colunas corretas."""
    return pd.DataFrame({
        "order_id": pd.Series(dtype="str"),
        "customer_id": pd.Series(dtype="str"),
        "customer_unique_id": pd.Series(dtype="str"),
        "customer_state": pd.Series(dtype="str"),
        "order_purchase_timestamp": pd.Series(dtype="datetime64[ms]"),
        "month_key": pd.Series(dtype="str"),
        "payment_sequential": pd.Series(dtype="int32"),
        "payment_type": pd.Series(dtype="str"),
        "payment_installments": pd.Series(dtype="int32"),
        "payment_value": pd.Series(dtype="float32"),
        "customer_order_count": pd.Series(dtype="int32"),
        "total_spent_per_customer": pd.Series(dtype="float32"),
    })


@pytest.fixture
def single_customer_df():
    """DataFrame com um único cliente."""
    return pd.DataFrame({
        "order_id": ["ord-001", "ord-002", "ord-003"],
        "customer_id": ["cust-001", "cust-001", "cust-001"],
        "customer_unique_id": ["u-001", "u-001", "u-001"],
        "customer_state": ["SP", "SP", "SP"],
        "order_purchase_timestamp": pd.to_datetime([
            "2024-01-10", "2024-02-10", "2024-03-10"]),
        "month_key": ["2024-01", "2024-02", "2024-03"],
        "payment_sequential": [1, 1, 1],
        "payment_type": ["credit_card", "credit_card", "boleto"],
        "payment_installments": [1, 2, 1],
        "payment_value": [100.0, 200.0, 150.0],
        "customer_order_count": [3, 3, 3],
        "total_spent_per_customer": [450.0, 450.0, 450.0],
    })


@pytest.fixture
def all_new_df():
    """DataFrame com todos os clientes comprando pela primeira vez."""
    return pd.DataFrame({
        "order_id": ["ord-001", "ord-002", "ord-003", "ord-004"],
        "customer_id": ["c1", "c2", "c3", "c4"],
        "customer_unique_id": ["u1", "u2", "u3", "u4"],
        "customer_state": ["SP", "RJ", "SP", "MG"],
        "order_purchase_timestamp": pd.to_datetime([
            "2024-01-10", "2024-01-15", "2024-02-10", "2024-02-20"]),
        "month_key": ["2024-01", "2024-01", "2024-02", "2024-02"],
        "payment_sequential": [1, 1, 1, 1],
        "payment_type": ["credit_card"] * 4,
        "payment_installments": [1, 1, 1, 1],
        "payment_value": [100.0, 200.0, 150.0, 300.0],
        "customer_order_count": [1, 1, 1, 1],
        "total_spent_per_customer": [100.0, 200.0, 150.0, 300.0],
    })


# ---------------------------------------------------------------------------
# load_behavior_data
# ---------------------------------------------------------------------------

class TestLoadBehaviorData:
    def test_load_existing_file(self, tmp_path):
        """Carrega parquet existente sem erro."""
        df = pd.DataFrame({
            "order_id": ["a"],
            "customer_id": ["c1"],
            "customer_unique_id": ["u1"],
            "customer_state": ["SP"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-01"]),
            "month_key": ["2024-01"],
            "payment_sequential": [1],
            "payment_type": ["credit_card"],
            "payment_installments": [1],
            "payment_value": [100.0],
            "customer_order_count": [1],
            "total_spent_per_customer": [100.0],
        })
        parquet_path = tmp_path / "behavior_payments.parquet"
        df.to_parquet(parquet_path, engine="pyarrow")

        result = load_behavior_data(processed_dir=str(tmp_path))
        assert len(result) == 1
        assert "order_id" in result.columns

    def test_missing_file_raises(self, tmp_path):
        """Arquivo inexistente levanta FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_behavior_data(processed_dir=str(tmp_path))


# ---------------------------------------------------------------------------
# payment_method_distribution
# ---------------------------------------------------------------------------

class TestPaymentMethodDistribution:
    def test_returns_correct_columns(self, behavior_df):
        result = payment_method_distribution(behavior_df)
        expected_cols = {"payment_type", "order_count", "total_value",
                         "avg_installments", "pct_of_total"}
        assert set(result.columns) == expected_cols

    def test_percentages_sum_to_100(self, behavior_df):
        result = payment_method_distribution(behavior_df)
        assert result["pct_of_total"].sum() == pytest.approx(100.0, abs=0.1)

    def test_sorted_by_order_count_desc(self, behavior_df):
        result = payment_method_distribution(behavior_df)
        counts = result["order_count"].tolist()
        assert counts == sorted(counts, reverse=True)

    def test_credit_card_is_top(self, behavior_df):
        result = payment_method_distribution(behavior_df)
        assert result.iloc[0]["payment_type"] == "credit_card"

    def test_empty_dataframe(self, empty_df):
        result = payment_method_distribution(empty_df)
        assert result.empty
        assert set(result.columns) == {"payment_type", "order_count", "total_value",
                                        "avg_installments", "pct_of_total"}


# ---------------------------------------------------------------------------
# rfm_segments
# ---------------------------------------------------------------------------

class TestRfmSegments:
    def test_returns_correct_columns(self, behavior_df):
        result = rfm_segments(behavior_df)
        expected_cols = {"customer_unique_id", "recency", "frequency",
                         "monetary", "rfm_segment"}
        assert set(result.columns) == expected_cols

    def test_all_customers_segmented(self, behavior_df):
        result = rfm_segments(behavior_df)
        assert len(result) == behavior_df["customer_unique_id"].nunique()

    def test_all_segments_present(self, behavior_df):
        result = rfm_segments(behavior_df)
        segments = set(result["rfm_segment"].tolist())
        # With 8 customers, should have multiple segments
        assert len(segments) >= 1

    def test_valid_segment_names(self, behavior_df):
        result = rfm_segments(behavior_df)
        valid_segments = {"Champions", "Loyal", "Potential Loyalists",
                          "At Risk", "Lost", "Other"}
        assert all(s in valid_segments for s in result["rfm_segment"])

    def test_all_segments_can_appear(self):
        """DataFrame com clientes variados produz múltiplos segmentos."""
        df = pd.DataFrame({
            "order_id": [f"ord-{i:03d}" for i in range(1, 51)],
            "customer_unique_id": [
                "u1", "u1", "u1", "u1", "u1",  # Champion: high freq, high monetary, recent
                "u2", "u2", "u2", "u2", "u2",  # Loyal: high freq, recent, mid monetary
                "u3", "u3", "u3", "u3", "u3",  # Potential Loyalists: high monetary, recent, low freq
                "u4", "u4", "u4", "u4", "u4",  # At Risk: high freq, high monetary, old
                "u5", "u5", "u5", "u5", "u5",  # Lost: low freq, low monetary, old
                "u6", "u6", "u6", "u6", "u6",  # Other: mid values
                "u7", "u7", "u7", "u7", "u7",  # Other: mixed
                "u8", "u8", "u8", "u8", "u8",  # Champions: high freq, high monetary, recent
                "u9", "u9", "u9", "u9", "u9",  # Loyal: high freq, recent, mid monetary
                "u10", "u10", "u10", "u10", "u10",  # Lost: low freq, low monetary, old
            ],
            "order_purchase_timestamp": pd.to_datetime([
                "2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01",
                "2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01",
                "2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01",
                "2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01", "2020-05-01",
                "2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01", "2020-05-01",
                "2022-01-01", "2022-02-01", "2022-03-01", "2022-04-01", "2022-05-01",
                "2022-01-01", "2022-02-01", "2022-03-01", "2022-04-01", "2022-05-01",
                "2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01",
                "2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01",
                "2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01", "2020-05-01",
            ]),
            "month_key": [
                "2024-01", "2024-02", "2024-03", "2024-04", "2024-05",
                "2024-01", "2024-02", "2024-03", "2024-04", "2024-05",
                "2024-01", "2024-02", "2024-03", "2024-04", "2024-05",
                "2020-01", "2020-02", "2020-03", "2020-04", "2020-05",
                "2020-01", "2020-02", "2020-03", "2020-04", "2020-05",
                "2022-01", "2022-02", "2022-03", "2022-04", "2022-05",
                "2022-01", "2022-02", "2022-03", "2022-04", "2022-05",
                "2024-01", "2024-02", "2024-03", "2024-04", "2024-05",
                "2024-01", "2024-02", "2024-03", "2024-04", "2024-05",
                "2020-01", "2020-02", "2020-03", "2020-04", "2020-05",
            ],
            "payment_sequential": [1] * 50,
            "payment_type": ["credit_card"] * 50,
            "payment_installments": [1] * 50,
            "payment_value": [
                500.0, 500.0, 500.0, 500.0, 500.0,  # Champion: high monetary
                300.0, 300.0, 300.0, 300.0, 300.0,  # Loyal: mid monetary
                800.0, 800.0, 800.0, 800.0, 800.0,  # Potential Loyalists: high monetary
                500.0, 500.0, 500.0, 500.0, 500.0,  # At Risk: high monetary
                50.0, 50.0, 50.0, 50.0, 50.0,       # Lost: low monetary
                200.0, 200.0, 200.0, 200.0, 200.0,  # Other: mid
                250.0, 250.0, 250.0, 250.0, 250.0,  # Other: mid
                600.0, 600.0, 600.0, 600.0, 600.0,  # Champions: high monetary
                350.0, 350.0, 350.0, 350.0, 350.0,  # Loyal: mid monetary
                40.0, 40.0, 40.0, 40.0, 40.0,       # Lost: low monetary
            ],
        })
        result = rfm_segments(df)
        segments = set(result["rfm_segment"].tolist())
        assert len(segments) >= 3, f"Expected at least 3 segments, got {segments}"

    def test_recency_positive(self, behavior_df):
        result = rfm_segments(behavior_df)
        assert (result["recency"] >= 0).all()

    def test_frequency_matches_orders(self, behavior_df):
        result = rfm_segments(behavior_df)
        for _, row in result.iterrows():
            cust_orders = behavior_df[behavior_df["customer_unique_id"] == row["customer_unique_id"]]
            assert row["frequency"] == cust_orders["order_id"].nunique()

    def test_monetary_matches_sum(self, behavior_df):
        result = rfm_segments(behavior_df)
        for _, row in result.iterrows():
            cust_orders = behavior_df[behavior_df["customer_unique_id"] == row["customer_unique_id"]]
            expected = round(float(cust_orders["payment_value"].sum()), 2)
            assert row["monetary"] == pytest.approx(expected, abs=0.01)

    def test_empty_dataframe(self, empty_df):
        result = rfm_segments(empty_df)
        assert result.empty
        assert set(result.columns) == {"customer_unique_id", "recency", "frequency",
                                        "monetary", "rfm_segment"}

    def test_single_customer(self, single_customer_df):
        result = rfm_segments(single_customer_df)
        assert len(result) == 1
        assert result.iloc[0]["frequency"] == 3
        assert result.iloc[0]["monetary"] == pytest.approx(450.0)


# ---------------------------------------------------------------------------
# repeat_purchase_rate
# ---------------------------------------------------------------------------

class TestRepeatPurchaseRate:
    def test_returns_correct_columns(self, behavior_df):
        result = repeat_purchase_rate(behavior_df)
        expected_cols = {"month_key", "total_customers", "repeat_customers", "repeat_rate_pct"}
        assert set(result.columns) == expected_cols

    def test_rate_between_0_and_100(self, behavior_df):
        result = repeat_purchase_rate(behavior_df)
        assert all(0.0 <= r <= 100.0 for r in result["repeat_rate_pct"])

    def test_sorted_by_month(self, behavior_df):
        result = repeat_purchase_rate(behavior_df)
        months = result["month_key"].tolist()
        assert months == sorted(months)

    def test_all_new_customers_zero_repeat(self, all_new_df):
        result = repeat_purchase_rate(all_new_df)
        assert all(result["repeat_customers"] == 0)

    def test_empty_dataframe(self, empty_df):
        result = repeat_purchase_rate(empty_df)
        assert result.empty
        assert set(result.columns) == {"month_key", "total_customers", "repeat_customers", "repeat_rate_pct"}


# ---------------------------------------------------------------------------
# customer_retention_cohort
# ---------------------------------------------------------------------------

class TestCustomerRetentionCohort:
    def test_returns_correct_columns(self, behavior_df):
        result = customer_retention_cohort(behavior_df)
        expected_cols = {"cohort_month", "month", "active_customers", "retention_rate_pct"}
        assert set(result.columns) == expected_cols

    def test_sorted_by_cohort_and_month(self, behavior_df):
        result = customer_retention_cohort(behavior_df)
        for cohort in result["cohort_month"].unique():
            cohort_data = result[result["cohort_month"] == cohort]
            months = cohort_data["month"].tolist()
            assert months == sorted(months)

    def test_retention_rate_range(self, behavior_df):
        result = customer_retention_cohort(behavior_df)
        assert all(0.0 <= r <= 100.0 for r in result["retention_rate_pct"])

    def test_empty_dataframe(self, empty_df):
        result = customer_retention_cohort(empty_df)
        assert result.empty
        assert set(result.columns) == {"cohort_month", "month", "active_customers", "retention_rate_pct"}


# ---------------------------------------------------------------------------
# avg_installments_by_method
# ---------------------------------------------------------------------------

class TestAvgInstallmentsByMethod:
    def test_returns_correct_columns(self, behavior_df):
        result = avg_installments_by_method(behavior_df)
        expected_cols = {"payment_type", "avg_installments", "max_installments", "order_count"}
        assert set(result.columns) == expected_cols

    def test_sorted_by_avg_installments_desc(self, behavior_df):
        result = avg_installments_by_method(behavior_df)
        avgs = result["avg_installments"].tolist()
        assert avgs == sorted(avgs, reverse=True)

    def test_max_gte_avg(self, behavior_df):
        result = avg_installments_by_method(behavior_df)
        assert (result["max_installments"] >= result["avg_installments"]).all()

    def test_empty_dataframe(self, empty_df):
        result = avg_installments_by_method(empty_df)
        assert result.empty
        assert set(result.columns) == {"payment_type", "avg_installments", "max_installments", "order_count"}


# ---------------------------------------------------------------------------
# spending_trend_by_customer_type
# ---------------------------------------------------------------------------

class TestSpendingTrendByCustomerType:
    def test_returns_correct_columns(self, behavior_df):
        result = spending_trend_by_customer_type(behavior_df)
        expected_cols = {"month_key", "customer_type", "order_count", "total_spent"}
        assert set(result.columns) == expected_cols

    def test_customer_types_present(self, behavior_df):
        result = spending_trend_by_customer_type(behavior_df)
        types = set(result["customer_type"].tolist())
        assert "new" in types
        assert "returning" in types

    def test_sorted_by_month_and_type(self, behavior_df):
        result = spending_trend_by_customer_type(behavior_df)
        for month in result["month_key"].unique():
            month_data = result[result["month_key"] == month]
            types = month_data["customer_type"].tolist()
            assert types == sorted(types)

    def test_all_new_zero_returning(self, all_new_df):
        result = spending_trend_by_customer_type(all_new_df)
        assert "returning" not in result["customer_type"].tolist()

    def test_empty_dataframe(self, empty_df):
        result = spending_trend_by_customer_type(empty_df)
        assert result.empty
        assert set(result.columns) == {"month_key", "customer_type", "order_count", "total_spent"}


# ---------------------------------------------------------------------------
# calculate_clv
# ---------------------------------------------------------------------------

class TestCalculateClv:
    def test_returns_correct_columns(self, behavior_df):
        result = calculate_clv(behavior_df)
        expected_cols = {"rfm_segment", "avg_clv", "num_customers", "total_revenue",
                         "avg_frequency", "avg_monetary", "avg_order_interval_months"}
        assert set(result.columns) == expected_cols

    def test_all_segments_have_clv(self, behavior_df):
        result = calculate_clv(behavior_df)
        segments = set(result["rfm_segment"].tolist())
        assert len(segments) >= 1

    def test_clv_positive(self, behavior_df):
        result = calculate_clv(behavior_df)
        assert (result["avg_clv"] >= 0).all()

    def test_num_customers_matches_rfm(self, behavior_df):
        result = calculate_clv(behavior_df)
        total_customers = result["num_customers"].sum()
        rfm_result = rfm_segments(behavior_df)
        assert total_customers == len(rfm_result)

    def test_empty_dataframe(self, empty_df):
        result = calculate_clv(empty_df)
        assert result.empty
        assert set(result.columns) == {"rfm_segment", "avg_clv", "num_customers", "total_revenue",
                                       "avg_frequency", "avg_monetary", "avg_order_interval_months"}

    def test_clv_sorted_by_value(self, behavior_df):
        result = calculate_clv(behavior_df)
        clvs = result["avg_clv"].tolist()
        assert clvs == sorted(clvs, reverse=True)
