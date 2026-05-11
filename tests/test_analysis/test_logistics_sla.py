"""
Testes unitários para o módulo de análise de logística e SLA.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fase_1.analysis.logistics_sla import (
    avg_lead_time_by_category,
    delay_rate_by_month,
    delay_rate_by_state,
    delay_review_correlation,
    lead_time_summary,
    load_logistics_data,
    sla_performance_by_state,
)


# ---------------------------------------------------------------------------
# Fixtures — synthetic data matching logistics_sla parquet schema
# ---------------------------------------------------------------------------

@pytest.fixture
def logistics_df():
    """DataFrame sintético com colunas do logistics_sla parquet."""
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
        "seller_state": [
            "SP", "RJ", "SP", "MG", "RS",
            "SP", "RJ", "PR", "SP", "MG",
            "RS", "RJ", "SP", "MG", "PR",
        ],
        "order_purchase_timestamp": pd.to_datetime([
            "2024-01-10", "2024-01-15", "2024-02-10", "2024-02-20", "2024-03-05",
            "2024-03-15", "2024-03-20", "2024-04-01", "2024-04-10", "2024-04-20",
            "2024-03-10", "2024-04-05", "2024-01-20", "2024-02-25", "2024-04-15",
        ]),
        "order_approved_at": pd.to_datetime([
            "2024-01-10", "2024-01-15", "2024-02-10", "2024-02-20", "2024-03-05",
            "2024-03-15", "2024-03-20", "2024-04-01", "2024-04-10", "2024-04-20",
            "2024-03-10", "2024-04-05", "2024-01-20", "2024-02-25", "2024-04-15",
        ]),
        "order_delivered_carrier_date": pd.to_datetime([
            "2024-01-11", "2024-01-16", "2024-02-11", "2024-02-21", "2024-03-06",
            "2024-03-16", "2024-03-21", "2024-04-02", "2024-04-11", "2024-04-21",
            "2024-03-11", "2024-04-06", "2024-01-21", "2024-02-26", "2024-04-16",
        ]),
        "order_delivered_customer_date": pd.to_datetime([
            "2024-01-20", "2024-01-25", "2024-02-20", "2024-03-01", "2024-03-15",
            "2024-03-25", "2024-03-30", "2024-04-10", "2024-04-20", "2024-05-01",
            "2024-03-14", "2024-04-15", "2024-01-28", "2024-03-05", "2024-04-20",
        ]),
        "order_estimated_delivery_date": pd.to_datetime([
            "2024-01-22", "2024-01-28", "2024-02-22", "2024-03-03", "2024-03-18",
            "2024-03-28", "2024-04-01", "2024-04-12", "2024-04-22", "2024-05-03",
            "2024-03-12", "2024-04-10", "2024-01-25", "2024-03-02", "2024-04-18",
        ]),
        "order_status": ["delivered"] * 15,
        "price": [100.0, 200.0, 150.0, 300.0, 50.0,
                  120.0, 180.0, 250.0, 90.0, 270.0,
                  60.0, 210.0, 110.0, 280.0, 190.0],
        "freight_value": [10.0, 20.0, 15.0, 30.0, 5.0,
                          12.0, 18.0, 25.0, 9.0, 27.0,
                          6.0, 21.0, 11.0, 28.0, 19.0],
        "review_score": [5, 4, 3, 2, 5,
                         4, 3, 1, 5, 4,
                         3, 2, 5, 3, 4],
        "review_comment_message": ["ok"] * 15,
        "review_creation_date": pd.to_datetime([
            "2024-01-21", "2024-01-26", "2024-02-21", "2024-03-02", "2024-03-16",
            "2024-03-26", "2024-03-31", "2024-04-11", "2024-04-21", "2024-05-02",
            "2024-03-15", "2024-04-16", "2024-01-29", "2024-03-06", "2024-04-21",
        ]),
        "days_purchase_to_approved": [0.0, 0.0, 0.0, 0.0, 0.0,
                                       0.0, 0.0, 0.0, 0.0, 0.0,
                                       0.0, 0.0, 0.0, 0.0, 0.0],
        "days_approved_to_shipped": [1.0, 1.0, 1.0, 1.0, 1.0,
                                      1.0, 1.0, 1.0, 1.0, 1.0,
                                      1.0, 1.0, 1.0, 1.0, 1.0],
        "days_shipped_to_delivered": [9.0, 9.0, 9.0, 9.0, 9.0,
                                       9.0, 9.0, 8.0, 9.0, 10.0,
                                       3.0, 9.0, 7.0, 8.0, 4.0],
        "days_estimated_to_delivered": [-2.0, -3.0, -2.0, -2.0, -3.0,
                                         -3.0, -3.0, -2.0, -2.0, -2.0,
                                         2.0, 5.0, 3.0, 3.0, 2.0],
        "days_order_to_review": [11.0, 11.0, 11.0, 11.0, 11.0,
                                  11.0, 11.0, 10.0, 11.0, 12.0,
                                  5.0, 11.0, 9.0, 9.0, 6.0],
        "is_delayed": [False, False, False, False, False,
                       False, False, False, False, False,
                       True, True, True, True, True],
        "total_lead_time_days": [10.0, 10.0, 10.0, 10.0, 10.0,
                                  10.0, 10.0, 9.0, 10.0, 11.0,
                                  4.0, 10.0, 8.0, 9.0, 5.0],
        "month_key": [
            "2024-01", "2024-01", "2024-02", "2024-02", "2024-03",
            "2024-03", "2024-03", "2024-04", "2024-04", "2024-04",
            "2024-03", "2024-04", "2024-01", "2024-02", "2024-04",
        ],
        "product_category_name_pt": [
            "eletronicos", "moveis", "eletronicos", "livros", "esporte_e_lazer",
            "beleza", "moveis", "eletronicos", "livros", "livros",
            "esporte_e_lazer", "moveis", "eletronicos", "livros", "beleza",
        ],
    })


@pytest.fixture
def empty_df():
    """DataFrame vazio com as colunas corretas."""
    return pd.DataFrame({
        "order_id": pd.Series(dtype="str"),
        "customer_state": pd.Series(dtype="str"),
        "seller_state": pd.Series(dtype="str"),
        "order_purchase_timestamp": pd.Series(dtype="datetime64[ms]"),
        "order_approved_at": pd.Series(dtype="datetime64[ms]"),
        "order_delivered_carrier_date": pd.Series(dtype="datetime64[ms]"),
        "order_delivered_customer_date": pd.Series(dtype="datetime64[ms]"),
        "order_estimated_delivery_date": pd.Series(dtype="datetime64[ms]"),
        "order_status": pd.Series(dtype="str"),
        "price": pd.Series(dtype="float32"),
        "freight_value": pd.Series(dtype="float32"),
        "review_score": pd.Series(dtype="int32"),
        "review_comment_message": pd.Series(dtype="str"),
        "review_creation_date": pd.Series(dtype="datetime64[ms]"),
        "days_purchase_to_approved": pd.Series(dtype="float32"),
        "days_approved_to_shipped": pd.Series(dtype="float32"),
        "days_shipped_to_delivered": pd.Series(dtype="float32"),
        "days_estimated_to_delivered": pd.Series(dtype="float32"),
        "days_order_to_review": pd.Series(dtype="float32"),
        "is_delayed": pd.Series(dtype="bool"),
        "total_lead_time_days": pd.Series(dtype="float32"),
        "month_key": pd.Series(dtype="str"),
        "product_category_name_pt": pd.Series(dtype="str"),
    })


@pytest.fixture
def all_on_time_df():
    """Todos os pedidos entregues dentro do prazo."""
    return pd.DataFrame({
        "order_id": ["ord-001", "ord-002", "ord-003"],
        "customer_state": ["SP", "RJ", "SP"],
        "seller_state": ["SP", "RJ", "SP"],
        "order_purchase_timestamp": pd.to_datetime(["2024-01-10", "2024-01-15", "2024-02-10"]),
        "order_approved_at": pd.to_datetime(["2024-01-10", "2024-01-15", "2024-02-10"]),
        "order_delivered_carrier_date": pd.to_datetime(["2024-01-11", "2024-01-16", "2024-02-11"]),
        "order_delivered_customer_date": pd.to_datetime(["2024-01-20", "2024-01-25", "2024-02-20"]),
        "order_estimated_delivery_date": pd.to_datetime(["2024-01-22", "2024-01-28", "2024-02-22"]),
        "order_status": ["delivered"] * 3,
        "price": [100.0, 200.0, 150.0],
        "freight_value": [10.0, 20.0, 15.0],
        "review_score": [5, 5, 4],
        "review_comment_message": ["ok"] * 3,
        "review_creation_date": pd.to_datetime(["2024-01-21", "2024-01-26", "2024-02-21"]),
        "days_purchase_to_approved": [0.0, 0.0, 0.0],
        "days_approved_to_shipped": [1.0, 1.0, 1.0],
        "days_shipped_to_delivered": [9.0, 9.0, 9.0],
        "days_estimated_to_delivered": [-2.0, -3.0, -2.0],
        "days_order_to_review": [11.0, 11.0, 11.0],
        "is_delayed": [False, False, False],
        "total_lead_time_days": [10.0, 10.0, 10.0],
        "month_key": ["2024-01", "2024-01", "2024-02"],
        "product_category_name_pt": ["eletronicos", "moveis", "eletronicos"],
    })


@pytest.fixture
def all_delayed_df():
    """Todos os pedidos atrasados."""
    return pd.DataFrame({
        "order_id": ["ord-001", "ord-002", "ord-003"],
        "customer_state": ["SP", "RJ", "SP"],
        "seller_state": ["SP", "RJ", "SP"],
        "order_purchase_timestamp": pd.to_datetime(["2024-01-10", "2024-01-15", "2024-02-10"]),
        "order_approved_at": pd.to_datetime(["2024-01-10", "2024-01-15", "2024-02-10"]),
        "order_delivered_carrier_date": pd.to_datetime(["2024-01-11", "2024-01-16", "2024-02-11"]),
        "order_delivered_customer_date": pd.to_datetime(["2024-02-10", "2024-02-15", "2024-03-10"]),
        "order_estimated_delivery_date": pd.to_datetime(["2024-01-22", "2024-01-28", "2024-02-22"]),
        "order_status": ["delivered"] * 3,
        "price": [100.0, 200.0, 150.0],
        "freight_value": [10.0, 20.0, 15.0],
        "review_score": [2, 1, 2],
        "review_comment_message": ["bad"] * 3,
        "review_creation_date": pd.to_datetime(["2024-02-11", "2024-02-16", "2024-03-11"]),
        "days_purchase_to_approved": [0.0, 0.0, 0.0],
        "days_approved_to_shipped": [1.0, 1.0, 1.0],
        "days_shipped_to_delivered": [30.0, 30.0, 28.0],
        "days_estimated_to_delivered": [19.0, 18.0, 16.0],
        "days_order_to_review": [31.0, 31.0, 29.0],
        "is_delayed": [True, True, True],
        "total_lead_time_days": [31.0, 31.0, 29.0],
        "month_key": ["2024-01", "2024-01", "2024-02"],
        "product_category_name_pt": ["eletronicos", "moveis", "eletronicos"],
    })


# ---------------------------------------------------------------------------
# load_logistics_data
# ---------------------------------------------------------------------------

class TestLoadLogisticsData:
    def test_load_existing_file(self, tmp_path):
        """Carrega parquet existente sem erro."""
        df = pd.DataFrame({
            "order_id": ["a"],
            "customer_state": ["SP"],
            "seller_state": ["SP"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-01"]),
            "order_approved_at": pd.to_datetime(["2024-01-01"]),
            "order_delivered_carrier_date": pd.to_datetime(["2024-01-02"]),
            "order_delivered_customer_date": pd.to_datetime(["2024-01-10"]),
            "order_estimated_delivery_date": pd.to_datetime(["2024-01-09"]),
            "order_status": ["delivered"],
            "price": [100.0],
            "freight_value": [10.0],
            "review_score": [5],
            "review_comment_message": ["ok"],
            "review_creation_date": pd.to_datetime(["2024-01-11"]),
            "days_purchase_to_approved": [0.0],
            "days_approved_to_shipped": [1.0],
            "days_shipped_to_delivered": [8.0],
            "days_estimated_to_delivered": [-1.0],
            "days_order_to_review": [10.0],
            "is_delayed": [False],
            "total_lead_time_days": [9.0],
            "month_key": ["2024-01"],
            "product_category_name_pt": ["eletronicos"],
        })
        parquet_path = tmp_path / "logistics_sla.parquet"
        df.to_parquet(parquet_path, engine="pyarrow")

        result = load_logistics_data(processed_dir=str(tmp_path))
        assert len(result) == 1
        assert "order_id" in result.columns

    def test_missing_file_raises(self, tmp_path):
        """Arquivo inexistente levanta FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_logistics_data(processed_dir=str(tmp_path))


# ---------------------------------------------------------------------------
# lead_time_summary
# ---------------------------------------------------------------------------

class TestLeadTimeSummary:
    def test_returns_dict(self, logistics_df):
        result = lead_time_summary(logistics_df)
        assert isinstance(result, dict)

    def test_required_metrics(self, logistics_df):
        result = lead_time_summary(logistics_df)
        for col in ["total_lead_time_days", "days_purchase_to_approved",
                     "days_approved_to_shipped", "days_shipped_to_delivered"]:
            assert col in result
            assert "mean" in result[col]
            assert "median" in result[col]
            assert "p95" in result[col]

    def test_mean_median_p95_calculated(self, logistics_df):
        result = lead_time_summary(logistics_df)
        # total_lead_time_days: all 10 except 11, 4, 8, 9, 5
        # values: 10, 10, 10, 10, 10, 10, 10, 9, 10, 11, 4, 10, 8, 9, 5
        total = logistics_df["total_lead_time_days"]
        assert result["total_lead_time_days"]["mean"] == pytest.approx(total.mean(), abs=0.1)
        assert result["total_lead_time_days"]["median"] == pytest.approx(total.median(), abs=0.1)
        assert result["total_lead_time_days"]["p95"] == pytest.approx(total.quantile(0.95), abs=0.1)

    def test_empty_dataframe(self, empty_df):
        result = lead_time_summary(empty_df)
        for col in result:
            assert result[col] == {"mean": None, "median": None, "p95": None}


# ---------------------------------------------------------------------------
# delay_rate_by_month
# ---------------------------------------------------------------------------

class TestDelayRateByMonth:
    def test_returns_correct_columns(self, logistics_df):
        result = delay_rate_by_month(logistics_df)
        expected_cols = {"month_key", "total_orders", "delayed_orders", "delay_rate_pct"}
        assert set(result.columns) == expected_cols

    def test_delay_rate_calculation(self, logistics_df):
        result = delay_rate_by_month(logistics_df)
        # 2024-01: 3 orders (ord-001, ord-002, ord-013), delayed: ord-013 = 1
        jan = result[result["month_key"] == "2024-01"]
        assert len(jan) == 1
        assert jan.iloc[0]["total_orders"] == 3
        assert jan.iloc[0]["delayed_orders"] == 1
        assert jan.iloc[0]["delay_rate_pct"] == pytest.approx(33.33, abs=0.1)

    def test_sorted_by_month(self, logistics_df):
        result = delay_rate_by_month(logistics_df)
        months = result["month_key"].tolist()
        assert months == sorted(months)

    def test_all_on_time(self, all_on_time_df):
        result = delay_rate_by_month(all_on_time_df)
        assert result["delayed_orders"].sum() == 0
        assert all(result["delay_rate_pct"] == 0.0)

    def test_all_delayed(self, all_delayed_df):
        result = delay_rate_by_month(all_delayed_df)
        assert all(result["delay_rate_pct"] == 100.0)

    def test_empty_dataframe(self, empty_df):
        result = delay_rate_by_month(empty_df)
        assert result.empty
        assert set(result.columns) == {"month_key", "total_orders", "delayed_orders", "delay_rate_pct"}


# ---------------------------------------------------------------------------
# delay_rate_by_state
# ---------------------------------------------------------------------------

class TestDelayRateByState:
    def test_returns_correct_columns(self, logistics_df):
        result = delay_rate_by_state(logistics_df)
        expected_cols = {"uf", "total_orders", "delayed_orders", "delay_rate_pct"}
        assert set(result.columns) == expected_cols

    def test_sorted_by_delay_rate_desc(self, logistics_df):
        result = delay_rate_by_state(logistics_df)
        rates = result["delay_rate_pct"].tolist()
        assert rates == sorted(rates, reverse=True)

    def test_delay_rate_calculation(self, logistics_df):
        result = delay_rate_by_state(logistics_df)
        # SP: ord-001(F), ord-003(F), ord-006(F), ord-009(F), ord-013(T) = 5 orders, 1 delayed
        sp = result[result["uf"] == "SP"]
        assert len(sp) == 1
        assert sp.iloc[0]["total_orders"] == 5
        assert sp.iloc[0]["delayed_orders"] == 1

    def test_empty_dataframe(self, empty_df):
        result = delay_rate_by_state(empty_df)
        assert result.empty
        assert set(result.columns) == {"uf", "total_orders", "delayed_orders", "delay_rate_pct"}


# ---------------------------------------------------------------------------
# delay_review_correlation
# ---------------------------------------------------------------------------

class TestDelayReviewCorrelation:
    def test_returns_correct_columns(self, logistics_df):
        result = delay_review_correlation(logistics_df)
        expected_cols = {"delivery_estimate_bucket", "avg_review_score",
                         "delay_rate_pct", "order_count"}
        assert set(result.columns) == expected_cols

    def test_buckets_created(self, logistics_df):
        result = delay_review_correlation(logistics_df)
        # days_estimated_to_delivered values: -2, -3, -2, -2, -3, -3, -3, -2, -2, -2, 2, 5, 3, 3, 2
        # 5-day buckets: (-5 to -1) -> -5, (0 to 4) -> 0, (5 to 9) -> 5
        buckets = result["delivery_estimate_bucket"].tolist()
        assert len(buckets) > 0
        # All bucket values should be multiples of 5
        assert all(b % 5 == 0 for b in buckets)

    def test_avg_review_score_computed(self, logistics_df):
        result = delay_review_correlation(logistics_df)
        # Review scores should be between 1 and 5
        assert result["avg_review_score"].min() >= 1.0
        assert result["avg_review_score"].max() <= 5.0

    def test_delay_rate_pct_range(self, logistics_df):
        result = delay_review_correlation(logistics_df)
        assert all(0.0 <= r <= 100.0 for r in result["delay_rate_pct"])

    def test_sorted_by_bucket(self, logistics_df):
        result = delay_review_correlation(logistics_df)
        buckets = result["delivery_estimate_bucket"].tolist()
        assert buckets == sorted(buckets)

    def test_empty_dataframe(self, empty_df):
        result = delay_review_correlation(empty_df)
        assert result.empty
        assert set(result.columns) == {"delivery_estimate_bucket", "avg_review_score",
                                        "delay_rate_pct", "order_count"}


# ---------------------------------------------------------------------------
# avg_lead_time_by_category
# ---------------------------------------------------------------------------

class TestAvgLeadTimeByCategory:
    def test_returns_correct_columns(self, logistics_df):
        result = avg_lead_time_by_category(logistics_df)
        expected_cols = {"category", "avg_lead_time_days", "order_count"}
        assert set(result.columns) == expected_cols

    def test_categories_present(self, logistics_df):
        result = avg_lead_time_by_category(logistics_df)
        categories = set(result["category"].tolist())
        expected = {"eletronicos", "moveis", "livros", "esporte_e_lazer", "beleza"}
        assert expected.issubset(categories)

    def test_order_count_matches(self, logistics_df):
        result = avg_lead_time_by_category(logistics_df)
        total = result["order_count"].sum()
        assert total == len(logistics_df)

    def test_avg_lead_time_computed(self, logistics_df):
        result = avg_lead_time_by_category(logistics_df)
        # eletronicos: ord-001(10), ord-003(10), ord-008(9), ord-013(8) = avg 9.25
        elec = result[result["category"] == "eletronicos"]
        assert len(elec) == 1
        assert elec.iloc[0]["avg_lead_time_days"] == pytest.approx(9.25, abs=0.01)
        assert elec.iloc[0]["order_count"] == 4

    def test_empty_dataframe(self, empty_df):
        result = avg_lead_time_by_category(empty_df)
        assert result.empty
        assert set(result.columns) == {"category", "avg_lead_time_days", "order_count"}


# ---------------------------------------------------------------------------
# sla_performance_by_state
# ---------------------------------------------------------------------------

class TestSlaPerformanceByState:
    def test_returns_correct_columns(self, logistics_df):
        result = sla_performance_by_state(logistics_df)
        expected_cols = {"uf", "avg_total_lead_time", "delay_rate_pct", "avg_review_score"}
        assert set(result.columns) == expected_cols

    def test_sorted_by_delay_rate_desc(self, logistics_df):
        result = sla_performance_by_state(logistics_df)
        rates = result["delay_rate_pct"].tolist()
        assert rates == sorted(rates, reverse=True)

    def test_combined_metrics(self, logistics_df):
        result = sla_performance_by_state(logistics_df)
        # Should have metrics for all states present
        states = set(result["uf"].tolist())
        expected_states = {"SP", "RJ", "MG", "RS", "PR"}
        assert expected_states.issubset(states)

    def test_metrics_numeric(self, logistics_df):
        result = sla_performance_by_state(logistics_df)
        assert result["avg_total_lead_time"].dtype in [float, "float32", "float64"]
        assert result["avg_review_score"].dtype in [float, "float32", "float64"]
        assert result["delay_rate_pct"].dtype in [float, "float32", "float64"]

    def test_empty_dataframe(self, empty_df):
        result = sla_performance_by_state(empty_df)
        assert result.empty
        assert set(result.columns) == {"uf", "avg_total_lead_time", "delay_rate_pct", "avg_review_score"}
