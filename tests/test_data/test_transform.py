import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd

from fase_1.data import load, clean, geo, transform


@pytest.fixture(scope="module")
def cleaned_data():
    """Load and clean all source data once for all tests."""
    raw = load.load_all()
    # Remove shapefile (not needed for transforms)
    raw.pop("shapefile", None)
    raw.pop("geolocation", None)
    raw.pop("category_translation", None)
    cleaned = clean.clean_all(raw)
    return cleaned


class TestTransformGrowthRevenue:
    def test_returns_dataframe(self, cleaned_data):
        result = transform.transform_growth_revenue(cleaned_data)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_required_columns_present(self, cleaned_data):
        result = transform.transform_growth_revenue(cleaned_data)
        required = {"order_id", "year", "month", "quarter", "month_key", "quarter_key"}
        assert required.issubset(set(result.columns))

    def test_has_customer_state_uf(self, cleaned_data):
        result = transform.transform_growth_revenue(cleaned_data)
        assert "customer_state" in result.columns
        if not result["customer_state"].isna().all():
            valid_uf_mask = result["customer_state"].isin(geo.VALID_UFS) | result["customer_state"].isna()
            assert valid_uf_mask.all()

    def test_has_seller_state(self, cleaned_data):
        result = transform.transform_growth_revenue(cleaned_data)
        assert "seller_state" in result.columns

    def test_has_category_columns(self, cleaned_data):
        result = transform.transform_growth_revenue(cleaned_data)
        assert "product_category_name_pt" in result.columns
        assert "product_category_name_en" in result.columns

    def test_has_payment_columns(self, cleaned_data):
        result = transform.transform_growth_revenue(cleaned_data)
        assert "payment_type" in result.columns
        assert "payment_value" in result.columns
        assert "payment_installments" in result.columns

    def test_has_revenue_columns(self, cleaned_data):
        result = transform.transform_growth_revenue(cleaned_data)
        assert "total_revenue" in result.columns
        assert "avg_ticket" in result.columns

    def test_year_values_in_range(self, cleaned_data):
        result = transform.transform_growth_revenue(cleaned_data)
        valid_years = result["year"].dropna()
        assert (valid_years >= 2016).all()
        assert (valid_years <= 2019).all()

    def test_month_key_format(self, cleaned_data):
        result = transform.transform_growth_revenue(cleaned_data)
        month_keys = result["month_key"].dropna()
        assert len(month_keys) > 0
        assert all(len(str(k)) == 7 for k in month_keys)  # YYYY-MM


class TestTransformLogisticsSLA:
    def test_returns_dataframe(self, cleaned_data):
        result = transform.transform_logistics_sla(cleaned_data)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_required_columns_present(self, cleaned_data):
        result = transform.transform_logistics_sla(cleaned_data)
        required = {"order_id", "review_score", "is_delayed"}
        assert required.issubset(set(result.columns))

    def test_has_lead_time_columns(self, cleaned_data):
        result = transform.transform_logistics_sla(cleaned_data)
        for col in ["days_purchase_to_approved", "total_lead_time_days"]:
            assert col in result.columns

    def test_has_customer_state(self, cleaned_data):
        result = transform.transform_logistics_sla(cleaned_data)
        assert "customer_state" in result.columns

    def test_is_delayed_is_boolean(self, cleaned_data):
        result = transform.transform_logistics_sla(cleaned_data)
        delayed = result["is_delayed"].dropna()
        assert delayed.dtype == bool or delayed.dtype == "boolean"

    def test_has_review_columns(self, cleaned_data):
        result = transform.transform_logistics_sla(cleaned_data)
        assert "review_score" in result.columns
        assert "review_comment_message" in result.columns


class TestTransformBehaviorPayments:
    def test_returns_dataframe(self, cleaned_data):
        result = transform.transform_behavior_payments(cleaned_data)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_required_columns_present(self, cleaned_data):
        result = transform.transform_behavior_payments(cleaned_data)
        required = {"order_id", "customer_id", "payment_type", "payment_value", "month_key"}
        assert required.issubset(set(result.columns))

    def test_has_derived_columns(self, cleaned_data):
        result = transform.transform_behavior_payments(cleaned_data)
        assert "customer_order_count" in result.columns
        assert "total_spent_per_customer" in result.columns

    def test_has_customer_state(self, cleaned_data):
        result = transform.transform_behavior_payments(cleaned_data)
        assert "customer_state" in result.columns

    def test_month_key_format(self, cleaned_data):
        result = transform.transform_behavior_payments(cleaned_data)
        month_keys = result["month_key"].dropna()
        assert len(month_keys) > 0
        assert all(len(str(k)) == 7 for k in month_keys)


class TestTransformCustomerSatisfaction:
    def test_returns_dataframe(self, cleaned_data):
        result = transform.transform_customer_satisfaction(cleaned_data)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_required_columns_present(self, cleaned_data):
        result = transform.transform_customer_satisfaction(cleaned_data)
        required = {"order_id", "review_score", "is_negative_review", "is_positive_review"}
        assert required.issubset(set(result.columns))

    def test_has_category_columns(self, cleaned_data):
        result = transform.transform_customer_satisfaction(cleaned_data)
        assert "product_category_name_pt" in result.columns

    def test_has_customer_state(self, cleaned_data):
        result = transform.transform_customer_satisfaction(cleaned_data)
        assert "customer_state" in result.columns

    def test_satisfaction_flags_are_boolean(self, cleaned_data):
        result = transform.transform_customer_satisfaction(cleaned_data)
        for col in ["is_negative_review", "is_positive_review"]:
            vals = result[col].dropna()
            assert vals.dtype == bool or vals.dtype == "boolean"

    def test_negative_review_threshold(self, cleaned_data):
        result = transform.transform_customer_satisfaction(cleaned_data)
        neg = result[result["is_negative_review"]]["review_score"].dropna()
        assert (neg <= 2).all() if len(neg) > 0 else True

    def test_positive_review_threshold(self, cleaned_data):
        result = transform.transform_customer_satisfaction(cleaned_data)
        pos = result[result["is_positive_review"]]["review_score"].dropna()
        assert (pos >= 4).all() if len(pos) > 0 else True


class TestTransformOpportunities:
    def test_returns_dataframe(self, cleaned_data):
        result = transform.transform_opportunities(cleaned_data)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_required_columns_present(self, cleaned_data):
        result = transform.transform_opportunities(cleaned_data)
        required = {"order_id", "seller_id", "product_category_name_pt",
                     "customer_state", "is_delayed"}
        assert required.issubset(set(result.columns))

    def test_has_seller_metrics(self, cleaned_data):
        result = transform.transform_opportunities(cleaned_data)
        assert "seller_avg_delivery_time" in result.columns
        assert "seller_avg_review_score" in result.columns
        assert "seller_order_count" in result.columns

    def test_has_category_metrics(self, cleaned_data):
        result = transform.transform_opportunities(cleaned_data)
        assert "category_avg_revenue" in result.columns

    def test_has_state_metrics(self, cleaned_data):
        result = transform.transform_opportunities(cleaned_data)
        assert "state_avg_delay_rate" in result.columns

    def test_has_seller_state(self, cleaned_data):
        result = transform.transform_opportunities(cleaned_data)
        assert "seller_state" in result.columns


class TestTransformAll:
    def test_returns_dict_with_all_keys(self, cleaned_data):
        result = transform.transform_all(cleaned_data)
        expected = {
            "growth_revenue",
            "logistics_sla",
            "behavior_payments",
            "customer_satisfaction",
            "opportunities",
        }
        assert set(result.keys()) == expected

    def test_all_are_dataframes(self, cleaned_data):
        result = transform.transform_all(cleaned_data)
        for df in result.values():
            assert isinstance(df, pd.DataFrame)
            assert len(df) > 0

    def test_each_dataset_has_customer_state(self, cleaned_data):
        result = transform.transform_all(cleaned_data)
        for name, df in result.items():
            assert "customer_state" in df.columns, f"{name} missing customer_state"
