from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd
import pytest

from fase_1.data import clean


def _make_orders():
    return pd.DataFrame({
        "order_id": ["ord_001", "ord_002", "ord_003"],
        "customer_id": ["cust_001", "cust_002", "cust_003"],
        "order_status": ["Approved", "  SHIPPED  ", "cancelled"],
        "order_purchase_timestamp": ["2018-01-01 10:00:00", "2018-01-02 11:00:00", "2018-01-03 12:00:00"],
        "order_approved_at": ["2018-01-01 12:00:00", "2018-01-02 13:00:00", "2018-01-03 14:00:00"],
        "order_delivered_carrier_date": ["2018-01-02 10:00:00", "2018-01-03 10:00:00", "2018-01-04 10:00:00"],
        "order_delivered_customer_date": ["2018-01-05 10:00:00", "2018-01-06 10:00:00", "2018-01-07 10:00:00"],
        "order_estimated_delivery_date": ["2018-01-06 10:00:00", "2018-01-07 10:00:00", "2018-01-08 10:00:00"],
    })


def _make_order_items():
    return pd.DataFrame({
        "order_id": ["ord_001", "ord_002"],
        "order_item_id": [1, 2],
        "product_id": ["prod_001", "prod_002"],
        "seller_id": ["sell_001", "sell_002"],
        "shipping_limit_date": ["2018-01-05", "2018-01-06"],
        "price": ["29.99", "49.90"],
        "freight_value": ["5.50", "7.25"],
    })


def _make_order_payments():
    return pd.DataFrame({
        "order_id": ["ord_001", "ord_002"],
        "payment_sequential": ["1", "1"],
        "payment_type": ["Credit Card", "boletto"],
        "payment_installments": ["3", "1"],
        "payment_value": ["100.00", "50.00"],
    })


def _make_order_reviews():
    return pd.DataFrame({
        "review_id": ["rev_001", "rev_002", "rev_003"],
        "order_id": ["ord_001", "ord_002", "ord_003"],
        "review_score": [5, 3, 1],
        "review_comment_title": ["Great!", "OK", ""],
        "review_comment_message": ["Love it", None, "Terrible product"],
        "review_creation_date": ["2018-01-10 10:00:00", "2018-01-11 10:00:00", "2018-01-12 10:00:00"],
        "review_answer_timestamp": ["2018-01-10 12:00:00", "2018-01-11 12:00:00", "2018-01-12 12:00:00"],
    })


def _make_products():
    return pd.DataFrame({
        "product_id": ["prod_001", "prod_002"],
        "product_category_name": ["electronics", "books"],
        "product_weight_g": ["200", "500"],
        "product_length_cm": ["20", "30"],
        "product_height_cm": ["10", "15"],
        "product_width_cm": ["5", "8"],
        "product_name_lenght": [20, 30],
        "product_description_lenght": [100, 200],
        "product_photos_qty": [3, 5],
    })


def _make_customers():
    return pd.DataFrame({
        "customer_id": ["cust_001", "cust_002", "cust_003"],
        "customer_unique_id": ["uniq_001", "uniq_001", "uniq_002"],
        "customer_name": ["John Doe", "John Doe", "Jane Smith"],
        "customer_zip_code_prefix": ["01001", "01001", "02002"],
        "customer_city": ["São Paulo", "  Sao Paulo  ", "Rio de Janeiro"],
        "customer_state": ["sp", "SP", "RJ"],
    })


def _make_sellers():
    return pd.DataFrame({
        "seller_id": ["sell_001", "sell_002", "sell_003"],
        "seller_zip_code_prefix": ["01001", "02002", "03003"],
        "seller_city": ["Sao Paulo", "Rio de Janeiro", "Belo Horizonte"],
        "seller_state": ["sp", "RJ", "MG"],
    })


def _make_geolocation():
    return pd.DataFrame({
        "geolocation_zip_code_prefix": ["01001", "01001", "02002"],
        "geolocation_lat": ["-23.5", "-23.5", "-22.9"],
        "geolocation_lng": ["-46.6", "-46.6001", "-43.2"],
        "geolocation_city": ["Sao Paulo", "Sao Paulo", "Rio de Janeiro"],
        "geolocation_state": ["SP", "SP", "RJ"],
    })


def _make_category_translation():
    return pd.DataFrame({
        "product_category_name": [" electronics ", "books ", "invalid"],
        "product_category_name_english": [" electronics ", "books ", "unknown"],
    })


# ---- clean_orders ----

def test_clean_orders_timestamps_parsed_to_datetime():
    df = _make_orders()
    result = clean.clean_orders(df)
    for col in ["order_purchase_timestamp", "order_approved_at",
                 "order_delivered_carrier_date", "order_delivered_customer_date",
                 "order_estimated_delivery_date"]:
        assert pd.api.types.is_datetime64_any_dtype(result[col])


def test_clean_orders_status_lowercased():
    df = _make_orders()
    result = clean.clean_orders(df)
    assert (result["order_status"] == result["order_status"].str.lower()).all()


def test_clean_orders_order_id_is_string():
    df = _make_orders()
    result = clean.clean_orders(df)
    assert pd.api.types.is_string_dtype(result["order_id"])


def test_clean_orders_customer_id_is_string():
    df = _make_orders()
    result = clean.clean_orders(df)
    assert pd.api.types.is_string_dtype(result["customer_id"])


def test_clean_orders_row_count_unchanged():
    df = _make_orders()
    result = clean.clean_orders(df)
    assert len(result) == len(df)


# ---- clean_order_items ----

def test_clean_order_items_price_numeric():
    df = _make_order_items()
    result = clean.clean_order_items(df)
    assert pd.api.types.is_numeric_dtype(result["price"])


def test_clean_order_items_freight_value_numeric():
    df = _make_order_items()
    result = clean.clean_order_items(df)
    assert pd.api.types.is_numeric_dtype(result["freight_value"])


def test_clean_order_items_shipping_limit_datetime():
    df = _make_order_items()
    result = clean.clean_order_items(df)
    assert pd.api.types.is_datetime64_any_dtype(result["shipping_limit_date"])


def test_clean_order_items_order_id_is_string():
    df = _make_order_items()
    result = clean.clean_order_items(df)
    assert pd.api.types.is_string_dtype(result["order_id"])


def test_clean_order_items_product_id_is_string():
    df = _make_order_items()
    result = clean.clean_order_items(df)
    assert pd.api.types.is_string_dtype(result["product_id"])


def test_clean_order_items_seller_id_is_string():
    df = _make_order_items()
    result = clean.clean_order_items(df)
    assert pd.api.types.is_string_dtype(result["seller_id"])


def test_clean_order_items_row_count_unchanged():
    df = _make_order_items()
    result = clean.clean_order_items(df)
    assert len(result) == len(df)


# ---- clean_order_payments ----

def test_clean_order_payments_installments_numeric():
    df = _make_order_payments()
    result = clean.clean_order_payments(df)
    assert pd.api.types.is_numeric_dtype(result["payment_installments"])


def test_clean_order_payments_value_numeric():
    df = _make_order_payments()
    result = clean.clean_order_payments(df)
    assert pd.api.types.is_numeric_dtype(result["payment_value"])


def test_clean_order_payments_sequential_numeric():
    df = _make_order_payments()
    result = clean.clean_order_payments(df)
    assert pd.api.types.is_numeric_dtype(result["payment_sequential"])


def test_clean_order_payments_type_lowercased():
    df = _make_order_payments()
    result = clean.clean_order_payments(df)
    assert (result["payment_type"] == result["payment_type"].str.lower()).all()


def test_clean_order_payments_order_id_is_string():
    df = _make_order_payments()
    result = clean.clean_order_payments(df)
    assert pd.api.types.is_string_dtype(result["order_id"])


def test_clean_order_payments_row_count_unchanged():
    df = _make_order_payments()
    result = clean.clean_order_payments(df)
    assert len(result) == len(df)


# ---- clean_order_reviews ----

def test_clean_order_reviews_score_numeric():
    df = _make_order_reviews()
    result = clean.clean_order_reviews(df)
    assert pd.api.types.is_numeric_dtype(result["review_score"])


def test_clean_order_reviews_null_comments_become_empty():
    df = _make_order_reviews()
    result = clean.clean_order_reviews(df)
    # No NaN values should remain in comment columns
    assert result["review_comment_message"].isna().sum() == 0
    assert result["review_comment_title"].isna().sum() == 0


def test_clean_order_reviews_timestamps_parsed():
    df = _make_order_reviews()
    result = clean.clean_order_reviews(df)
    for col in ["review_creation_date", "review_answer_timestamp"]:
        assert pd.api.types.is_datetime64_any_dtype(result[col])


def test_clean_order_reviews_review_id_is_string():
    df = _make_order_reviews()
    result = clean.clean_order_reviews(df)
    assert pd.api.types.is_string_dtype(result["review_id"])


def test_clean_order_reviews_order_id_is_string():
    df = _make_order_reviews()
    result = clean.clean_order_reviews(df)
    assert pd.api.types.is_string_dtype(result["order_id"])


def test_clean_order_reviews_row_count_unchanged():
    df = _make_order_reviews()
    result = clean.clean_order_reviews(df)
    assert len(result) == len(df)


# ---- clean_products ----

def test_clean_products_product_id_is_string():
    df = _make_products()
    result = clean.clean_products(df)
    assert pd.api.types.is_string_dtype(result["product_id"])


def test_clean_products_category_is_string():
    df = _make_products()
    result = clean.clean_products(df)
    assert pd.api.types.is_string_dtype(result["product_category_name"])


def test_clean_products_dimensions_numeric():
    df = _make_products()
    result = clean.clean_products(df)
    for col in ["product_weight_g", "product_length_cm", "product_height_cm",
                "product_width_cm", "product_name_lenght",
                "product_description_lenght", "product_photos_qty"]:
        assert pd.api.types.is_numeric_dtype(result[col])


def test_clean_products_row_count_unchanged():
    df = _make_products()
    result = clean.clean_products(df)
    assert len(result) == len(df)


# ---- clean_customers ----

def test_clean_customers_strings_stripped():
    df = _make_customers()
    result = clean.clean_customers(df)
    assert (result["customer_city"] == result["customer_city"].str.strip()).all()


def test_clean_customers_state_uppercased():
    df = _make_customers()
    result = clean.clean_customers(df)
    assert (result["customer_state"] == result["customer_state"].str.upper()).all()


def test_clean_customers_no_deduplication():
    """customers não são deduplicados — mantém todas as linhas (uma por pedido)."""
    df = _make_customers()
    result = clean.clean_customers(df)
    # customer_unique_id can appear multiple times (one customer, multiple orders)
    assert len(result) == len(df)


def test_clean_customers_zip_code_numeric():
    df = _make_customers()
    result = clean.clean_customers(df)
    assert pd.api.types.is_numeric_dtype(result["customer_zip_code_prefix"])


def test_clean_customers_preserves_multiple_orders_per_customer():
    """Múltiplos pedidos do mesmo customer_unique_id são preservados."""
    df = _make_customers()
    result = clean.clean_customers(df)
    # uniq_001 appears twice in input; should still appear twice in output
    uniq_row = result[result["customer_unique_id"] == "uniq_001"]
    assert len(uniq_row) == 2


# ---- clean_sellers ----

def test_clean_sellers_seller_id_is_string():
    df = _make_sellers()
    result = clean.clean_sellers(df)
    assert pd.api.types.is_string_dtype(result["seller_id"])


def test_clean_sellers_city_uppercased():
    df = _make_sellers()
    result = clean.clean_sellers(df)
    assert (result["seller_city"] == result["seller_city"].str.upper()).all()


def test_clean_sellers_state_uppercased():
    df = _make_sellers()
    result = clean.clean_sellers(df)
    assert (result["seller_state"] == result["seller_state"].str.upper()).all()


def test_clean_sellers_zip_code_numeric():
    df = _make_sellers()
    result = clean.clean_sellers(df)
    assert pd.api.types.is_numeric_dtype(result["seller_zip_code_prefix"])


def test_clean_sellers_row_count_unchanged():
    df = _make_sellers()
    result = clean.clean_sellers(df)
    assert len(result) == len(df)


# ---- clean_geolocation ----

def test_clean_geolocation_deduplicated():
    df = _make_geolocation()
    result = clean.clean_geolocation(df)
    subset = ["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"]
    assert result[subset].duplicated().sum() == 0


def test_clean_geolocation_lat_lng_numeric():
    df = _make_geolocation()
    result = clean.clean_geolocation(df)
    for col in ["geolocation_lat", "geolocation_lng", "geolocation_zip_code_prefix"]:
        assert pd.api.types.is_numeric_dtype(result[col])


def test_clean_geolocation_city_state_uppercased():
    df = _make_geolocation()
    result = clean.clean_geolocation(df)
    assert (result["geolocation_city"] == result["geolocation_city"].str.upper()).all()
    assert (result["geolocation_state"] == result["geolocation_state"].str.upper()).all()


def test_clean_geolocation_zip_numeric():
    df = _make_geolocation()
    result = clean.clean_geolocation(df)
    assert pd.api.types.is_numeric_dtype(result["geolocation_zip_code_prefix"])


# ---- clean_category_translation ----

def test_clean_category_translation_stripped():
    df = _make_category_translation()
    result = clean.clean_category_translation(df)
    assert (result["product_category_name"] == result["product_category_name"].str.strip()).all()
    assert (result["product_category_name_english"] ==
            result["product_category_name_english"].str.strip()).all()


def test_clean_category_translation_both_columns_string():
    df = _make_category_translation()
    result = clean.clean_category_translation(df)
    assert pd.api.types.is_string_dtype(result["product_category_name"])
    assert pd.api.types.is_string_dtype(result["product_category_name_english"])


def test_clean_category_translation_row_count_unchanged():
    df = _make_category_translation()
    result = clean.clean_category_translation(df)
    assert len(result) == len(df)


# ---- clean_all ----

def test_clean_all_applies_correct_cleaners():
    data = {
        "orders": _make_orders(),
        "products": _make_products(),
    }
    result = clean.clean_all(data)
    # orders timestamps should be datetime
    assert pd.api.types.is_datetime64_any_dtype(result["orders"]["order_purchase_timestamp"])
    # products dimensions should be numeric
    assert pd.api.types.is_numeric_dtype(result["products"]["product_weight_g"])


def test_clean_all_unknown_dataset_passes_through():
    data = {
        "orders": _make_orders(),
        "unknown_dataset": pd.DataFrame({"x": [1, 2, 3]}),
    }
    result = clean.clean_all(data)
    assert "unknown_dataset" in result
    pd.testing.assert_frame_equal(result["unknown_dataset"], data["unknown_dataset"])


def test_clean_all_returns_dict_of_same_keys():
    data = {
        "orders": _make_orders(),
        "order_items": _make_order_items(),
        "order_payments": _make_order_payments(),
        "order_reviews": _make_order_reviews(),
        "products": _make_products(),
        "customers": _make_customers(),
        "sellers": _make_sellers(),
        "geolocation": _make_geolocation(),
        "category_translation": _make_category_translation(),
    }
    result = clean.clean_all(data)
    assert set(result.keys()) == set(data.keys())


def test_clean_all_with_real_data():
    from fase_1.data import load
    all_data = load.load_all()
    # exclude shapefile (not a DataFrame)
    csv_data = {k: v for k, v in all_data.items() if k != "shapefile"}
    result = clean.clean_all(csv_data)
    assert len(result) == len(csv_data)
    for name, df in result.items():
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
