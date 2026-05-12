from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd
import pytest

from fase_1.data import geo


# ---- Fixtures ----

def _make_orders():
    return pd.DataFrame({
        "order_id": ["ord_001", "ord_002", "ord_003", "ord_004"],
        "customer_id": ["cust_001", "cust_001", "cust_002", "cust_003"],
        "order_status": ["approved", "approved", "shipped", "delivered"],
        "order_purchase_timestamp": pd.to_datetime([
            "2018-01-01", "2018-01-02", "2018-01-03", "2018-01-04"
        ]),
    })


def _make_customers():
    return pd.DataFrame({
        "customer_id": ["cust_001", "cust_002", "cust_003"],
        "customer_unique_id": ["uniq_001", "uniq_002", "uniq_003"],
        "customer_name": ["John Doe", "Jane Smith", "Bob Wilson"],
        "customer_zip_code_prefix": ["01001", "02002", "03003"],
        "customer_city": ["Sao Paulo", "Rio de Janeiro", "Belo Horizonte"],
        "customer_state": ["sp", "RJ", "mg"],
    })


def _make_sellers():
    return pd.DataFrame({
        "seller_id": ["sell_001", "sell_002", "sell_003"],
        "seller_zip_code_prefix": ["01001", "02002", "03003"],
        "seller_city": ["Sao Paulo", "Rio de Janeiro", "Belo Horizonte"],
        "seller_state": ["sp", "rj", "mg"],
    })


def _make_order_items():
    return pd.DataFrame({
        "order_id": ["ord_001", "ord_002", "ord_003", "ord_004"],
        "order_item_id": [1, 1, 1, 1],
        "product_id": ["prod_001", "prod_002", "prod_003", "prod_004"],
        "seller_id": ["sell_001", "sell_002", "sell_003", "sell_001"],
        "shipping_limit_date": pd.to_datetime([
            "2018-01-05", "2018-01-06", "2018-01-07", "2018-01-08"
        ]),
        "price": [100.0, 200.0, 300.0, 150.0],
        "freight_value": [10.0, 20.0, 30.0, 15.0],
    })


def _make_order_payments():
    return pd.DataFrame({
        "order_id": ["ord_001", "ord_002", "ord_003", "ord_004"],
        "payment_sequential": [1, 1, 1, 1],
        "payment_type": ["credit_card", "credit_card", "boleto", "credit_card"],
        "payment_installments": [1, 2, 1, 1],
        "payment_value": [110.0, 220.0, 330.0, 165.0],
    })


def _make_geolocation():
    return pd.DataFrame({
        "geolocation_zip_code_prefix": ["01001", "01001", "02002", "03003"],
        "geolocation_lat": ["-23.5", "-23.5001", "-22.9", "-19.9"],
        "geolocation_lng": ["-46.6", "-46.6001", "-43.2", "-43.9"],
        "geolocation_city": ["Sao Paulo", "Sao Paulo", "Rio de Janeiro", "Belo Horizonte"],
        "geolocation_state": ["sp", "SP", "rj", "MG"],
    })


# ---- get_state_codes ----

def test_get_state_codes_returns_27():
    codes = geo.get_state_codes()
    assert len(codes) == 27


def test_get_state_codes_contains_sp_rj_mg():
    codes = geo.get_state_codes()
    assert "SP" in codes
    assert "RJ" in codes
    assert "MG" in codes


def test_get_state_codes_all_uppercase():
    codes = geo.get_state_codes()
    assert all(c == c.upper() for c in codes)


# ---- enrich_orders_with_state ----

def test_enrich_orders_with_state_adds_customer_state():
    orders = _make_orders()
    customers = _make_customers()
    result = geo.enrich_orders_with_state(orders, customers)
    assert "customer_state" in result.columns


def test_enrich_orders_with_state_uppercase():
    orders = _make_orders()
    customers = _make_customers()
    result = geo.enrich_orders_with_state(orders, customers)
    assert (result["customer_state"] == result["customer_state"].str.upper()).all()


def test_enrich_orders_with_state_correct_mapping():
    orders = _make_orders()
    customers = _make_customers()
    result = geo.enrich_orders_with_state(orders, customers)
    # cust_001 -> SP, cust_002 -> RJ, cust_003 -> MG
    assert result.loc[0, "customer_state"] == "SP"
    assert result.loc[2, "customer_state"] == "RJ"
    assert result.loc[3, "customer_state"] == "MG"


def test_enrich_orders_with_state_no_customer_id_column():
    orders = pd.DataFrame({"order_id": ["ord_001"]})
    customers = _make_customers()
    result = geo.enrich_orders_with_state(orders, customers)
    assert "customer_state" not in result.columns


def test_enrich_orders_with_state_no_customer_state_column():
    orders = _make_orders()
    customers = pd.DataFrame({"customer_id": ["cust_001"]})
    result = geo.enrich_orders_with_state(orders, customers)
    assert "customer_state" not in result.columns


def test_enrich_orders_with_state_row_count_unchanged():
    orders = _make_orders()
    customers = _make_customers()
    result = geo.enrich_orders_with_state(orders, customers)
    assert len(result) == len(orders)


# ---- enrich_order_items_with_seller_state ----

def test_enrich_order_items_with_seller_state_adds_seller_state():
    order_items = _make_order_items()
    sellers = _make_sellers()
    result = geo.enrich_order_items_with_seller_state(order_items, sellers)
    assert "seller_state" in result.columns


def test_enrich_order_items_with_seller_state_uppercase():
    order_items = _make_order_items()
    sellers = _make_sellers()
    result = geo.enrich_order_items_with_seller_state(order_items, sellers)
    assert (result["seller_state"] == result["seller_state"].str.upper()).all()


def test_enrich_order_items_with_seller_state_correct_mapping():
    order_items = _make_order_items()
    sellers = _make_sellers()
    result = geo.enrich_order_items_with_seller_state(order_items, sellers)
    # sell_001 -> SP, sell_002 -> RJ, sell_003 -> MG
    assert result.loc[0, "seller_state"] == "SP"
    assert result.loc[1, "seller_state"] == "RJ"
    assert result.loc[2, "seller_state"] == "MG"


def test_enrich_order_items_with_seller_state_no_seller_id():
    order_items = pd.DataFrame({"order_id": ["ord_001"]})
    sellers = _make_sellers()
    result = geo.enrich_order_items_with_seller_state(order_items, sellers)
    assert "seller_state" not in result.columns


def test_enrich_order_items_with_seller_state_row_count_unchanged():
    order_items = _make_order_items()
    sellers = _make_sellers()
    result = geo.enrich_order_items_with_seller_state(order_items, sellers)
    assert len(result) == len(order_items)


# ---- enrich_geolocation_with_state ----

def test_enrich_geolocation_with_state_uppercase():
    geolocation = _make_geolocation()
    result = geo.enrich_geolocation_with_state(geolocation)
    assert (result["geolocation_state"] == result["geolocation_state"].str.upper()).all()


def test_enrich_geolocation_with_state_row_count_unchanged():
    geolocation = _make_geolocation()
    result = geo.enrich_geolocation_with_state(geolocation)
    assert len(result) == len(geolocation)


def test_enrich_geolocation_with_state_no_state_column():
    geolocation = pd.DataFrame({
        "geolocation_zip_code_prefix": ["01001"],
        "geolocation_lat": ["-23.5"],
        "geolocation_lng": ["-46.6"],
    })
    result = geo.enrich_geolocation_with_state(geolocation)
    assert "geolocation_state" not in result.columns


# ---- aggregate_orders_by_state ----

def test_aggregate_orders_by_state_basic():
    orders = _make_orders()
    orders = geo.enrich_orders_with_state(orders, _make_customers())
    result = geo.aggregate_orders_by_state(orders)
    assert "uf" in result.columns
    assert "order_count" in result.columns


def test_aggregate_orders_by_state_row_count():
    orders = _make_orders()
    orders = geo.enrich_orders_with_state(orders, _make_customers())
    result = geo.aggregate_orders_by_state(orders)
    # 3 unique states: SP, RJ, MG
    assert len(result) == 3


def test_aggregate_orders_by_state_correct_counts():
    orders = _make_orders()
    orders = geo.enrich_orders_with_state(orders, _make_customers())
    result = geo.aggregate_orders_by_state(orders)
    # cust_001 has 2 orders, cust_002 has 1, cust_003 has 1
    sp_row = result[result["uf"] == "SP"]
    rj_row = result[result["uf"] == "RJ"]
    mg_row = result[result["uf"] == "MG"]
    assert sp_row["order_count"].iloc[0] == 2
    assert rj_row["order_count"].iloc[0] == 1
    assert mg_row["order_count"].iloc[0] == 1


def test_aggregate_orders_by_state_sorted_descending():
    orders = _make_orders()
    orders = geo.enrich_orders_with_state(orders, _make_customers())
    result = geo.aggregate_orders_by_state(orders)
    assert result["order_count"].is_monotonic_decreasing


def test_aggregate_orders_by_state_missing_column():
    orders = _make_orders()
    result = geo.aggregate_orders_by_state(orders, state_col="nonexistent")
    assert len(result) == 0
    assert "uf" in result.columns


# ---- aggregate_order_values_by_state ----

def test_aggregate_order_values_by_state_basic():
    order_items = _make_order_items()
    order_items = geo.enrich_order_items_with_seller_state(order_items, _make_sellers())
    result = geo.aggregate_order_values_by_state(order_items)
    assert "uf" in result.columns
    assert "total_revenue" in result.columns


def test_aggregate_order_values_by_state_correct_values():
    order_items = _make_order_items()
    order_items = geo.enrich_order_items_with_seller_state(order_items, _make_sellers())
    result = geo.aggregate_order_values_by_state(order_items)
    # sell_001 (SP): 100 + 150 = 250
    sp_row = result[result["uf"] == "SP"]
    assert sp_row["total_revenue"].iloc[0] == 250.0


def test_aggregate_order_values_by_state_missing_column():
    order_items = _make_order_items()
    result = geo.aggregate_order_values_by_state(order_items, state_col="nonexistent")
    assert len(result) == 0


# ---- aggregate_payments_by_state ----

def test_aggregate_payments_by_state_basic():
    orders = _make_orders()
    orders = geo.enrich_orders_with_state(orders, _make_customers())
    payments = _make_order_payments()
    result = geo.aggregate_payments_by_state(orders, payments)
    assert "uf" in result.columns
    assert "total_payments" in result.columns


def test_aggregate_payments_by_state_correct_values():
    orders = _make_orders()
    orders = geo.enrich_orders_with_state(orders, _make_customers())
    payments = _make_order_payments()
    result = geo.aggregate_payments_by_state(orders, payments)
    # ord_001 (SP): 110.0, ord_002 (SP): 220.0 -> SP total = 330.0
    sp_row = result[result["uf"] == "SP"]
    assert sp_row["total_payments"].iloc[0] == 330.0


def test_aggregate_payments_by_state_missing_column():
    orders = _make_orders()
    payments = _make_order_payments()
    result = geo.aggregate_payments_by_state(orders, payments, state_col="nonexistent")
    assert len(result) == 0


# ---- get_customer_distribution ----

def test_get_customer_distribution_basic():
    customers = _make_customers()
    result = geo.get_customer_distribution(customers)
    assert "uf" in result.columns
    assert "customer_count" in result.columns


def test_get_customer_distribution_correct_counts():
    customers = _make_customers()
    result = geo.get_customer_distribution(customers)
    # 3 customers, each in different state
    assert len(result) == 3
    assert (result["customer_count"] == 1).all()


def test_get_customer_distribution_missing_column():
    customers = pd.DataFrame({"customer_id": ["cust_001"]})
    result = geo.get_customer_distribution(customers)
    assert len(result) == 0


# ---- get_seller_distribution ----

def test_get_seller_distribution_basic():
    sellers = _make_sellers()
    result = geo.get_seller_distribution(sellers)
    assert "uf" in result.columns
    assert "seller_count" in result.columns


def test_get_seller_distribution_correct_counts():
    sellers = _make_sellers()
    result = geo.get_seller_distribution(sellers)
    # 3 sellers, each in different state
    assert len(result) == 3
    assert (result["seller_count"] == 1).all()


def test_get_seller_distribution_missing_column():
    sellers = pd.DataFrame({"seller_id": ["sell_001"]})
    result = geo.get_seller_distribution(sellers)
    assert len(result) == 0


# ---- validate_states ----

def test_validate_states_valid_ufs():
    df = pd.DataFrame({"uf": ["SP", "RJ", "MG"]})
    result = geo.validate_states(df, "uf")
    assert (result["is_valid_uf"] == True).all()


def test_validate_states_invalid_uf():
    df = pd.DataFrame({"uf": ["SP", "XX", "MG"]})
    result = geo.validate_states(df, "uf")
    assert result.loc[1, "is_valid_uf"] == False


def test_validate_states_missing_column():
    df = pd.DataFrame({"other": ["SP", "RJ"]})
    result = geo.validate_states(df, "nonexistent")
    assert (result["is_valid_uf"] == False).all()


# ---- enrich_all ----

def test_enrich_all_returns_all_datasets():
    data = {
        "orders": _make_orders(),
        "customers": _make_customers(),
        "order_items": _make_order_items(),
        "sellers": _make_sellers(),
        "order_payments": _make_order_payments(),
        "geolocation": _make_geolocation(),
    }
    result = geo.enrich_all(data)
    assert "orders" in result
    assert "order_items" in result
    assert "geolocation" in result
    assert "orders_by_state" in result
    assert "values_by_state" in result
    assert "payments_by_state" in result
    assert "customer_distribution" in result
    assert "seller_distribution" in result


def test_enrich_all_orders_have_customer_state():
    data = {
        "orders": _make_orders(),
        "customers": _make_customers(),
    }
    result = geo.enrich_all(data)
    assert "customer_state" in result["orders"].columns


def test_enrich_all_order_items_have_seller_state():
    data = {
        "order_items": _make_order_items(),
        "sellers": _make_sellers(),
    }
    result = geo.enrich_all(data)
    assert "seller_state" in result["order_items"].columns


def test_enrich_all_geolocation_state_uppercase():
    data = {
        "geolocation": _make_geolocation(),
    }
    result = geo.enrich_all(data)
    assert (result["geolocation"]["geolocation_state"] ==
            result["geolocation"]["geolocation_state"].str.upper()).all()
