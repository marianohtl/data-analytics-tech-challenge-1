import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd
import geopandas as gpd

from fase_1.data import load


def test_load_orders_returns_dataframe():
    df = load.load_orders()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 99441
    assert "order_id" in df.columns
    assert "customer_id" in df.columns
    assert "order_status" in df.columns


def test_load_order_items_returns_dataframe():
    df = load.load_order_items()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 112650
    assert "order_id" in df.columns
    assert "product_id" in df.columns
    assert "seller_id" in df.columns


def test_load_order_payments_returns_dataframe():
    df = load.load_order_payments()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 103886
    assert "order_id" in df.columns
    assert "payment_type" in df.columns
    assert "payment_value" in df.columns


def test_load_order_reviews_returns_dataframe():
    df = load.load_order_reviews()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 99224
    assert "review_id" in df.columns
    assert "order_id" in df.columns
    assert "review_score" in df.columns


def test_load_products_returns_dataframe():
    df = load.load_products()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 32951
    assert "product_id" in df.columns
    assert "product_category_name" in df.columns


def test_load_customers_returns_dataframe():
    df = load.load_customers()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 99441
    assert "customer_id" in df.columns
    assert "customer_unique_id" in df.columns
    assert "customer_state" in df.columns


def test_load_sellers_returns_dataframe():
    df = load.load_sellers()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3095
    assert "seller_id" in df.columns
    assert "seller_city" in df.columns
    assert "seller_state" in df.columns


def test_load_geolocation_returns_dataframe():
    df = load.load_geolocation()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1000163
    assert "geolocation_zip_code_prefix" in df.columns
    assert "geolocation_lat" in df.columns
    assert "geolocation_lng" in df.columns


def test_load_category_translation_returns_dataframe():
    df = load.load_category_translation()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 71
    assert "product_category_name" in df.columns
    assert "product_category_name_english" in df.columns


def test_load_shapefile_returns_geodataframe():
    gdf = load.load_shapefile()
    assert isinstance(gdf, gpd.GeoDataFrame)
    assert len(gdf) > 0


def test_load_all_returns_dict_with_all_keys():
    all_data = load.load_all()
    assert isinstance(all_data, dict)
    expected_keys = {
        "orders",
        "order_items",
        "order_payments",
        "order_reviews",
        "products",
        "customers",
        "sellers",
        "geolocation",
        "category_translation",
        "shapefile",
    }
    assert set(all_data.keys()) == expected_keys


def test_load_all_returns_correct_types():
    all_data = load.load_all()
    for key in ["orders", "order_items", "order_payments", "order_reviews",
                 "products", "customers", "sellers", "geolocation", "category_translation"]:
        assert isinstance(all_data[key], pd.DataFrame)
    assert isinstance(all_data["shapefile"], gpd.GeoDataFrame)


def test_load_orders_row_count():
    df = load.load_orders()
    assert len(df) == 99441


def test_load_customers_row_count():
    df = load.load_customers()
    assert len(df) == 99441


def test_load_order_items_row_count():
    df = load.load_order_items()
    assert len(df) == 112650


def test_load_order_payments_row_count():
    df = load.load_order_payments()
    assert len(df) == 103886


def test_load_order_reviews_row_count():
    df = load.load_order_reviews()
    assert len(df) == 99224


def test_load_products_row_count():
    df = load.load_products()
    assert len(df) == 32951


def test_load_sellers_row_count():
    df = load.load_sellers()
    assert len(df) == 3095


def test_load_geolocation_row_count():
    df = load.load_geolocation()
    assert len(df) == 1000163


def test_load_category_translation_row_count():
    df = load.load_category_translation()
    assert len(df) == 71
