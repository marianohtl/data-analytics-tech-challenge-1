import pandas as pd
import geopandas as gpd

from .config import (
    SOURCE_DIR,
    SHAPESOURCE_DIR,
    FILE_NAMES,
    SHAPEFILE_NAME,
)


def load_orders() -> pd.DataFrame:
    filepath = SOURCE_DIR / FILE_NAMES["orders"]
    return pd.read_csv(filepath)


def load_order_items() -> pd.DataFrame:
    filepath = SOURCE_DIR / FILE_NAMES["order_items"]
    return pd.read_csv(filepath)


def load_order_payments() -> pd.DataFrame:
    filepath = SOURCE_DIR / FILE_NAMES["order_payments"]
    return pd.read_csv(filepath)


def load_order_reviews() -> pd.DataFrame:
    filepath = SOURCE_DIR / FILE_NAMES["order_reviews"]
    return pd.read_csv(filepath)


def load_products() -> pd.DataFrame:
    filepath = SOURCE_DIR / FILE_NAMES["products"]
    return pd.read_csv(filepath)


def load_customers() -> pd.DataFrame:
    filepath = SOURCE_DIR / FILE_NAMES["customers"]
    return pd.read_csv(filepath)


def load_sellers() -> pd.DataFrame:
    filepath = SOURCE_DIR / FILE_NAMES["sellers"]
    return pd.read_csv(filepath)


def load_geolocation() -> pd.DataFrame:
    filepath = SOURCE_DIR / FILE_NAMES["geolocation"]
    return pd.read_csv(filepath)


def load_category_translation() -> pd.DataFrame:
    filepath = SOURCE_DIR / FILE_NAMES["category_translation"]
    return pd.read_csv(filepath)


def load_shapefile() -> gpd.GeoDataFrame:
    filepath = SHAPESOURCE_DIR / SHAPEFILE_NAME
    if not filepath.exists():
        raise FileNotFoundError(f"Shapefile not found: {filepath}")
    return gpd.read_file(filepath)


def load_all() -> dict:
    return {
        "orders": load_orders(),
        "order_items": load_order_items(),
        "order_payments": load_order_payments(),
        "order_reviews": load_order_reviews(),
        "products": load_products(),
        "customers": load_customers(),
        "sellers": load_sellers(),
        "geolocation": load_geolocation(),
        "category_translation": load_category_translation(),
        "shapefile": load_shapefile(),
    }
