"""
Funções de limpeza e normalização dos dados brutos.
"""

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Limpa o dataset de pedidos."""
    logger.info("Limpando orders: %d rows", len(df))

    df = df.copy()

    # Parse timestamps
    timestamp_cols = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for col in timestamp_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Normalize status values
    if "order_status" in df.columns:
        df["order_status"] = df["order_status"].astype(str).str.strip().str.lower()

    # Ensure order_id is string
    if "order_id" in df.columns:
        df["order_id"] = df["order_id"].astype(str)

    # Ensure customer_id is string
    if "customer_id" in df.columns:
        df["customer_id"] = df["customer_id"].astype(str)

    logger.info("  orders limpos: %d rows", len(df))
    return df


def clean_order_items(df: pd.DataFrame) -> pd.DataFrame:
    """Limpa o dataset de itens do pedido."""
    logger.info("Limpando order_items: %d rows", len(df))

    df = df.copy()

    # Numeric types
    for col in ["price", "freight_value"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Ensure shipping_limit_date is datetime
    if "shipping_limit_date" in df.columns:
        df["shipping_limit_date"] = pd.to_datetime(df["shipping_limit_date"], errors="coerce")

    # Ensure string columns
    for col in ["order_id", "product_id", "seller_id"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

    logger.info("  order_items limpos: %d rows", len(df))
    return df


def clean_order_payments(df: pd.DataFrame) -> pd.DataFrame:
    """Limpa o dataset de pagamentos."""
    logger.info("Limpando order_payments: %d rows", len(df))

    df = df.copy()

    # Numeric types
    df["payment_installments"] = pd.to_numeric(df["payment_installments"], errors="coerce")
    df["payment_value"] = pd.to_numeric(df["payment_value"], errors="coerce")
    df["payment_sequential"] = pd.to_numeric(df["payment_sequential"], errors="coerce")

    # Normalize payment_type
    if "payment_type" in df.columns:
        df["payment_type"] = df["payment_type"].astype(str).str.strip().str.lower()

    # Ensure order_id is string
    if "order_id" in df.columns:
        df["order_id"] = df["order_id"].astype(str)

    logger.info("  order_payments limpos: %d rows", len(df))
    return df


def clean_order_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Limpa o dataset de reviews."""
    logger.info("Limpando order_reviews: %d rows", len(df))

    df = df.copy()

    # review_score is already int64, validate range
    df["review_score"] = pd.to_numeric(df["review_score"], errors="coerce")

    # Handle null comments
    for col in ["review_comment_title", "review_comment_message"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)

    # Parse timestamps
    for col in ["review_creation_date", "review_answer_timestamp"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Ensure string columns
    for col in ["review_id", "order_id"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

    logger.info("  order_reviews limpos: %d rows", len(df))
    return df


def clean_products(df: pd.DataFrame) -> pd.DataFrame:
    """Limpa o dataset de produtos."""
    logger.info("Limpando products: %d rows", len(df))

    df = df.copy()

    # Ensure string columns
    if "product_id" in df.columns:
        df["product_id"] = df["product_id"].astype(str)
    if "product_category_name" in df.columns:
        df["product_category_name"] = df["product_category_name"].astype(str)

    # Numeric types for dimensions and weight
    for col in ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm",
                "product_name_lenght", "product_description_lenght", "product_photos_qty"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    logger.info("  products limpos: %d rows", len(df))
    return df


def clean_customers(df: pd.DataFrame) -> pd.DataFrame:
    """Limpa o dataset de clientes — mantém todas as linhas (uma por pedido)."""
    logger.info("Limpando customers: %d rows", len(df))

    df = df.copy()

    # Normalize strings
    for col in ["customer_id", "customer_unique_id", "customer_city", "customer_state"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Uppercase state
    if "customer_state" in df.columns:
        df["customer_state"] = df["customer_state"].str.upper()

    # Ensure customer_zip_code_prefix is numeric
    if "customer_zip_code_prefix" in df.columns:
        df["customer_zip_code_prefix"] = pd.to_numeric(df["customer_zip_code_prefix"], errors="coerce")

    logger.info("  customers limpos: %d rows", len(df))
    return df


def clean_sellers(df: pd.DataFrame) -> pd.DataFrame:
    """Limpa o dataset de sellers."""
    logger.info("Limpando sellers: %d rows", len(df))

    df = df.copy()

    # Ensure string columns
    if "seller_id" in df.columns:
        df["seller_id"] = df["seller_id"].astype(str)

    # Normalize city and state
    for col in ["seller_city", "seller_state"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.upper()

    # Ensure seller_zip_code_prefix is numeric
    if "seller_zip_code_prefix" in df.columns:
        df["seller_zip_code_prefix"] = pd.to_numeric(df["seller_zip_code_prefix"], errors="coerce")

    logger.info("  sellers limpos: %d rows", len(df))
    return df


def clean_geolocation(df: pd.DataFrame) -> pd.DataFrame:
    """Limpa o dataset de geolocalização — remove duplicatas."""
    logger.info("Limpando geolocation: %d rows", len(df))

    df = df.copy()

    # Drop duplicates on (zip_code_prefix, lat, lng)
    before = len(df)
    if {"geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"}.issubset(df.columns):
        df = df.drop_duplicates(
            subset=["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"],
            keep="first",
        )
        logger.info("  geolocation deduplicados: %d -> %d rows", before, len(df))

    # Ensure numeric types
    df["geolocation_zip_code_prefix"] = pd.to_numeric(df["geolocation_zip_code_prefix"], errors="coerce")
    df["geolocation_lat"] = pd.to_numeric(df["geolocation_lat"], errors="coerce")
    df["geolocation_lng"] = pd.to_numeric(df["geolocation_lng"], errors="coerce")

    # Normalize strings
    for col in ["geolocation_city", "geolocation_state"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.upper()

    logger.info("  geolocation limpos: %d rows", len(df))
    return df


def clean_category_translation(df: pd.DataFrame) -> pd.DataFrame:
    """Limpa o mapeamento de categorias."""
    logger.info("Limpando category_translation: %d rows", len(df))

    df = df.copy()

    # Ensure string columns
    for col in ["product_category_name", "product_category_name_english"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    logger.info("  category_translation limpos: %d rows", len(df))
    return df


def clean_all(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Aplica limpeza em todos os datasets."""
    cleaners = {
        "orders": clean_orders,
        "order_items": clean_order_items,
        "order_payments": clean_order_payments,
        "order_reviews": clean_order_reviews,
        "products": clean_products,
        "customers": clean_customers,
        "sellers": clean_sellers,
        "geolocation": clean_geolocation,
        "category_translation": clean_category_translation,
    }

    cleaned = {}
    for name, df in data.items():
        if name in cleaners:
            cleaned[name] = cleaners[name](df)
        else:
            cleaned[name] = df
            logger.warning("Sem função de limpeza para '%s', mantendo original", name)

    return cleaned
