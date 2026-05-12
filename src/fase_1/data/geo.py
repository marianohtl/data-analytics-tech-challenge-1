"""
Enriquecimento geográfico por UF (estado brasileiro).

Suporta heatmaps por estado com:
- Carregamento do shapefile de unidades da federação
- Enriquecimento de datasets com colunas de UF
- Agregações por estado (contagem, valores, métricas)
"""

import logging
from pathlib import Path

import geopandas as gpd
import pandas as pd

from .config import SHAPESOURCE_DIR, SHAPEFILE_NAME

logger = logging.getLogger(__name__)

# UF list used for validation
VALID_UFS = [
    "AC", "AL", "AM", "AP", "BA", "CE", "DF", "ES", "GO", "MA",
    "MG", "MS", "MT", "PA", "PB", "PE", "PI", "PR", "RJ", "RN",
    "RO", "RR", "RS", "SC", "SE", "SP", "TO",
]


def load_state_shapefile(filepath: str | None = None) -> gpd.GeoDataFrame:
    """Carrega o shapefile de unidades da federação."""
    if filepath is None:
        filepath = SHAPESOURCE_DIR / SHAPEFILE_NAME

    logger.info("Carregando shapefile: %s", filepath)
    gdf = gpd.read_file(filepath)
    logger.info("  shapefile carregado: %d features", len(gdf))
    return gdf


def get_state_codes() -> list[str]:
    """Retorna lista de códigos de UF válidos (27 unidades)."""
    return VALID_UFS.copy()


def enrich_orders_with_state(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
) -> pd.DataFrame:
    """
    Enriquece o dataset de pedidos com a UF do cliente.

    Join por customer_id -> customers.customer_id,
    adiciona coluna customer_state (UF).
    """
    logger.info("Enriquecendo orders com UF do cliente: %d rows", len(orders))

    df = orders.copy()

    if "customer_id" not in df.columns:
        logger.warning("  orders não tem customer_id, pulando enriquecimento")
        return df

    if "customer_state" not in customers.columns:
        logger.warning("  customers não tem customer_state, pulando enriquecimento")
        return df

    merge_cols = {col: col for col in ["customer_id"]}
    df = df.merge(
        customers[["customer_id", "customer_state"]].drop_duplicates(subset=["customer_id"]),
        on="customer_id",
        how="left",
    )

    if "customer_state" in df.columns:
        df["customer_state"] = df["customer_state"].astype(str).str.strip().str.upper()
        logger.info("  orders enriquecidas com customer_state: %d rows", len(df))

    return df


def enrich_order_items_with_seller_state(
    order_items: pd.DataFrame,
    sellers: pd.DataFrame,
) -> pd.DataFrame:
    """
    Enriquece o dataset de itens do pedido com a UF do seller.

    Join por seller_id -> sellers.seller_id,
    adiciona coluna seller_state (UF).
    """
    logger.info("Enriquecendo order_items com UF do seller: %d rows", len(order_items))

    df = order_items.copy()

    if "seller_id" not in df.columns:
        logger.warning("  order_items não tem seller_id, pulando enriquecimento")
        return df

    if "seller_state" not in sellers.columns:
        logger.warning("  sellers não tem seller_state, pulando enriquecimento")
        return df

    df = df.merge(
        sellers[["seller_id", "seller_state"]].drop_duplicates(subset=["seller_id"]),
        on="seller_id",
        how="left",
    )

    if "seller_state" in df.columns:
        df["seller_state"] = df["seller_state"].astype(str).str.strip().str.upper()
        logger.info("  order_items enriquecidas com seller_state: %d rows", len(df))

    return df


def enrich_geolocation_with_state(geolocation: pd.DataFrame) -> pd.DataFrame:
    """
    Garante que geolocation tenha geolocation_state normalizado.

    Se a coluna já existe, normaliza para uppercase.
    """
    logger.info("Normalizando geolocation state: %d rows", len(geolocation))

    df = geolocation.copy()

    if "geolocation_state" in df.columns:
        df["geolocation_state"] = df["geolocation_state"].astype(str).str.strip().str.upper()
        logger.info("  geolocation state normalizado")

    return df


def aggregate_orders_by_state(
    orders: pd.DataFrame,
    state_col: str = "customer_state",
) -> pd.DataFrame:
    """
    Agrega pedidos por estado (UF).

    Retorna contagem de pedidos por UF, ordenado por quantidade descendente.
    """
    logger.info("Agregando orders por estado: %d rows", len(orders))

    if state_col not in orders.columns:
        logger.warning("  coluna '%s' não existe em orders", state_col)
        return pd.DataFrame(columns=["uf", "order_count"])

    df = orders.copy()
    df = df.dropna(subset=[state_col])

    result = (
        df[state_col]
        .value_counts()
        .reset_index()
        .rename(columns={state_col: "uf", "count": "order_count"})
        .sort_values("order_count", ascending=False)
        .reset_index(drop=True)
    )

    logger.info("  orders por estado: %d UFs", len(result))
    return result


def aggregate_order_values_by_state(
    order_items: pd.DataFrame,
    state_col: str = "seller_state",
) -> pd.DataFrame:
    """
    Agrega valores de vendas por estado (UF) do seller.

    Retorna soma de price e freight_value por UF.
    """
    logger.info("Agregando valores de vendas por estado: %d rows", len(order_items))

    if state_col not in order_items.columns:
        logger.warning("  coluna '%s' não existe em order_items", state_col)
        return pd.DataFrame(columns=["uf", "total_revenue", "total_freight", "item_count"])

    df = order_items.dropna(subset=[state_col])

    result = (
        df.groupby(state_col, dropna=False)
        .agg(
            total_revenue=("price", "sum"),
            total_freight=("freight_value", "sum"),
            item_count=("order_item_id", "count"),
        )
        .reset_index()
        .rename(columns={state_col: "uf"})
        .sort_values("total_revenue", ascending=False)
        .reset_index(drop=True)
    )

    logger.info("  valores por estado: %d UFs", len(result))
    return result


def aggregate_payments_by_state(
    orders: pd.DataFrame,
    order_payments: pd.DataFrame,
    state_col: str = "customer_state",
) -> pd.DataFrame:
    """
    Agrega pagamentos por estado (UF) do cliente.

    Join orders -> customers para obter UF,
    depois agrega payment_value por UF.
    """
    logger.info("Agregando pagamentos por estado: %d orders, %d payments",
                len(orders), len(order_payments))

    if state_col not in orders.columns:
        logger.warning("  orders não tem '%s', pulando agregação", state_col)
        return pd.DataFrame(columns=["uf", "total_payments", "payment_count"])

    if order_payments.empty or "order_id" not in order_payments.columns:
        logger.warning("  order_payments vazio ou sem order_id, pulando agregação")
        return pd.DataFrame(columns=["uf", "total_payments", "payment_count"])

    # Merge orders with payments
    orders_with_payments = orders[["order_id", state_col]].merge(
        order_payments[["order_id", "payment_value"]],
        on="order_id",
        how="inner",
    )

    if state_col not in orders_with_payments.columns:
        return pd.DataFrame(columns=[state_col, "total_payments", "payment_count"])

    result = (
        orders_with_payments.groupby(state_col, dropna=False)
        .agg(
            total_payments=("payment_value", "sum"),
            payment_count=("order_id", "count"),
        )
        .reset_index()
        .rename(columns={state_col: "uf"})
        .sort_values("total_payments", ascending=False)
        .reset_index(drop=True)
    )

    logger.info("  pagamentos por estado: %d UFs", len(result))
    return result


def get_customer_distribution(customers: pd.DataFrame) -> pd.DataFrame:
    """
    Retorna distribuição de clientes por estado.

    Contagem de clientes únicos por UF.
    """
    logger.info("Calculando distribuição de clientes por estado: %d rows", len(customers))

    if "customer_state" not in customers.columns:
        logger.warning("  customers não tem customer_state")
        return pd.DataFrame(columns=["uf", "customer_count"])

    df = customers.dropna(subset=["customer_state"])

    result = (
        df["customer_state"]
        .value_counts()
        .reset_index()
        .rename(columns={"customer_state": "uf", "count": "customer_count"})
        .sort_values("customer_count", ascending=False)
        .reset_index(drop=True)
    )

    logger.info("  clientes por estado: %d UFs", len(result))
    return result


def get_seller_distribution(sellers: pd.DataFrame) -> pd.DataFrame:
    """
    Retorna distribuição de sellers por estado.

    Contagem de sellers por UF.
    """
    logger.info("Calculando distribuição de sellers por estado: %d rows", len(sellers))

    if "seller_state" not in sellers.columns:
        logger.warning("  sellers não tem seller_state")
        return pd.DataFrame(columns=["uf", "seller_count"])

    df = sellers.dropna(subset=["seller_state"])

    result = (
        df["seller_state"]
        .value_counts()
        .reset_index()
        .rename(columns={"seller_state": "uf", "count": "seller_count"})
        .sort_values("seller_count", ascending=False)
        .reset_index(drop=True)
    )

    logger.info("  sellers por estado: %d UFs", len(result))
    return result


def validate_states(df: pd.DataFrame, state_col: str) -> pd.DataFrame:
    """
    Valida se as UFs de uma coluna são válidas.

    Adiciona coluna 'is_valid_uf' (True/False).
    Filtra apenas linhas com UF válida se is_valid_uf=False for filtrado.
    """
    logger.info("Validando UFs em '%s': %d rows", state_col, len(df))

    df = df.copy()

    if state_col not in df.columns:
        logger.warning("  coluna '%s' não existe", state_col)
        df["is_valid_uf"] = False
        return df

    df["is_valid_uf"] = df[state_col].isin(VALID_UFS)
    invalid_count = (~df["is_valid_uf"]).sum()
    logger.info("  UFs inválidas: %d / %d", invalid_count, len(df))

    return df


def enrich_all(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """
    Enriquece todos os datasets com informações geográficas.

    Modifica:
    - orders: adiciona customer_state
    - order_items: adiciona seller_state
    - geolocation: normaliza geolocation_state

    Retorna novos datasets:
    - orders_by_state: agregação de pedidos por UF
    - values_by_state: agregação de valores por UF (seller)
    - payments_by_state: agregação de pagamentos por UF
    - customer_distribution: clientes por UF
    - seller_distribution: sellers por UF
    """
    logger.info("Enriquecimento geográfico completo")

    enriched = {}
    for name, df in data.items():
        enriched[name] = df

    # Enrich orders with customer state
    if "orders" in enriched and "customers" in enriched:
        enriched["orders"] = enrich_orders_with_state(
            enriched["orders"], enriched["customers"]
        )

    # Enrich order_items with seller state
    if "order_items" in enriched and "sellers" in enriched:
        enriched["order_items"] = enrich_order_items_with_seller_state(
            enriched["order_items"], enriched["sellers"]
        )

    # Normalize geolocation state
    if "geolocation" in enriched:
        enriched["geolocation"] = enrich_geolocation_with_state(enriched["geolocation"])

    # Create aggregated datasets
    if "orders" in enriched:
        enriched["orders_by_state"] = aggregate_orders_by_state(enriched["orders"])
        enriched["payments_by_state"] = aggregate_payments_by_state(
            enriched["orders"], enriched.get("order_payments", pd.DataFrame())
        )
        enriched["customer_distribution"] = get_customer_distribution(
            enriched.get("customers", pd.DataFrame())
        )

    if "order_items" in enriched:
        enriched["values_by_state"] = aggregate_order_values_by_state(
            enriched["order_items"], state_col="seller_state"
        )

    if "sellers" in enriched:
        enriched["seller_distribution"] = get_seller_distribution(enriched["sellers"])

    logger.info("Enriquecimento geográfico concluído: %d datasets", len(enriched))
    return enriched
