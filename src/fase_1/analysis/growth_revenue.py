"""
Análise de crescimento e receita — módulo principal para investidores.

Funções que operam sobre o dataset `growth_revenue.parquet` para gerar
métricas de evolução temporal, participação por categoria/região,
e top produtos/sellers.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_growth_data(processed_dir: str = "data/processed") -> pd.DataFrame:
    """
    Carrega o dataset de crescimento e receita.

    Args:
        processed_dir: diretório onde os parquet processados estão armazenados.

    Returns:
        DataFrame com colunas definidas em data/processed/README.md.
    """
    filepath = Path(processed_dir) / "growth_revenue.parquet"
    if not filepath.exists():
        raise FileNotFoundError(f"Parquet not found: {filepath}")
    return pd.read_parquet(filepath, engine="pyarrow")


def monthly_order_evolution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega pedidos por mês.

    Colunas de saída:
        month_key, order_count, total_revenue, avg_ticket
    """
    if df.empty:
        return pd.DataFrame(
            columns=["month_key", "order_count", "total_revenue", "avg_ticket"]
        )

    result = (
        df.groupby("month_key", dropna=False)
        .agg(
            order_count=("order_id", "nunique"),
            total_revenue=("total_revenue", "sum"),
            avg_ticket=("avg_ticket", "mean"),
        )
        .reset_index()
        .sort_values("month_key", ascending=True)
        .reset_index(drop=True)
    )
    result["avg_ticket"] = result["avg_ticket"].round(2)
    result["total_revenue"] = result["total_revenue"].round(2)
    return result


def revenue_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega receita por categoria de produto.

    Colunas de saída:
        category, revenue, order_count, pct_of_total
    """
    if df.empty:
        return pd.DataFrame(
            columns=["category", "revenue", "order_count", "pct_of_total"]
        )

    cat_rev = (
        df.groupby("product_category_name_pt", dropna=False)
        .agg(
            revenue=("total_revenue", "sum"),
            order_count=("order_id", "nunique"),
        )
        .reset_index()
        .rename(columns={"product_category_name_pt": "category"})
    )

    total_revenue = cat_rev["revenue"].sum()
    cat_rev["pct_of_total"] = (cat_rev["revenue"] / total_revenue * 100).round(2)
    cat_rev = cat_rev.sort_values("revenue", ascending=False).reset_index(drop=True)

    return cat_rev


def revenue_by_state(df: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega receita por estado (UF) do cliente.

    Colunas de saída:
        uf, revenue, order_count, pct_of_total
    """
    if df.empty:
        return pd.DataFrame(
            columns=["uf", "revenue", "order_count", "pct_of_total"]
        )

    state_rev = (
        df.groupby("customer_state", dropna=False)
        .agg(
            revenue=("total_revenue", "sum"),
            order_count=("order_id", "nunique"),
        )
        .reset_index()
        .rename(columns={"customer_state": "uf"})
    )

    total_revenue = state_rev["revenue"].sum()
    state_rev["pct_of_total"] = (state_rev["revenue"] / total_revenue * 100).round(2)
    state_rev = state_rev.sort_values("revenue", ascending=False).reset_index(drop=True)

    return state_rev


def top_products(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Retorna os N produtos com maior receita total.

    Colunas de saída:
        product_id, category, revenue, order_count
    """
    if df.empty:
        return pd.DataFrame(
            columns=["product_id", "category", "revenue", "order_count"]
        )

    result = (
        df.groupby(["product_id", "product_category_name_pt"], dropna=False)
        .agg(
            revenue=("total_revenue", "sum"),
            order_count=("order_id", "nunique"),
        )
        .reset_index()
        .rename(columns={"product_category_name_pt": "category"})
        .sort_values("revenue", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )
    result["revenue"] = result["revenue"].round(2)
    return result


def top_sellers(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Retorna os N sellers com maior receita total.

    Colunas de saída:
        seller_id, seller_state, revenue, order_count, avg_delivery_time
    """
    if df.empty:
        return pd.DataFrame(
            columns=["seller_id", "seller_state", "revenue", "order_count", "avg_delivery_time"]
        )

    result = (
        df.groupby("seller_id", dropna=False)
        .agg(
            seller_state=("seller_state", "first"),
            revenue=("total_revenue", "sum"),
            order_count=("order_id", "nunique"),
        )
        .reset_index()
        .sort_values("revenue", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )

    # Compute average delivery time from carrier to customer delivery
    delivery_times = (
        df.dropna(subset=["order_delivered_carrier_date", "order_delivered_customer_date"])
        .copy()
    )
    if not delivery_times.empty:
        delivery_times["delivery_days"] = (
            delivery_times["order_delivered_customer_date"]
            - delivery_times["order_delivered_carrier_date"]
        ).dt.total_seconds() / 86400
        seller_delivery = (
            delivery_times.groupby("seller_id")["delivery_days"]
            .mean()
            .reset_index()
            .rename(columns={"delivery_days": "avg_delivery_time"})
        )
        result = result.merge(seller_delivery, on="seller_id", how="left")
    else:
        result["avg_delivery_time"] = None

    result["revenue"] = result["revenue"].round(2)
    if "avg_delivery_time" in result.columns:
        result["avg_delivery_time"] = result["avg_delivery_time"].round(2)

    return result


def average_ticket_trend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula o ticket médio por mês.

    Colunas de saída:
        month_key, avg_ticket
    """
    if df.empty:
        return pd.DataFrame(
            columns=["month_key", "avg_ticket"]
        )

    result = (
        df.groupby("month_key", dropna=False)
        .agg(avg_ticket=("total_revenue", "mean"))
        .reset_index()
        .sort_values("month_key", ascending=True)
        .reset_index(drop=True)
    )
    result["avg_ticket"] = result["avg_ticket"].round(2)
    return result
