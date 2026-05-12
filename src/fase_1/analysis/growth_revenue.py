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
    Top sellers por receita.

    Colunas de saída:
        seller_id, seller_state, total_revenue, order_count, avg_delivery_time
    """
    if df.empty:
        return pd.DataFrame(
            columns=["seller_id", "seller_state", "total_revenue", "order_count",
                     "avg_delivery_time"]
        )

    agg_dict = {
        "total_revenue": ("total_revenue", "sum"),
        "order_count": ("order_id", "nunique"),
    }

    # Only include avg_delivery_time if the column exists
    if "total_lead_time_days" in df.columns:
        agg_dict["avg_delivery_time"] = ("total_lead_time_days", "mean")

    result = df.groupby(["seller_id", "seller_state"], dropna=False).agg(**agg_dict).reset_index()

    result["total_revenue"] = result["total_revenue"].round(2)
    if "avg_delivery_time" in result.columns:
        result["avg_delivery_time"] = result["avg_delivery_time"].round(2)
    result = result.sort_values("total_revenue", ascending=False).head(n).reset_index(drop=True)
    return result


def category_profitability(df: pd.DataFrame) -> pd.DataFrame:
    """
    Margem estimada por categoria de produto.

    Usa freight_value como proxy de custo de fulfillment.
    Margem estimada = (preço - frete) / preço × 100

    Colunas de saída:
        category, total_revenue, total_freight, margin_proxy_pct,
        order_count, avg_price, avg_freight_pct
    """
    if df.empty:
        return pd.DataFrame(
            columns=["category", "total_revenue", "total_freight", "margin_proxy_pct",
                     "order_count", "avg_price", "avg_freight_pct"]
        )

    result = (
        df.groupby("product_category_name_pt", dropna=False)
        .agg(
            total_revenue=("total_revenue", "sum"),
            total_freight=("freight_value", "sum"),
            order_count=("order_id", "nunique"),
            avg_price=("price", "mean"),
        )
        .reset_index()
        .rename(columns={"product_category_name_pt": "category"})
    )

    # Estimated margin proxy: (price - freight) / price × 100
    result["margin_proxy_pct"] = (
        (result["avg_price"] - result["total_freight"] / result["order_count"])
        / result["avg_price"] * 100
    ).round(2)

    result["avg_freight_pct"] = (
        result["total_freight"] / result["total_revenue"] * 100
    ).round(2)

    result["total_revenue"] = result["total_revenue"].round(2)
    result["total_freight"] = result["total_freight"].round(2)
    result["avg_price"] = result["avg_price"].round(2)

    result = result.sort_values("margin_proxy_pct", ascending=False).reset_index(drop=True)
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
