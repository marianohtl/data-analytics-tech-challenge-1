"""
Análise de participação por categoria e região.

Funções que operam sobre o dataset `growth_revenue.parquet` para gerar:
- Participação de categorias ao longo do tempo
- Participação de estados (UFs) ao longo do tempo
- Matriz cruzada categoria × estado
- Pivot por trimestre × categoria
"""

from __future__ import annotations

import pandas as pd


def category_share_timeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Participação de cada categoria ao longo dos meses.

    Colunas de saída:
        month_key, product_category_name_pt, revenue, pct_of_month
    """
    if df.empty:
        return pd.DataFrame(
            columns=["month_key", "product_category_name_pt", "revenue", "pct_of_month"]
        )

    # Revenue by month + category
    mc = (
        df.groupby(["month_key", "product_category_name_pt"], dropna=False)
        .agg(revenue=("total_revenue", "sum"))
        .reset_index()
    )

    # Total revenue per month
    month_total = mc.groupby("month_key")["revenue"].transform("sum")
    mc["pct_of_month"] = (mc["revenue"] / month_total * 100).round(2)

    mc = mc.sort_values(["month_key", "revenue"], ascending=[True, False]).reset_index(drop=True)
    return mc


def state_share_timeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Participação de cada UF ao longo dos meses.

    Colunas de saída:
        month_key, customer_state, revenue, pct_of_month
    """
    if df.empty:
        return pd.DataFrame(
            columns=["month_key", "customer_state", "revenue", "pct_of_month"]
        )

    # Revenue by month + state
    ms = (
        df.groupby(["month_key", "customer_state"], dropna=False)
        .agg(revenue=("total_revenue", "sum"))
        .reset_index()
    )

    # Total revenue per month
    month_total = ms.groupby("month_key")["revenue"].transform("sum")
    ms["pct_of_month"] = (ms["revenue"] / month_total * 100).round(2)

    ms = ms.sort_values(["month_key", "revenue"], ascending=[True, False]).reset_index(drop=True)
    return ms


def category_state_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Matriz cruzada de receita por categoria × estado.

    Colunas de saída:
        product_category_name_pt, customer_state, revenue
    """
    if df.empty:
        return pd.DataFrame(
            columns=["product_category_name_pt", "customer_state", "revenue"]
        )

    result = (
        df.groupby(["product_category_name_pt", "customer_state"], dropna=False)
        .agg(revenue=("total_revenue", "sum"))
        .reset_index()
        .sort_values(["product_category_name_pt", "revenue"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return result


def region_pivot(df: pd.DataFrame) -> pd.DataFrame:
    """
    Agregação por trimestre × categoria.

    Colunas de saída:
        quarter_key, category, revenue, order_count, avg_ticket
    """
    if df.empty:
        return pd.DataFrame(
            columns=["quarter_key", "category", "revenue", "order_count", "avg_ticket"]
        )

    result = (
        df.groupby(["quarter_key", "product_category_name_pt"], dropna=False)
        .agg(
            revenue=("total_revenue", "sum"),
            order_count=("order_id", "nunique"),
            avg_ticket=("avg_ticket", "mean"),
        )
        .reset_index()
        .rename(columns={"product_category_name_pt": "category"})
        .sort_values(["quarter_key", "revenue"], ascending=[True, False])
        .reset_index(drop=True)
    )
    result["revenue"] = result["revenue"].round(2)
    result["avg_ticket"] = result["avg_ticket"].round(2)
    return result
