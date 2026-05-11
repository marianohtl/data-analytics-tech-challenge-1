"""
Análise de logística e SLA — módulo para investidores.

Funções que operam sobre o dataset `logistics_sla.parquet` para gerar:
- Resumo de lead times
- Taxa de atraso por mês e por estado
- Correlação entre atraso e avaliação do cliente
- Lead time médio por categoria
- Desempenho SLA por estado
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_logistics_data(processed_dir: str = "data/processed") -> pd.DataFrame:
    """
    Carrega o dataset de logística e SLA.

    Args:
        processed_dir: diretório onde os parquet processados estão armazenados.

    Returns:
        DataFrame com colunas definidas em data/processed/README.md.
    """
    filepath = Path(processed_dir) / "logistics_sla.parquet"
    if not filepath.exists():
        raise FileNotFoundError(f"Parquet not found: {filepath}")
    return pd.read_parquet(filepath, engine="pyarrow")


def lead_time_summary(df: pd.DataFrame) -> dict:
    """
    Estatísticas descritivas de lead times.

    Retorna um dicionário com mean/median/p95 de:
        total_lead_time_days, days_purchase_to_approved,
        days_approved_to_shipped, days_shipped_to_delivered
    """
    lead_time_cols = [
        "total_lead_time_days",
        "days_purchase_to_approved",
        "days_approved_to_shipped",
        "days_shipped_to_delivered",
    ]

    result = {}
    for col in lead_time_cols:
        values = df[col].dropna()
        if len(values) == 0:
            result[col] = {"mean": None, "median": None, "p95": None}
        else:
            result[col] = {
                "mean": round(float(values.mean()), 2),
                "median": round(float(values.median()), 2),
                "p95": round(float(values.quantile(0.95)), 2),
            }

    return result


def delay_rate_by_month(df: pd.DataFrame) -> pd.DataFrame:
    """
    Taxa de atraso por mês.

    Colunas de saída:
        month_key, total_orders, delayed_orders, delay_rate_pct
    """
    if df.empty:
        return pd.DataFrame(
            columns=["month_key", "total_orders", "delayed_orders", "delay_rate_pct"]
        )

    result = (
        df.groupby("month_key", dropna=False)
        .agg(
            total_orders=("order_id", "nunique"),
            delayed_orders=("is_delayed", lambda x: x.sum()),
        )
        .reset_index()
    )

    result["delay_rate_pct"] = (
        result["delayed_orders"] / result["total_orders"] * 100
    ).round(2)

    result = result.sort_values("month_key", ascending=True).reset_index(drop=True)
    return result


def delay_rate_by_state(df: pd.DataFrame) -> pd.DataFrame:
    """
    Taxa de atraso por estado (UF) do cliente.

    Colunas de saída:
        uf, total_orders, delayed_orders, delay_rate_pct
    """
    if df.empty:
        return pd.DataFrame(
            columns=["uf", "total_orders", "delayed_orders", "delay_rate_pct"]
        )

    result = (
        df.groupby("customer_state", dropna=False)
        .agg(
            total_orders=("order_id", "nunique"),
            delayed_orders=("is_delayed", lambda x: x.sum()),
        )
        .reset_index()
        .rename(columns={"customer_state": "uf"})
    )

    result["delay_rate_pct"] = (
        result["delayed_orders"] / result["total_orders"] * 100
    ).round(2)

    result = result.sort_values("delay_rate_pct", ascending=False).reset_index(drop=True)
    return result


def delay_review_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Correlação entre atraso e avaliação do cliente.

    Agrupa por faixa de `days_estimated_to_delivered` (buckets de 5 dias),
    calcula avg_review_score e delay_rate_pct.

    Colunas de saída:
        delivery_estimate_bucket, avg_review_score, delay_rate_pct, order_count
    """
    if df.empty:
        return pd.DataFrame(
            columns=[
                "delivery_estimate_bucket",
                "avg_review_score",
                "delay_rate_pct",
                "order_count",
            ]
        )

    # Create 5-day buckets for estimated delivery time
    df_work = df.copy()
    df_work["est_del"] = df_work["days_estimated_to_delivered"].fillna(0)
    df_work["delivery_estimate_bucket"] = (df_work["est_del"] // 5 * 5).astype(int)

    result = (
        df_work.groupby("delivery_estimate_bucket", dropna=False)
        .agg(
            avg_review_score=("review_score", "mean"),
            delayed_orders=("is_delayed", lambda x: x.sum()),
            order_count=("order_id", "nunique"),
        )
        .reset_index()
    )

    result["delay_rate_pct"] = (
        result["delayed_orders"] / result["order_count"] * 100
    ).round(2)

    result["avg_review_score"] = result["avg_review_score"].round(2)
    result = result.drop(columns=["delayed_orders"])

    result = result.sort_values("delivery_estimate_bucket", ascending=True).reset_index(drop=True)
    return result


def avg_lead_time_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lead time médio por categoria de produto.

    Colunas de saída:
        category, avg_lead_time_days, order_count
    """
    if df.empty:
        return pd.DataFrame(
            columns=["category", "avg_lead_time_days", "order_count"]
        )

    result = (
        df.groupby("product_category_name_pt", dropna=False)
        .agg(
            avg_lead_time_days=("total_lead_time_days", "mean"),
            order_count=("order_id", "nunique"),
        )
        .reset_index()
        .rename(columns={"product_category_name_pt": "category"})
    )

    result["avg_lead_time_days"] = result["avg_lead_time_days"].round(2)
    return result


def sla_performance_by_state(df: pd.DataFrame) -> pd.DataFrame:
    """
    Desempenho SLA por estado (UF) do cliente.

    Colunas de saída:
        uf, avg_total_lead_time, delay_rate_pct, avg_review_score
    """
    if df.empty:
        return pd.DataFrame(
            columns=["uf", "avg_total_lead_time", "delay_rate_pct", "avg_review_score"]
        )

    result = (
        df.groupby("customer_state", dropna=False)
        .agg(
            avg_total_lead_time=("total_lead_time_days", "mean"),
            delayed_orders=("is_delayed", lambda x: x.sum()),
            total_orders=("order_id", "nunique"),
            avg_review_score=("review_score", "mean"),
        )
        .reset_index()
        .rename(columns={"customer_state": "uf"})
    )

    result["delay_rate_pct"] = (
        result["delayed_orders"] / result["total_orders"] * 100
    ).round(2)

    result["avg_total_lead_time"] = result["avg_total_lead_time"].round(2)
    result["avg_review_score"] = result["avg_review_score"].round(2)
    result = result.drop(columns=["delayed_orders", "total_orders"])

    result = result.sort_values("delay_rate_pct", ascending=False).reset_index(drop=True)
    return result
