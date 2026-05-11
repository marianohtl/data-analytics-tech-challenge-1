"""
Análise de satisfação do cliente — módulo para investidores.

Funções que operam sobre o dataset `customer_satisfaction.parquet` para gerar:
- Distribuição de notas de review
- Nota média por categoria e estado
- Drivers de reviews negativos
- Tendência de satisfação
- Risco de churn por estado
- Resumo de reclamações
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_satisfaction_data(processed_dir: str = "data/processed") -> pd.DataFrame:
    """
    Carrega o dataset de satisfação do cliente.

    Args:
        processed_dir: diretório onde os parquet processados estão armazenados.

    Returns:
        DataFrame com colunas definidas em data/processed/README.md.
    """
    filepath = Path(processed_dir) / "customer_satisfaction.parquet"
    if not filepath.exists():
        raise FileNotFoundError(f"Parquet not found: {filepath}")
    return pd.read_parquet(filepath, engine="pyarrow")


def review_score_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Distribuição de notas de review.

    Colunas de saída:
        score, count, pct_of_total
    """
    if df.empty:
        return pd.DataFrame(columns=["score", "count", "pct_of_total"])

    result = (
        df.groupby("review_score", dropna=False)
        .agg(count=("order_id", "nunique"))
        .reset_index()
        .rename(columns={"review_score": "score"})
    )

    total = result["count"].sum()
    result["pct_of_total"] = (result["count"] / total * 100).round(2)
    result = result.sort_values("score", ascending=True).reset_index(drop=True)
    return result


def avg_review_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nota média por categoria de produto.

    Colunas de saída:
        category, avg_score, review_count
    """
    if df.empty:
        return pd.DataFrame(columns=["category", "avg_score", "review_count"])

    result = (
        df.groupby("product_category_name_pt", dropna=False)
        .agg(
            avg_score=("review_score", "mean"),
            review_count=("order_id", "nunique"),
        )
        .reset_index()
        .rename(columns={"product_category_name_pt": "category"})
    )

    result["avg_score"] = result["avg_score"].round(2)
    result = result.sort_values("avg_score", ascending=False).reset_index(drop=True)
    return result


def avg_review_by_state(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nota média por estado (UF) do cliente.

    Colunas de saída:
        uf, avg_score, review_count
    """
    if df.empty:
        return pd.DataFrame(columns=["uf", "avg_score", "review_count"])

    result = (
        df.groupby("customer_state", dropna=False)
        .agg(
            avg_score=("review_score", "mean"),
            review_count=("order_id", "nunique"),
        )
        .reset_index()
        .rename(columns={"customer_state": "uf"})
    )

    result["avg_score"] = result["avg_score"].round(2)
    result = result.sort_values("avg_score", ascending=False).reset_index(drop=True)
    return result


def negative_review_drivers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drivers de reviews negativos (score <= 2).

    Por categoria, calcula negative_rate e avg_lead_time.
    Colunas de saída:
        category, negative_rate, avg_lead_time
    """
    if df.empty:
        return pd.DataFrame(columns=["category", "negative_rate", "avg_lead_time"])

    # We need total orders and negative orders by category
    total_by_cat = (
        df.groupby("product_category_name_pt", dropna=False)
        .agg(
            total_orders=("order_id", "nunique"),
            negative_orders=("is_negative_review", "sum"),
        )
        .reset_index()
    )

    total_by_cat["negative_rate"] = (
        total_by_cat["negative_orders"] / total_by_cat["total_orders"] * 100
    ).round(2)

    # If there's a days_order_to_review column, use it as a proxy for lead time
    if "days_order_to_review" in df.columns:
        lead_by_cat = (
            df.groupby("product_category_name_pt", dropna=False)
            .agg(avg_lead_time=("days_order_to_review", "mean"))
            .reset_index()
        )
        lead_by_cat["avg_lead_time"] = lead_by_cat["avg_lead_time"].round(2)
        result = total_by_cat.merge(lead_by_cat, on="product_category_name_pt", how="left")
    else:
        result = total_by_cat.copy()
        result["avg_lead_time"] = None

    result = result.rename(columns={"product_category_name_pt": "category"})
    result = result.sort_values("negative_rate", ascending=False).reset_index(drop=True)
    return result[["category", "negative_rate", "avg_lead_time"]]


def satisfaction_trend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Evolução da satisfação por mês.

    Colunas de saída:
        month_key, avg_score, review_count, negative_rate_pct
    """
    if df.empty:
        return pd.DataFrame(
            columns=["month_key", "avg_score", "review_count", "negative_rate_pct"]
        )

    result = (
        df.groupby("month_key", dropna=False)
        .agg(
            avg_score=("review_score", "mean"),
            review_count=("order_id", "nunique"),
            negative_orders=("is_negative_review", "sum"),
        )
        .reset_index()
    )

    result["negative_rate_pct"] = (
        result["negative_orders"] / result["review_count"] * 100
    ).round(2)

    result["avg_score"] = result["avg_score"].round(2)
    result = result.sort_values("month_key", ascending=True).reset_index(drop=True)
    return result.drop(columns=["negative_orders"])


def churn_risk_by_state(df: pd.DataFrame) -> pd.DataFrame:
    """
    Risco de churn por estado.

    Score composto: (1 - avg_score/5) * delay_rate_pct
    Colunas de saída:
        uf, avg_score, delay_rate_pct, churn_risk_score
    """
    if df.empty:
        return pd.DataFrame(columns=["uf", "avg_score", "delay_rate_pct", "churn_risk_score"])

    # Check if delay info is available
    has_delay = "is_delayed" in df.columns

    if has_delay:
        state_metrics = (
            df.groupby("customer_state", dropna=False)
            .agg(
                avg_score=("review_score", "mean"),
                delayed_orders=("is_delayed", "sum"),
                total_orders=("order_id", "nunique"),
            )
            .reset_index()
            .rename(columns={"customer_state": "uf"})
        )
        state_metrics["delay_rate_pct"] = (
            state_metrics["delayed_orders"] / state_metrics["total_orders"] * 100
        ).round(2)
        state_metrics = state_metrics.drop(columns=["delayed_orders", "total_orders"])
    else:
        # Use negative review rate as proxy for delay
        neg_by_state = (
            df.groupby("customer_state", dropna=False)
            .agg(
                avg_score=("review_score", "mean"),
                negative_orders=("is_negative_review", "sum"),
                total_orders=("order_id", "nunique"),
            )
            .reset_index()
            .rename(columns={"customer_state": "uf"})
        )
        neg_by_state["delay_rate_pct"] = (
            neg_by_state["negative_orders"] / neg_by_state["total_orders"] * 100
        ).round(2)
        neg_by_state = neg_by_state.drop(columns=["negative_orders", "total_orders"])
        state_metrics = neg_by_state

    state_metrics["avg_score"] = state_metrics["avg_score"].round(2)

    # Churn risk score: (1 - avg_score/5) * delay_rate_pct
    state_metrics["churn_risk_score"] = (
        (1 - state_metrics["avg_score"] / 5) * state_metrics["delay_rate_pct"]
    ).round(2)

    state_metrics = state_metrics.sort_values(
        "churn_risk_score", ascending=False
    ).reset_index(drop=True)

    return state_metrics[["uf", "avg_score", "delay_rate_pct", "churn_risk_score"]]


def top_complaints_summary(df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """
    Resumo dos principais títulos de avaliações negativas (score <= 2).

    Filtra apenas detratores (score 1-2) e usa review_comment_title
    para mostrar os títulos mais comuns em avaliações negativas.

    Colunas de saída:
        review_comment_title, count, avg_score
    """
    if df.empty:
        return pd.DataFrame(columns=["review_comment_title", "count", "avg_score"])

    # Filter to negative reviews only (detractors: score 1-2)
    negative = df[df["review_score"] <= 2].copy()

    if negative.empty:
        return pd.DataFrame(columns=["review_comment_title", "count", "avg_score"])

    # Use review_comment_title if available, otherwise use a placeholder
    negative = negative.copy()
    negative["display_title"] = negative["review_comment_title"].fillna("").str.strip()
    negative = negative[negative["display_title"] != ""]

    if negative.empty:
        return pd.DataFrame(columns=["review_comment_title", "count", "avg_score"])

    result = (
        negative.groupby("display_title", dropna=False)
        .agg(
            count=("order_id", "nunique"),
            avg_score=("review_score", "mean"),
        )
        .reset_index()
        .rename(columns={"display_title": "review_comment_title"})
    )

    result["avg_score"] = result["avg_score"].round(2)
    result = result.sort_values("count", ascending=False).head(n).reset_index(drop=True)
    return result
