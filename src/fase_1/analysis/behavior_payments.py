"""
Análise de comportamento e pagamentos — módulo para investidores.

Funções que operam sobre o dataset `behavior_payments.parquet` para gerar:
- Distribuição por método de pagamento
- Segmentação RFM
- Taxa de recompra
- Retenção por coorte
- Parcelamento por método
- Evolução de gasto por tipo de cliente
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_behavior_data(processed_dir: str = "data/processed") -> pd.DataFrame:
    """
    Carrega o dataset de comportamento e pagamentos.

    Args:
        processed_dir: diretório onde os parquet processados estão armazenados.

    Returns:
        DataFrame com colunas definidas em data/processed/README.md.
    """
    filepath = Path(processed_dir) / "behavior_payments.parquet"
    if not filepath.exists():
        raise FileNotFoundError(f"Parquet not found: {filepath}")
    return pd.read_parquet(filepath, engine="pyarrow")


def payment_method_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Distribuição por método de pagamento.

    Colunas de saída:
        payment_type, order_count, total_value, avg_installments, pct_of_total
    """
    if df.empty:
        return pd.DataFrame(
            columns=["payment_type", "order_count", "total_value",
                      "avg_installments", "pct_of_total"]
        )

    result = (
        df.groupby("payment_type", dropna=False)
        .agg(
            order_count=("order_id", "nunique"),
            total_value=("payment_value", "sum"),
            avg_installments=("payment_installments", "mean"),
        )
        .reset_index()
    )

    total_value = result["total_value"].sum()
    result["pct_of_total"] = (result["total_value"] / total_value * 100).round(2)
    result["avg_installments"] = result["avg_installments"].round(2)
    result["total_value"] = result["total_value"].round(2)

    result = result.sort_values("order_count", ascending=False).reset_index(drop=True)
    return result


def rfm_segments(df: pd.DataFrame) -> pd.DataFrame:
    """
    Segmentação RFM por cliente.

    Colunas de saída:
        customer_unique_id, recency, frequency, monetary, rfm_segment

    Segmentos:
        - "Champions": R alta (top 20%), F alta (top 20%), M alta (top 20%)
        - "Loyal": R alta (top 20%), F alta (top 20%), M não-top
        - "Potential Loyalists": R alta (top 20%), F não-top, M alta (top 20%)
        - "At Risk": R baixa (bottom 40%), F alta (top 20%), M alta (top 20%)
        - "Lost": R baixa (bottom 40%), F baixa (bottom 40%), M baixa (bottom 40%)
        - "Other": demais combinações
    """
    if df.empty:
        return pd.DataFrame(
            columns=["customer_unique_id", "recency", "frequency",
                      "monetary", "rfm_segment"]
        )

    # Reference date: max date in dataset
    ref_date = df["order_purchase_timestamp"].max()

    # RFM per customer
    rfm = (
        df.groupby("customer_unique_id")
        .agg(
            recency=(
                "order_purchase_timestamp",
                lambda x: (ref_date - x.max()).days,
            ),
            frequency=("order_id", "nunique"),
            monetary=("payment_value", "sum"),
        )
        .reset_index()
    )

    # Assign quantile scores (1-5, where 5 = best)
    # Use rank-based scoring to handle small datasets and ties
    def _rank_score(series, high_is_good=True):
        """Assign 1-5 score based on percentiles."""
        n = len(series)
        if n <= 1:
            return pd.Series(3, index=series.index, dtype=int)
        pct = series.rank(pct=True)
        if high_is_good:
            # Higher values get higher scores
            score = pd.cut(pct, bins=5, labels=[1, 2, 3, 4, 5], duplicates="drop").astype(int)
        else:
            # Lower values get higher scores (for recency)
            score = pd.cut(1 - pct, bins=5, labels=[1, 2, 3, 4, 5], duplicates="drop").astype(int)
        # Fill NaN scores (from dropped duplicates) with median
        score = score.fillna(score.median())
        return score.astype(int)

    rfm["r_score"] = _rank_score(rfm["recency"], high_is_good=False)
    rfm["f_score"] = _rank_score(rfm["frequency"], high_is_good=True)
    rfm["m_score"] = _rank_score(rfm["monetary"], high_is_good=True)

    # Segment based on scores
    def assign_segment(row):
        r, f, m = row["r_score"], row["f_score"], row["m_score"]
        if r >= 4 and f >= 4 and m >= 4:
            return "Champions"
        elif r >= 4 and f >= 4:
            return "Loyal"
        elif r >= 4 and m >= 4:
            return "Potential Loyalists"
        elif r <= 2 and f >= 4 and m >= 4:
            return "At Risk"
        elif r <= 2 and f <= 2 and m <= 2:
            return "Lost"
        else:
            return "Other"

    rfm["rfm_segment"] = rfm.apply(assign_segment, axis=1)

    rfm = rfm[["customer_unique_id", "recency", "frequency", "monetary", "rfm_segment"]]
    rfm["monetary"] = rfm["monetary"].round(2)

    return rfm


def repeat_purchase_rate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Taxa de recompra por mês.

    Colunas de saída:
        month_key, total_customers, repeat_customers, repeat_rate_pct
    """
    if df.empty:
        return pd.DataFrame(
            columns=["month_key", "total_customers", "repeat_customers", "repeat_rate_pct"]
        )

    # Identify first-order month per customer
    first_order = (
        df.groupby("customer_unique_id")["month_key"]
        .min()
        .reset_index()
        .rename(columns={"month_key": "first_order_month"})
    )

    # Merge first order month
    df_work = df.merge(first_order, on="customer_unique_id", how="left")

    # Total unique customers per month
    total_customers = (
        df_work.groupby("month_key")["customer_unique_id"]
        .nunique()
        .reset_index()
        .rename(columns={"customer_unique_id": "total_customers"})
    )

    # Repeat customers: those whose first_order_month != current month_key
    repeat_customers = (
        df_work[df_work["first_order_month"] != df_work["month_key"]]
        .groupby("month_key")["customer_unique_id"]
        .nunique()
        .reset_index()
        .rename(columns={"customer_unique_id": "repeat_customers"})
    )

    result = total_customers.merge(repeat_customers, on="month_key", how="left")
    result["repeat_customers"] = result["repeat_customers"].fillna(0).astype(int)
    result["repeat_rate_pct"] = (
        result["repeat_customers"] / result["total_customers"] * 100
    ).round(2)

    result = result.sort_values("month_key", ascending=True).reset_index(drop=True)
    return result


def customer_retention_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """
    Retenção por coorte (mês do primeiro pedido).

    Colunas de saída:
        cohort_month, month, active_customers, retention_rate_pct
    """
    if df.empty:
        return pd.DataFrame(
            columns=["cohort_month", "month", "active_customers", "retention_rate_pct"]
        )

    # First order month per customer (cohort)
    first_order = (
        df.groupby("customer_unique_id")["month_key"]
        .min()
        .reset_index()
        .rename(columns={"month_key": "cohort_month"})
    )

    # Merge cohort info
    df_work = df.merge(first_order, on="customer_unique_id", how="left")

    # Unique customers per cohort
    cohort_size = (
        df_work.groupby("cohort_month")["customer_unique_id"]
        .nunique()
        .reset_index()
        .rename(columns={"customer_unique_id": "cohort_size"})
    )

    # Active customers per cohort × month
    active = (
        df_work.groupby(["cohort_month", "month_key"])["customer_unique_id"]
        .nunique()
        .reset_index()
        .rename(columns={"month_key": "month", "customer_unique_id": "active_customers"})
    )

    result = active.merge(cohort_size, on="cohort_month", how="left")
    result["retention_rate_pct"] = (
        result["active_customers"] / result["cohort_size"] * 100
    ).round(2)

    result = result.sort_values(
        ["cohort_month", "month"], ascending=[True, True]
    ).reset_index(drop=True)

    return result[["cohort_month", "month", "active_customers", "retention_rate_pct"]]


def avg_installments_by_method(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parcelamento por método de pagamento.

    Colunas de saída:
        payment_type, avg_installments, max_installments, order_count
    """
    if df.empty:
        return pd.DataFrame(
            columns=["payment_type", "avg_installments", "max_installments", "order_count"]
        )

    result = (
        df.groupby("payment_type", dropna=False)
        .agg(
            avg_installments=("payment_installments", "mean"),
            max_installments=("payment_installments", "max"),
            order_count=("order_id", "nunique"),
        )
        .reset_index()
    )

    result["avg_installments"] = result["avg_installments"].round(2)
    result = result.sort_values("avg_installments", ascending=False).reset_index(drop=True)
    return result


def spending_trend_by_customer_type(df: pd.DataFrame) -> pd.DataFrame:
    """
    Evolução de gasto por tipo de cliente (new vs returning) por mês.

    Colunas de saída:
        month_key, customer_type, order_count, total_spent
    """
    if df.empty:
        return pd.DataFrame(
            columns=["month_key", "customer_type", "order_count", "total_spent"]
        )

    # First order month per customer
    first_order = (
        df.groupby("customer_unique_id")["month_key"]
        .min()
        .reset_index()
        .rename(columns={"month_key": "first_order_month"})
    )

    # Merge and assign customer type
    df_work = df.merge(first_order, on="customer_unique_id", how="left")
    df_work["customer_type"] = df_work.apply(
        lambda row: "new" if row["first_order_month"] == row["month_key"] else "returning",
        axis=1,
    )

    result = (
        df_work.groupby(["month_key", "customer_type"], dropna=False)
        .agg(
            order_count=("order_id", "nunique"),
            total_spent=("payment_value", "sum"),
        )
        .reset_index()
    )

    result["total_spent"] = result["total_spent"].round(2)
    result = result.sort_values(["month_key", "customer_type"], ascending=[True, True]).reset_index(drop=True)
    return result
