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

    Segmentos (com base em percentis adaptativos):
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

    n = len(rfm)
    if n == 0:
        return pd.DataFrame(
            columns=["customer_unique_id", "recency", "frequency",
                     "monetary", "rfm_segment"]
        )

    # Percentile thresholds (adapt to data distribution)
    # R high = top 20% (recency is inverted: low recency = good)
    # F high = top 20%
    # M high = top 20%
    # R low = bottom 40% (high recency = bad)
    # F low = bottom 40%
    # M low = bottom 40%

    r_pct_high = rfm["recency"].quantile(0.20)  # bottom 20% of recency = good
    r_pct_low = rfm["recency"].quantile(0.60)   # top 40% of recency = bad
    f_pct_high = rfm["frequency"].quantile(0.80)  # top 20% of frequency
    f_pct_low = rfm["frequency"].quantile(0.40)   # bottom 40% of frequency
    m_pct_high = rfm["monetary"].quantile(0.80)   # top 20% of monetary
    m_pct_low = rfm["monetary"].quantile(0.40)    # bottom 40% of monetary

    def assign_segment(row):
        r, f, m = row["recency"], row["frequency"], row["monetary"]
        r_high = r <= r_pct_high    # low recency = good
        r_low = r >= r_pct_low      # high recency = bad
        f_high = f >= f_pct_high
        f_low = f <= f_pct_low
        m_high = m >= m_pct_high
        m_low = m <= m_pct_low

        if r_high and f_high and m_high:
            return "Champions"
        elif r_high and f_high and not m_high:
            return "Loyal"
        elif r_high and not f_high and m_high:
            return "Potential Loyalists"
        elif r_low and f_high and m_high:
            return "At Risk"
        elif r_low and f_low and m_low:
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


def calculate_clv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula Customer Lifetime Value (CLV) por segmento RFM.

    CLV = Ticket Médio × Frequência de Compra × Vida Útil do Cliente (meses)
    Vida Útil estimada: 1 / taxa de churn (baseada na fração de clientes retidos)

    Colunas de saída:
        rfm_segment, avg_clv, num_customers, total_revenue, avg_frequency,
        avg_monetary, avg_order_interval_months
    """
    if df.empty:
        return pd.DataFrame(
            columns=["rfm_segment", "avg_clv", "num_customers", "total_revenue",
                     "avg_frequency", "avg_monetary", "avg_order_interval_months"]
        )

    # First, compute RFM segments
    rfm = rfm_segments(df)

    if rfm.empty:
        return pd.DataFrame(
            columns=["rfm_segment", "avg_clv", "num_customers", "total_revenue",
                     "avg_frequency", "avg_monetary", "avg_order_interval_months"]
        )

    # Reference date for recency calculation
    ref_date = df["order_purchase_timestamp"].max()

    # Calculate customer metrics for CLV
    customer_metrics = (
        df.groupby("customer_unique_id")
        .agg(
            total_spent=("payment_value", "sum"),
            order_count=("order_id", "nunique"),
            first_order=("order_purchase_timestamp", "min"),
            last_order=("order_purchase_timestamp", "max"),
        )
        .reset_index()
    )

    # Calculate customer lifespan in months
    customer_metrics["lifespan_days"] = (
        customer_metrics["last_order"] - customer_metrics["first_order"]
    ).dt.total_seconds() / 86400

    # Convert to months (minimum 1 month to avoid division by zero)
    customer_metrics["lifespan_months"] = (
        customer_metrics["lifespan_days"] / 30.44
    ).clip(lower=1)

    # Calculate order interval (average days between orders)
    customer_metrics["avg_order_interval_days"] = (
        customer_metrics["lifespan_days"] / (customer_metrics["order_count"] - 1).clip(lower=1)
    )
    customer_metrics["avg_order_interval_months"] = (
        customer_metrics["avg_order_interval_days"] / 30.44
    ).clip(lower=0.1)

    # Merge RFM segments
    customer_metrics = customer_metrics.merge(
        rfm[["customer_unique_id", "rfm_segment"]],
        on="customer_unique_id",
        how="left"
    )

    # Calculate CLV per customer
    # CLV = avg_order_value × (12 / avg_order_interval_months) × avg_order_interval_months
    # Simplified: CLV = total_spent × (12 / lifespan_months) × lifespan_months / 12
    # Which equals: CLV = total_spent × (1 + lifespan_months × churn_rate)
    # Where churn_rate = 1 / lifespan_months (simplified)
    # Final formula: CLV = total_spent × (1 + lifespan_months × (1/lifespan_months))
    # = total_spent × 2 (rough estimate, customer will return at least once more)

    # More realistic formula: CLV = avg_order_value × purchase_frequency_annual × customer_lifespan_years
    customer_metrics["avg_order_value"] = customer_metrics["total_spent"] / customer_metrics["order_count"]
    customer_metrics["purchase_frequency_annual"] = 12 / customer_metrics["avg_order_interval_months"].clip(lower=1)
    customer_metrics["customer_lifespan_years"] = customer_metrics["lifespan_months"] / 12

    # CLV = avg_order_value × purchase_frequency_annual × customer_lifespan_years
    customer_metrics["clv"] = (
        customer_metrics["avg_order_value"] * customer_metrics["purchase_frequency_annual"] * customer_metrics["customer_lifespan_years"]
    ).round(2)

    # Aggregate by RFM segment
    result = (
        customer_metrics.groupby("rfm_segment")
        .agg(
            avg_clv=("clv", "mean"),
            num_customers=("customer_unique_id", "count"),
            total_revenue=("total_spent", "sum"),
            avg_frequency=("order_count", "mean"),
            avg_monetary=("total_spent", "mean"),
            avg_order_interval_months=("avg_order_interval_months", "mean"),
        )
        .reset_index()
    )

    result["avg_clv"] = result["avg_clv"].round(2)
    result["total_revenue"] = result["total_revenue"].round(2)
    result["avg_frequency"] = result["avg_frequency"].round(2)
    result["avg_monetary"] = result["avg_monetary"].round(2)
    result["avg_order_interval_months"] = result["avg_order_interval_months"].round(2)

    result = result.sort_values("avg_clv", ascending=False).reset_index(drop=True)
    return result
