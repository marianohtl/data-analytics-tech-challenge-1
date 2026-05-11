"""
Análise de oportunidades e recomendação — módulo para investidores.

Funções que operam sobre o dataset `opportunities.parquet` para gerar:
- Rotas críticas de frete
- Oportunidades de cross-sell
- Estratégias de precificação
- Priorização e classificação de sellers
- Scores de oportunidade por estado
- Matriz de performance por categoria
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_opportunities_data(processed_dir: str = "data/processed") -> pd.DataFrame:
    """
    Carrega o dataset de oportunidades.

    Args:
        processed_dir: diretório onde os parquet processados estão armazenados.

    Returns:
        DataFrame com colunas definidas em data/processed/README.md.
    """
    filepath = Path(processed_dir) / "opportunities.parquet"
    if not filepath.exists():
        raise FileNotFoundError(f"Parquet not found: {filepath}")
    return pd.read_parquet(filepath, engine="pyarrow")


def freight_optimization_routes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identifica rotas críticas de frete (seller_state → customer_state).

    Colunas de saída:
        route, order_count, avg_freight_value, avg_delivery_time_days,
        delay_rate_pct, total_revenue
    """
    if df.empty:
        return pd.DataFrame(
            columns=["route", "order_count", "avg_freight_value",
                     "avg_delivery_time_days", "delay_rate_pct", "total_revenue"]
        )

    result = (
        df.groupby(["seller_state", "customer_state"], dropna=False)
        .agg(
            order_count=("order_id", "nunique"),
            avg_freight_value=("freight_value", "mean"),
            avg_delivery_time_days=("seller_avg_delivery_time", "mean"),
            delayed_orders=("is_delayed", lambda x: x.sum()),
            total_revenue=("total_revenue", "sum"),
        )
        .reset_index()
    )

    result["route"] = (
        result["seller_state"] + " \u2192 " + result["customer_state"]
    )
    result["delay_rate_pct"] = (
        result["delayed_orders"] / result["order_count"] * 100
    ).round(2)

    result = result.drop(columns=["delayed_orders", "seller_state", "customer_state"])
    result = result.sort_values("delay_rate_pct", ascending=False).reset_index(drop=True)
    result["avg_freight_value"] = result["avg_freight_value"].round(2)
    result["avg_delivery_time_days"] = result["avg_delivery_time_days"].round(2)
    result["total_revenue"] = result["total_revenue"].round(2)
    return result


def cross_sell_opportunities(df: pd.DataFrame) -> pd.DataFrame:
    """
    Oportunidades de cross-sell por categoria.

    Colunas de saída:
        category, avg_revenue, avg_order_count, avg_review_score,
        revenue_potential_score
    """
    if df.empty:
        return pd.DataFrame(
            columns=["category", "avg_revenue", "avg_order_count",
                     "avg_review_score", "revenue_potential_score"]
        )

    result = (
        df.groupby("product_category_name_pt", dropna=False)
        .agg(
            avg_revenue=("total_revenue", "mean"),
            avg_order_count=("seller_order_count", "mean"),
            delayed_orders=("is_delayed", lambda x: x.sum()),
            avg_review_score=("review_score", "mean"),
        )
        .reset_index()
        .rename(columns={"product_category_name_pt": "category"})
    )

    # avg_delay_rate as decimal (0-1) for the composite formula
    delay_rate_decimal = (
        result["delayed_orders"] / result["avg_order_count"]
    )

    max_avg_revenue = result["avg_revenue"].max()
    max_delay_decimal = delay_rate_decimal.max()

    result["revenue_potential_score"] = (
        (result["avg_revenue"] / max_avg_revenue) * 0.4
        + ((1 - delay_rate_decimal) * max_delay_decimal) * 0.3
        + (result["avg_review_score"] / 5) * 0.3
    ).round(2)

    result = result.drop(columns=["delayed_orders"])
    result = result.sort_values("revenue_potential_score", ascending=False).reset_index(drop=True)
    result["avg_revenue"] = result["avg_revenue"].round(2)
    result["avg_order_count"] = result["avg_order_count"].round(2)
    result["avg_review_score"] = result["avg_review_score"].round(2)
    return result


def _classify_pricing(avg_review_score: float, avg_freight_pct: float,
                      avg_delay_rate: float, avg_price: float,
                      price_median: float) -> str:
    """Classifica estratégia de precificação com base em regras de negócio."""
    if avg_review_score >= 4 and avg_freight_pct < 15:
        return "premium"
    if avg_delay_rate > 30:
        return "volume"
    if avg_price < price_median:
        return "competitive"
    return "review"


def pricing_strategy_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estratégias de precificação por categoria.

    Colunas de saída:
        category, avg_price, avg_freight_pct, avg_review_score,
        avg_delay_rate, revenue_per_order, recommended_action
    """
    if df.empty:
        return pd.DataFrame(
            columns=["category", "avg_price", "avg_freight_pct",
                     "avg_review_score", "avg_delay_rate",
                     "revenue_per_order", "recommended_action"]
        )

    result = (
        df.groupby("product_category_name_pt", dropna=False)
        .agg(
            avg_price=("price", "mean"),
            delayed_orders=("is_delayed", lambda x: x.sum()),
            order_count=("order_id", "nunique"),
            avg_review_score=("review_score", "mean"),
            total_revenue=("total_revenue", "sum"),
            total_freight=("freight_value", "sum"),
        )
        .reset_index()
        .rename(columns={"product_category_name_pt": "category"})
    )

    result["avg_freight_pct"] = (
        result["total_freight"] / result["total_revenue"] * 100
    ).round(2)
    result["avg_delay_rate"] = (
        result["delayed_orders"] / result["order_count"] * 100
    ).round(2)
    result["revenue_per_order"] = (
        result["total_revenue"] / result["order_count"]
    ).round(2)

    result = result.drop(columns=["delayed_orders", "order_count",
                                  "total_revenue", "total_freight"])

    price_median = result["avg_price"].median()
    result["recommended_action"] = result.apply(
        lambda row: _classify_pricing(
            row["avg_review_score"], row["avg_freight_pct"],
            row["avg_delay_rate"], row["avg_price"], price_median
        ), axis=1
    )

    result = result.sort_values("revenue_per_order", ascending=False).reset_index(drop=True)
    result["avg_price"] = result["avg_price"].round(2)
    result["avg_review_score"] = result["avg_review_score"].round(2)
    return result


def pricing_strategy_by_state(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estratégias de precificação por estado (UF do cliente).

    Colunas de saída:
        uf, avg_price, avg_freight_pct, avg_review_score,
        avg_delay_rate, order_count, recommended_action
    """
    if df.empty:
        return pd.DataFrame(
            columns=["uf", "avg_price", "avg_freight_pct", "avg_review_score",
                     "avg_delay_rate", "order_count", "recommended_action"]
        )

    result = (
        df.groupby("customer_state", dropna=False)
        .agg(
            avg_price=("price", "mean"),
            delayed_orders=("is_delayed", lambda x: x.sum()),
            order_count=("order_id", "nunique"),
            avg_review_score=("review_score", "mean"),
            total_revenue=("total_revenue", "sum"),
            total_freight=("freight_value", "sum"),
        )
        .reset_index()
        .rename(columns={"customer_state": "uf"})
    )

    result["avg_freight_pct"] = (
        result["total_freight"] / result["total_revenue"] * 100
    ).round(2)
    result["avg_delay_rate"] = (
        result["delayed_orders"] / result["order_count"] * 100
    ).round(2)

    result = result.drop(columns=["delayed_orders", "total_revenue", "total_freight"])

    price_median = result["avg_price"].median()
    result["recommended_action"] = result.apply(
        lambda row: _classify_pricing(
            row["avg_review_score"], row["avg_freight_pct"],
            row["avg_delay_rate"], row["avg_price"], price_median
        ), axis=1
    )

    result = result.sort_values("order_count", ascending=False).reset_index(drop=True)
    result["avg_price"] = result["avg_price"].round(2)
    result["avg_review_score"] = result["avg_review_score"].round(2)
    return result


def seller_prioritization(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sellers priorizados para investimento/parceria.

    Colunas de saída:
        seller_id, seller_state, avg_delivery_time, avg_review_score,
        order_count, total_revenue, nps_score, priority_rank
    """
    if df.empty:
        return pd.DataFrame(
            columns=["seller_id", "seller_state", "avg_delivery_time",
                     "avg_review_score", "order_count", "total_revenue",
                     "nps_score", "priority_rank"]
        )

    # Calculate NPS components per order
    df_work = df.copy()
    df_work["is_promoter"] = (df_work["review_score"] >= 4).astype(int)
    df_work["is_detractor"] = (df_work["review_score"] <= 2).astype(int)

    result = (
        df_work.groupby("seller_id", dropna=False)
        .agg(
            seller_state=("seller_state", "first"),
            avg_delivery_time=("seller_avg_delivery_time", "mean"),
            avg_review_score=("review_score", "mean"),
            order_count=("order_id", "nunique"),
            total_revenue=("total_revenue", "sum"),
            promoters=("is_promoter", "sum"),
            detractors=("is_detractor", "sum"),
        )
        .reset_index()
    )

    result["nps_score"] = (
        result["promoters"] / result["order_count"] * 100
        - result["detractors"] / result["order_count"] * 100
    ).round(2)

    result = result.drop(columns=["promoters", "detractors"])
    result = result.sort_values(
        ["nps_score", "avg_delivery_time"],
        ascending=[False, True]
    ).reset_index(drop=True)

    result["priority_rank"] = range(1, len(result) + 1)
    result["avg_delivery_time"] = result["avg_delivery_time"].round(2)
    result["avg_review_score"] = result["avg_review_score"].round(2)
    result["total_revenue"] = result["total_revenue"].round(2)
    return result


def seller_tiers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Classificação de sellers em tiers (Platinum/Gold/Silver/Bronze).

    Colunas de saída:
        seller_id, seller_state, total_revenue, avg_review_score,
        avg_delivery_time, tier
    """
    if df.empty:
        return pd.DataFrame(
            columns=["seller_id", "seller_state", "total_revenue",
                     "avg_review_score", "avg_delivery_time", "tier"]
        )

    # Calculate NPS components per order
    df_work = df.copy()
    df_work["is_promoter"] = (df_work["review_score"] >= 4).astype(int)
    df_work["is_detractor"] = (df_work["review_score"] <= 2).astype(int)

    result = (
        df_work.groupby("seller_id", dropna=False)
        .agg(
            seller_state=("seller_state", "first"),
            avg_delivery_time=("seller_avg_delivery_time", "mean"),
            avg_review_score=("review_score", "mean"),
            order_count=("order_id", "nunique"),
            total_revenue=("total_revenue", "sum"),
            promoters=("is_promoter", "sum"),
            detractors=("is_detractor", "sum"),
        )
        .reset_index()
    )

    result["nps_score"] = (
        result["promoters"] / result["order_count"] * 100
        - result["detractors"] / result["order_count"] * 100
    ).round(2)

    delivery_time_median = result["avg_delivery_time"].median()

    def _assign_tier(row):
        if row["nps_score"] >= 50 and row["avg_delivery_time"] <= delivery_time_median:
            return "Platinum"
        if row["nps_score"] >= 30 or row["avg_delivery_time"] <= delivery_time_median:
            return "Gold"
        if row["nps_score"] >= 0:
            return "Silver"
        return "Bronze"

    result["tier"] = result.apply(_assign_tier, axis=1)
    result = result.drop(columns=["promoters", "detractors", "order_count", "nps_score"])
    result = result.sort_values("total_revenue", ascending=False).reset_index(drop=True)
    result["avg_delivery_time"] = result["avg_delivery_time"].round(2)
    result["avg_review_score"] = result["avg_review_score"].round(2)
    result["total_revenue"] = result["total_revenue"].round(2)
    return result


def state_opportunity_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Score de oportunidade por UF do cliente.

    Colunas de saída:
        uf, market_size, avg_delay_rate, avg_review_score,
        freight_efficiency, opportunity_score
    """
    if df.empty:
        return pd.DataFrame(
            columns=["uf", "market_size", "avg_delay_rate", "avg_review_score",
                     "freight_efficiency", "opportunity_score"]
        )

    result = (
        df.groupby("customer_state", dropna=False)
        .agg(
            market_size=("order_id", "nunique"),
            delayed_orders=("is_delayed", lambda x: x.sum()),
            avg_review_score=("review_score", "mean"),
            avg_total_revenue=("total_revenue", "mean"),
            avg_freight_value=("freight_value", "mean"),
        )
        .reset_index()
        .rename(columns={"customer_state": "uf"})
    )

    result["avg_delay_rate"] = (
        result["delayed_orders"] / result["market_size"] * 100
    ).round(2)

    result["freight_efficiency"] = (
        result["avg_total_revenue"] / result["avg_freight_value"]
    ).round(2)

    result = result.drop(columns=["delayed_orders", "avg_total_revenue",
                                  "avg_freight_value"])

    max_market_size = result["market_size"].max()
    max_avg_delay_rate_decimal = result["avg_delay_rate"].max() / 100
    max_freight_efficiency = result["freight_efficiency"].max()

    result["opportunity_score"] = (
        (result["market_size"] / max_market_size) * 0.3
        + ((1 - result["avg_delay_rate"] / 100) * max_avg_delay_rate_decimal) * 0.3
        + (result["avg_review_score"] / 5) * 0.2
        + (result["freight_efficiency"] / max_freight_efficiency) * 0.2
    ).round(2)

    result = result.sort_values("opportunity_score", ascending=False).reset_index(drop=True)
    result["avg_review_score"] = result["avg_review_score"].round(2)
    return result


def category_performance_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Matriz de performance por categoria (Star/Question/Cash Cow/Problem).

    Colunas de saída:
        category, avg_revenue, avg_delay_rate, avg_review_score,
        market_share_pct, quadrant
    """
    if df.empty:
        return pd.DataFrame(
            columns=["category", "avg_revenue", "avg_delay_rate",
                     "avg_review_score", "market_share_pct", "quadrant"]
        )

    total_orders = df["order_id"].nunique()

    result = (
        df.groupby("product_category_name_pt", dropna=False)
        .agg(
            avg_revenue=("total_revenue", "mean"),
            delayed_orders=("is_delayed", lambda x: x.sum()),
            order_count=("order_id", "nunique"),
            avg_review_score=("review_score", "mean"),
        )
        .reset_index()
        .rename(columns={"product_category_name_pt": "category"})
    )

    result["avg_delay_rate"] = (
        result["delayed_orders"] / result["order_count"] * 100
    ).round(2)
    result["market_share_pct"] = (
        result["order_count"] / total_orders * 100
    ).round(2)

    result = result.drop(columns=["delayed_orders", "order_count"])

    revenue_median = result["avg_revenue"].median()
    delay_median = result["avg_delay_rate"].median()

    def _assign_quadrant(row):
        if row["avg_revenue"] > revenue_median and row["avg_delay_rate"] < delay_median:
            return "Star"
        if row["avg_revenue"] > revenue_median and row["avg_delay_rate"] >= delay_median:
            return "Question"
        if row["avg_revenue"] <= revenue_median and row["avg_delay_rate"] < delay_median:
            return "Cash Cow"
        return "Problem"

    result["quadrant"] = result.apply(_assign_quadrant, axis=1)
    result = result.sort_values("avg_revenue", ascending=False).reset_index(drop=True)
    result["avg_review_score"] = result["avg_review_score"].round(2)
    return result
