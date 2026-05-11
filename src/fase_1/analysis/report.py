"""
Resumo executivo e top performers — relatório para investidores.

Funções que consolidam métricas e insights de negócio a partir dos
datasets derivados, com linguagem executiva (sem jargões técnicos).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .growth_revenue import (
    average_ticket_trend,
    monthly_order_evolution,
    revenue_by_category,
    revenue_by_state,
    top_products,
    top_sellers,
)


def generate_executive_summary(df: pd.DataFrame) -> dict[str, Any]:
    """
    Calcula métricas resumidas para relatório executivo.

    Retorna um dicionário com:
        - total_orders: total de pedidos únicos
        - total_revenue: receita total
        - avg_ticket_overall: ticket médio geral
        - best_month: mês com maior receita
        - worst_month: mês com menor receita
        - top_category: categoria com maior receita
        - top_state: estado com maior receita
        - revenue_growth_mom: variação percentual mês a mês (última observação)
    """
    # Monthly evolution for time-based metrics
    monthly = monthly_order_evolution(df)
    total_orders = int(df["order_id"].nunique())
    total_revenue = round(float(df["total_revenue"].sum()), 2)
    avg_ticket_overall = round(float(df["total_revenue"].mean()), 2)

    # Best and worst month by revenue
    best_month = monthly.loc[monthly["total_revenue"].idxmax(), "month_key"] if not monthly.empty else None
    worst_month = monthly.loc[monthly["total_revenue"].idxmin(), "month_key"] if not monthly.empty else None

    # Top category and state
    cat_rev = revenue_by_category(df)
    top_category = cat_rev.iloc[0]["category"] if not cat_rev.empty else None

    state_rev = revenue_by_state(df)
    top_state = state_rev.iloc[0]["uf"] if not state_rev.empty else None

    # Revenue growth month-over-month (last two months)
    revenue_growth_mom = None
    if len(monthly) >= 2:
        last_two = monthly.tail(2)
        prev_rev = last_two.iloc[0]["total_revenue"]
        curr_rev = last_two.iloc[1]["total_revenue"]
        if prev_rev > 0:
            revenue_growth_mom = round(((curr_rev - prev_rev) / prev_rev) * 100, 2)

    return {
        "total_orders": total_orders,
        "total_revenue": total_revenue,
        "avg_ticket_overall": avg_ticket_overall,
        "best_month": best_month,
        "worst_month": worst_month,
        "top_category": top_category,
        "top_state": top_state,
        "revenue_growth_mom": revenue_growth_mom,
    }


def get_top_performers(df: pd.DataFrame, n: int = 10) -> dict[str, list[dict[str, Any]]]:
    """
    Retorna listas de top performers por produto, seller e estado.

    Retorna um dicionário com:
        - top_products: lista de dicionários (product_id, category, revenue, order_count)
        - top_sellers: lista de dicionários (seller_id, seller_state, revenue, order_count, avg_delivery_time)
        - top_states: lista de dicionários (uf, revenue, order_count, pct_of_total)
    """
    # Top products
    prod_df = top_products(df, n=n)
    top_products_list = prod_df.to_dict(orient="records") if not prod_df.empty else []

    # Top sellers
    seller_df = top_sellers(df, n=n)
    top_sellers_list = seller_df.to_dict(orient="records") if not seller_df.empty else []

    # Top states
    state_df = revenue_by_state(df).head(n)
    top_states_list = state_df.to_dict(orient="records") if not state_df.empty else []

    return {
        "top_products": top_products_list,
        "top_sellers": top_sellers_list,
        "top_states": top_states_list,
    }


def format_for_presentation(summary: dict[str, Any]) -> str:
    """
    Formata o resumo executivo em texto legível para investidores.

    Sem jargões técnicos — linguagem de negócios.
    """
    lines = []
    lines.append("=" * 60)
    lines.append("       RELATÓRIO EXECUTIVO — PERFORMANCE COMERCIAL")
    lines.append("=" * 60)
    lines.append("")

    # Revenue summary
    total_rev = summary.get("total_revenue", 0)
    total_orders = summary.get("total_orders", 0)
    avg_ticket = summary.get("avg_ticket_overall", 0)

    lines.append("RECEITA E VOLUMES")
    lines.append("-" * 40)
    lines.append(f"  Receita total:          R$ {total_rev:,.2f}")
    lines.append(f"  Total de pedidos:       {total_orders:,}")
    lines.append(f"  Ticket médio:           R$ {avg_ticket:,.2f}")
    lines.append("")

    # Monthly performance
    best = summary.get("best_month")
    worst = summary.get("worst_month")
    if best and worst:
        lines.append("DESEMPENHO MENSAL")
        lines.append("-" * 40)
        lines.append(f"  Melhor mês:             {best}")
        lines.append(f"  Pior mês:               {worst}")
        lines.append("")

    # Growth
    growth = summary.get("revenue_growth_mom")
    if growth is not None:
        direction = "crescimento" if growth > 0 else "redução"
        lines.append("TENDÊNCIA DE CRESCIMENTO")
        lines.append("-" * 40)
        lines.append(f"  Variação última mês:    {growth:+.2f}% ({direction})")
        lines.append("")

    # Top category and state
    top_cat = summary.get("top_category")
    top_st = summary.get("top_state")
    if top_cat or top_st:
        lines.append("PRINCIPAIS FONTES DE RECEITA")
        lines.append("-" * 40)
        if top_cat:
            lines.append(f"  Categoria líder:        {top_cat}")
        if top_st:
            lines.append(f"  Estado líder:           {top_st}")
        lines.append("")

    lines.append("=" * 60)
    lines.append("  Relatório gerado automaticamente. Para detalhes, consulte")
    lines.append("  a análise completa por categoria e região.")
    lines.append("=" * 60)

    return "\n".join(lines)
