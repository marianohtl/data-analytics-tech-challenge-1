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
from .logistics_sla import (
    delay_rate_by_state,
    sla_performance_by_state,
)
from .behavior_payments import (
    payment_method_distribution,
    rfm_segments,
    repeat_purchase_rate,
)
from .customer_satisfaction import (
    avg_review_by_category,
    review_score_distribution,
    churn_risk_by_state,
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


def generate_logistics_summary(df: pd.DataFrame) -> dict[str, Any]:
    """
    Resumo executivo de logística e SLA.

    Retorna um dicionário com:
        - avg_total_lead_time_days: tempo médio de entrega
        - delay_rate_pct: percentual de pedidos atrasados
        - best_state: estado com menor taxa de atraso
        - worst_state: estado com maior taxa de atraso
        - top_delay_category: categoria com maior lead time
        - avg_review_score_delayed: nota média de pedidos atrasados
        - avg_review_score_on_time: nota média de pedidos no prazo
    """
    state_perf = sla_performance_by_state(df)
    delay_by_state = delay_rate_by_state(df)

    avg_total_lead_time = round(float(df["total_lead_time_days"].mean()), 2) if not df.empty else None
    total_delayed = df["is_delayed"].sum() if not df.empty else 0
    delay_rate = round(float(total_delayed / len(df) * 100), 2) if not df.empty else 0

    best_state = state_perf.iloc[0]["uf"] if not state_perf.empty and len(state_perf) > 0 else None
    worst_state = state_perf.iloc[-1]["uf"] if not state_perf.empty and len(state_perf) > 0 else None

    # Top delay category by avg lead time
    from .logistics_sla import avg_lead_time_by_category
    lead_by_cat = avg_lead_time_by_category(df)
    top_delay_category = lead_by_cat.iloc[0]["category"] if not lead_by_cat.empty else None

    # Review scores by delay status
    delayed_reviews = df[df["is_delayed"]]["review_score"].mean() if not df.empty else None
    on_time_reviews = df[~df["is_delayed"]]["review_score"].mean() if not df.empty else None

    return {
        "avg_total_lead_time_days": avg_total_lead_time,
        "delay_rate_pct": delay_rate,
        "best_state": best_state,
        "worst_state": worst_state,
        "top_delay_category": top_delay_category,
        "avg_review_score_delayed": round(float(delayed_reviews), 2) if delayed_reviews is not None else None,
        "avg_review_score_on_time": round(float(on_time_reviews), 2) if on_time_reviews is not None else None,
    }


def generate_behavior_summary(df: pd.DataFrame) -> dict[str, Any]:
    """
    Resumo executivo de comportamento e pagamentos.

    Retorna um dicionário com:
        - payment_methods: lista ordenada por volume
        - rfm_distribution: contagem por segmento RFM
        - repeat_purchase_rate: taxa de recompra
        - avg_customer_lifetime_value: valor médio de vida do cliente
    """
    # Payment methods
    payment_dist = payment_method_distribution(df)
    payment_methods = []
    if not payment_dist.empty:
        for _, row in payment_dist.iterrows():
            payment_methods.append({
                "payment_type": row["payment_type"],
                "order_count": int(row["order_count"]),
                "pct_of_total": float(row["pct_of_total"]),
            })

    # RFM distribution
    rfm = rfm_segments(df)
    rfm_distribution = {}
    if not rfm.empty:
        rfm_distribution = rfm["rfm_segment"].value_counts().to_dict()

    # Repeat purchase rate
    repeat = repeat_purchase_rate(df)
    avg_repeat_rate = round(float(repeat["repeat_rate_pct"].mean()), 2) if not repeat.empty else 0

    # Average customer lifetime value
    avg_clv = round(float(df["payment_value"].mean()), 2) if not df.empty else 0

    return {
        "payment_methods": payment_methods,
        "rfm_distribution": rfm_distribution,
        "repeat_purchase_rate": avg_repeat_rate,
        "avg_customer_lifetime_value": avg_clv,
    }


def generate_satisfaction_summary(df: pd.DataFrame) -> dict[str, Any]:
    """
    Resumo executivo de satisfação do cliente.

    Retorna um dicionário com:
        - avg_review_score: nota média de avaliações
        - nps_approx: NPS aproximado (%promotores - %detratores)
        - top_category_satisfaction: categoria com melhor nota
        - worst_category_satisfaction: categoria com pior nota
        - negative_review_rate: percentual de reviews negativos
        - churn_risk_states: top 3 estados com maior risco de churn
    """
    score_dist = review_score_distribution(df)
    cat_review = avg_review_by_category(df)
    churn_risk = churn_risk_by_state(df)

    avg_score = round(float(df["review_score"].mean()), 2) if not df.empty else None

    # NPS approximation: %promoters (score 4-5) - %detractors (score 1-2)
    if not df.empty:
        total = len(df)
        promoters = len(df[df["review_score"] >= 4])
        detractors = len(df[df["review_score"] <= 2])
        nps_approx = round(float((promoters - detractors) / total * 100), 2)
    else:
        nps_approx = None

    # Top and worst category
    top_cat = cat_review.iloc[0]["category"] if not cat_review.empty else None
    worst_cat = cat_review.iloc[-1]["category"] if not cat_review.empty else None

    # Negative review rate
    if not df.empty:
        negative_rate = round(float(df["is_negative_review"].sum() / len(df) * 100), 2)
    else:
        negative_rate = None

    # Top 3 churn risk states
    churn_states = []
    if not churn_risk.empty:
        for _, row in churn_risk.head(3).iterrows():
            churn_states.append({
                "uf": row["uf"],
                "churn_risk_score": float(row["churn_risk_score"]),
            })

    return {
        "avg_review_score": avg_score,
        "nps_approx": nps_approx,
        "top_category_satisfaction": top_cat,
        "worst_category_satisfaction": worst_cat,
        "negative_review_rate": negative_rate,
        "churn_risk_states": churn_states,
    }


def generate_opportunities_summary(df: pd.DataFrame) -> dict[str, Any]:
    """
    Resumo executivo de oportunidades e recomendação.

    Retorna um dicionário com:
        - top_opportunity_routes: top 5 rotas críticas de frete
        - top_opportunity_sellers: top 5 sellers por NPS e volume
        - category_quadrant_distribution: contagem de categorias por quadrante
        - avg_freight_optimization_potential: % potencial de economia em frete
        - high_potential_states: top 3 UFs por score de oportunidade
        - pricing_recommendations: contagem de categorias por tipo de estratégia
    """
    from .opportunities import (
        freight_optimization_routes,
        seller_prioritization,
        category_performance_matrix,
        pricing_strategy_by_category,
        state_opportunity_score,
    )

    routes = freight_optimization_routes(df)
    sellers = seller_prioritization(df)
    matrix = category_performance_matrix(df)
    pricing = pricing_strategy_by_category(df)
    state_scores = state_opportunity_score(df)

    # Top 5 routes with highest delay_rate and revenue
    top_routes = []
    if not routes.empty:
        # Combined score: delay_rate_pct * total_revenue
        routes["combined"] = routes["delay_rate_pct"] * routes["total_revenue"]
        top_routes_df = routes.sort_values("combined", ascending=False).head(5)
        for _, row in top_routes_df.iterrows():
            top_routes.append({
                "route": row["route"],
                "delay_rate_pct": float(row["delay_rate_pct"]),
                "total_revenue": float(row["total_revenue"]),
            })

    # Top 5 sellers by NPS and volume
    top_sellers_list = []
    if not sellers.empty:
        for _, row in sellers.head(5).iterrows():
            top_sellers_list.append({
                "seller_id": row["seller_id"],
                "nps_score": float(row["nps_score"]),
                "total_revenue": float(row["total_revenue"]),
                "order_count": int(row["order_count"]),
            })

    # Category quadrant distribution
    quadrant_dist = {}
    if not matrix.empty:
        quadrant_dist = matrix["quadrant"].value_counts().to_dict()

    # Avg freight optimization potential: mean freight_pct of top 5 delay routes
    avg_freight_opt = None
    if not routes.empty:
        # Compute freight_pct and delay_rate per route from raw data
        route_stats = (
            df.groupby(["seller_state", "customer_state"], dropna=False)
            .agg(
                total_freight=("freight_value", "sum"),
                total_revenue=("total_revenue", "sum"),
                delayed_orders=("is_delayed", lambda x: x.sum()),
                order_count=("order_id", "nunique"),
            )
            .reset_index()
        )
        route_stats["freight_pct"] = (
            route_stats["total_freight"] / route_stats["total_revenue"] * 100
        )
        route_stats["delay_rate_pct"] = (
            route_stats["delayed_orders"] / route_stats["order_count"] * 100
        )
        route_stats = route_stats.drop(columns=["delayed_orders", "order_count",
                                                "total_freight", "total_revenue"])
        top_5_delay = route_stats.sort_values("delay_rate_pct", ascending=False).head(5)
        avg_freight_opt = round(float(top_5_delay["freight_pct"].mean()), 2)

    # Top 3 states by opportunity score
    high_potential = []
    if not state_scores.empty:
        for _, row in state_scores.head(3).iterrows():
            high_potential.append({
                "uf": row["uf"],
                "opportunity_score": float(row["opportunity_score"]),
            })

    # Pricing recommendations by strategy type
    pricing_recs = {}
    if not pricing.empty:
        pricing_recs = pricing["recommended_action"].value_counts().to_dict()

    return {
        "top_opportunity_routes": top_routes,
        "top_opportunity_sellers": top_sellers_list,
        "category_quadrant_distribution": quadrant_dist,
        "avg_freight_optimization_potential": avg_freight_opt,
        "high_potential_states": high_potential,
        "pricing_recommendations": pricing_recs,
    }


def format_for_presentation(summary: dict[str, Any]) -> str:
    """
    Formata o resumo executivo em texto legível para investidores.

    Suporta seções de crescimento, logística, comportamento e satisfação.

    Sem jargões técnicos — linguagem de negócios.
    """
    lines = []
    lines.append("=" * 60)
    lines.append("       RELATÓRIO EXECUTIVO — PERFORMANCE COMERCIAL")
    lines.append("=" * 60)
    lines.append("")

    # ---- Growth section ----
    total_rev = summary.get("total_revenue")
    total_orders = summary.get("total_orders")
    avg_ticket = summary.get("avg_ticket_overall")

    if total_rev is not None:
        lines.append("RECEITA E VOLUMES")
        lines.append("-" * 40)
        lines.append(f"  Receita total:          R$ {total_rev:,.2f}")
        lines.append(f"  Total de pedidos:       {total_orders:,}" if total_orders else "  Total de pedidos:       N/A")
        lines.append(f"  Ticket médio:           R$ {avg_ticket:,.2f}" if avg_ticket else "  Ticket médio:           N/A")
        lines.append("")

    best = summary.get("best_month")
    worst = summary.get("worst_month")
    if best and worst:
        lines.append("DESEMPENHO MENSAL")
        lines.append("-" * 40)
        lines.append(f"  Melhor mês:             {best}")
        lines.append(f"  Pior mês:               {worst}")
        lines.append("")

    growth = summary.get("revenue_growth_mom")
    if growth is not None:
        direction = "crescimento" if growth > 0 else "redução"
        lines.append("TENDÊNCIA DE CRESCIMENTO")
        lines.append("-" * 40)
        lines.append(f"  Variação última mês:    {growth:+.2f}% ({direction})")
        lines.append("")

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

    # ---- Logistics section ----
    if "avg_total_lead_time_days" in summary:
        lines.append("DESEMPENHO LOGÍSTICO")
        lines.append("-" * 40)
        alt = summary.get("avg_total_lead_time_days")
        if alt is not None:
            lines.append(f"  Lead time médio:        {alt} dias")
        else:
            lines.append("  Lead time médio:        N/A")

        delay = summary.get("delay_rate_pct")
        if delay is not None:
            lines.append(f"  Taxa de atraso:         {delay}%")
        else:
            lines.append("  Taxa de atraso:         N/A")

        best_s = summary.get("best_state")
        worst_s = summary.get("worst_state")
        if best_s and worst_s:
            lines.append(f"  Melhor estado:          {best_s}")
            lines.append(f"  Pior estado:            {worst_s}")

        top_d = summary.get("top_delay_category")
        if top_d:
            lines.append(f"  Categoria mais lenta:   {top_d}")
        lines.append("")

    # ---- Behavior section ----
    if "payment_methods" in summary:
        lines.append("COMPORTAMENTO DO CLIENTE")
        lines.append("-" * 40)

        payment_methods = summary.get("payment_methods", [])
        if payment_methods:
            lines.append(f"  Método mais usado:      {payment_methods[0]['payment_type']}")

        rfm = summary.get("rfm_distribution", {})
        if rfm:
            champions = rfm.get("Champions", 0)
            lines.append(f"  Clientes campeões:      {champions}")

        rpr = summary.get("repeat_purchase_rate")
        if rpr is not None:
            lines.append(f"  Taxa de recompra:       {rpr}%")

        clv = summary.get("avg_customer_lifetime_value")
        if clv is not None:
            lines.append(f"  Valor médio por pedido: R$ {clv:,.2f}")
        lines.append("")

    # ---- Satisfaction section ----
    if "avg_review_score" in summary:
        lines.append("SATISFAÇÃO DO CLIENTE")
        lines.append("-" * 40)

        avg_score = summary.get("avg_review_score")
        if avg_score is not None:
            lines.append(f"  Nota média:             {avg_score}/5.0")
        else:
            lines.append("  Nota média:             N/A")

        nps = summary.get("nps_approx")
        if nps is not None:
            lines.append(f"  NPS aproximado:         {nps}")
        else:
            lines.append("  NPS aproximado:         N/A")

        neg_rate = summary.get("negative_review_rate")
        if neg_rate is not None:
            lines.append(f"  Reviews negativos:      {neg_rate}%")

        top_sat = summary.get("top_category_satisfaction")
        worst_sat = summary.get("worst_category_satisfaction")
        if top_sat and worst_sat:
            lines.append(f"  Categoria melhor:       {top_sat}")
            lines.append(f"  Categoria pior:         {worst_sat}")

        churn_states = summary.get("churn_risk_states", [])
        if churn_states:
            lines.append(f"  Estado com maior risco: {churn_states[0]['uf']}")
        lines.append("")

    # ---- Opportunities section ----
    if "top_opportunity_routes" in summary:
        lines.append("OPORTUNIDADES E RECOMENDAÇÕES")
        lines.append("-" * 40)

        # Critical routes for freight optimization
        top_routes = summary.get("top_opportunity_routes", [])
        if top_routes:
            lines.append("  Rotas críticas para otimização de frete:")
            for route in top_routes[:3]:
                lines.append(
                    f"    - {route['route']}: "
                    f"atraso {route['delay_rate_pct']}%, "
                    f"receita R$ {route['total_revenue']:,.2f}"
                )

        # Priority sellers for partnership
        top_sellers = summary.get("top_opportunity_sellers", [])
        if top_sellers:
            lines.append("  Sellers prioritários para parceria:")
            for seller in top_sellers[:3]:
                lines.append(
                    f"    - {seller['seller_id']}: "
                    f"NPS {seller['nps_score']}, "
                    f"receita R$ {seller['total_revenue']:,.2f}"
                )

        # Category distribution by quadrant
        quadrant_dist = summary.get("category_quadrant_distribution", {})
        if quadrant_dist:
            lines.append("  Distribuição de categorias por desempenho:")
            for quadrant, count in quadrant_dist.items():
                lines.append(f"    - {quadrant}: {count} categoria(s)")

        # Pricing recommendations
        pricing_recs = summary.get("pricing_recommendations", {})
        if pricing_recs:
            lines.append("  Recomendações de precificação:")
            for action, count in pricing_recs.items():
                lines.append(f"    - {action}: {count} categoria(s)")

        # High potential states
        high_pot = summary.get("high_potential_states", [])
        if high_pot:
            lines.append("  Estados com maior potencial:")
            for state in high_pot[:3]:
                lines.append(f"    - {state['uf']}: score {state['opportunity_score']}")

        lines.append("")

    lines.append("=" * 60)
    lines.append("  Relatório gerado automaticamente. Para detalhes, consulte")
    lines.append("  a análise completa por categoria e região.")
    lines.append("=" * 60)

    return "\n".join(lines)
