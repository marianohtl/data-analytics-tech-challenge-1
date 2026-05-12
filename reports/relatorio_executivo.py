# This file is the source of truth for the executive report.
# Convert to notebook: python reports/convert_py_to_nb.py
# Run as script: python reports/relatorio_executivo.py
# Cell markers: # %% [markdown] = markdown cell, # %% = code cell
#
# =============================================================================
# RELATÓRIO EXECUTIVO — PERFORMANCE & OPORTUNIDADES DE CRESCIMENTO
# =============================================================================
#
# Fonte: Brazilian E-Commerce Public Dataset by Olist (2016–2018)
# Pedidos analisados: 99.441 | Receita Total: R$ 16,57 Mi
#
# Como usar:
#   python reports/relatorio_executivo.py          # gera todos os PNGs
#   python reports/convert_py_to_nb.py             # converte .py → .ipynb
#   jupyter nbconvert --to pdf reports/...ipynb    # exporta PDF
#
# Cell markers: # %% [markdown] = markdown, # %% = code
#
# %% [markdown]
# # RELATÓRIO EXECUTIVO — PERFORMANCE & OPORTUNIDADES DE CRESCIMENTO
# ## Olist E-commerce Dataset
# ### Análise de 99.441 pedidos (2016–2018)
#
# **Data:** Maio 2026
# **Fonte dos dados:** Brazilian E-Commerce Public Dataset by Olist (2016–2018)
# **Pedidos analisados:** 99.441
# **Receita Total:** R$ 16,57 Mi

# %% [markdown]
# ## 1. Sumário Executivo
#
# Este relatório apresenta uma análise orientada por dados do desempenho do marketplace Olist em cinco dimensões estratégicas:
#
# 1. **Crescimento & Receita** — tendências mensais, categorias líderes, concentração regional
# 2. **Logística & SLA** — tempos de condução, taxas de atraso, desempenho geográfico
# 3. **Comportamento do Cliente** — preferências de pagamento, segmentação RFM, taxa de recompra
# 4. **Satisfação & Churn** — notas de avaliação, NPS, indicadores de risco de churn
# 5. **Oportunidades Estratégicas** — potencial de cross-sell, tiers de vendedores, otimização de rotas
#
# ### Métricas-Chave

# %%
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
import matplotlib.ticker as ticker
import matplotlib.patches as mpatches
import geopandas as gpd
import json
from pathlib import Path
from datetime import datetime
from IPython.display import Image, display

matplotlib.use("Agg")

def _show_image(path):
    """Display image in notebook, or print path when run as script."""
    try:
        from IPython.display import display, Image
        display(Image(filename=path))
    except ImportError:
        print(f"  Saved: {path}")


# ============================================
# LIMPAR CACHE DE FONTES (evita warnings de font not found)
# ============================================
import os
cache_dir = matplotlib.get_cachedir()
for f in os.listdir(cache_dir):
    if f.startswith("fontlist"):
        try:
            os.remove(os.path.join(cache_dir, f))
        except OSError:
            pass

# ============================================
# CONFIGURAÇÃO DE CORES E FONTES PROFISSIONAIS
# ============================================
FONT_FAMILY = 'Roboto, Arial, Liberation Sans, Nimbus Sans, sans-serif'
rcParams['font.family'] = FONT_FAMILY
rcParams['font.sans-serif'] = ['Roboto', 'Arial', 'Liberation Sans', 'Nimbus Sans']
rcParams['font.size'] = 10
rcParams['axes.titlesize'] = 14
rcParams['axes.labelsize'] = 12
rcParams['xtick.labelsize'] = 10
rcParams['ytick.labelsize'] = 10
rcParams['legend.fontsize'] = 10
rcParams['figure.titlesize'] = 16

COLOR_PALETTE = [
    '#F23064',
    '#BF3B5E',
    '#8C8C8C',
    '#404040',
    '#262626',
    '#F25C84',
    '#D94D6E',
    '#A6A6A6',
    '#595959',
    '#3D3D3D',
]

custom_cmap_discrete = ListedColormap(COLOR_PALETTE)

colors_gradient = ['#F23064', '#BF3B5E', '#8C8C8C', '#404040', '#262626']
custom_cmap_continuous = LinearSegmentedColormap.from_list('custom_gradient',
                                                            colors_gradient,
                                                            N=256)

rcParams['axes.prop_cycle'] = plt.cycler(color=COLOR_PALETTE)

# ============================================
# CONFIGURAÇÃO DE TAMANHO A4
# ============================================
SINGLE_PLOT_WIDTH = 6.5
SINGLE_PLOT_HEIGHT = 4.5
rcParams['figure.figsize'] = [SINGLE_PLOT_WIDTH, SINGLE_PLOT_HEIGHT]
rcParams['figure.dpi'] = 150
rcParams['savefig.dpi'] = 300
rcParams['savefig.bbox'] = 'tight'

# ============================================
# ESTILIZAÇÃO ADICIONAL
# ============================================
rcParams['axes.grid'] = True
rcParams['grid.linestyle'] = '--'
rcParams['grid.linewidth'] = 0.5
rcParams['grid.alpha'] = 0.7
rcParams['axes.axisbelow'] = True
rcParams['axes.spines.top'] = False
rcParams['axes.spines.right'] = False
rcParams['axes.spines.left'] = True
rcParams['axes.spines.bottom'] = True
rcParams['legend.frameon'] = True
rcParams['legend.fancybox'] = True
rcParams['legend.shadow'] = False
rcParams['legend.edgecolor'] = '#E0E0E0'
rcParams['legend.borderpad'] = 0.5
rcParams['lines.linewidth'] = 2.0
rcParams['lines.markersize'] = 6
rcParams['pdf.fonttype'] = 42
rcParams['ps.fonttype'] = 42
rcParams['svg.fonttype'] = 'none'
rcParams['path.simplify'] = True
rcParams['path.simplify_threshold'] = 0.1

CORES = COLOR_PALETTE

# ============================================
# CARREGAMENTO DOS DADOS
# ============================================
ANALYSIS_DIR = Path("data/processed/analysis_output")
PROCESSED_DIR = Path("data/processed")


def load_json(filename):
    with open(ANALYSIS_DIR / filename) as f:
        return json.load(f)


exec_summary = load_json("executive_summary.json")
log_summary = load_json("logistics_summary.json")
beh_summary = load_json("behavior_summary.json")
sat_summary = load_json("satisfaction_summary.json")
opp_summary = load_json("opportunities_summary.json")

monthly = pd.DataFrame(load_json("monthly_order_evolution.json"))
cat_rev = pd.DataFrame(load_json("revenue_by_category.json"))
state_rev = pd.DataFrame(load_json("revenue_by_state.json"))
ticket_trend = pd.DataFrame(load_json("average_ticket_trend.json"))

delay_month = pd.DataFrame(load_json("delay_rate_by_month.json"))
delay_state = pd.DataFrame(load_json("delay_rate_by_state.json"))
delay_review = pd.DataFrame(load_json("delay_review_correlation.json"))
lead_time_summary = load_json("lead_time_summary.json")
sla_state = pd.DataFrame(load_json("sla_performance_by_state.json"))

pay_dist = pd.DataFrame(load_json("payment_method_distribution.json"))
rfm = pd.DataFrame(load_json("rfm_segments.json"))
repeat = pd.DataFrame(load_json("repeat_purchase_rate.json"))
retention = pd.DataFrame(load_json("customer_retention_cohort.json"))
installments = pd.DataFrame(load_json("avg_installments_by_method.json"))

score_dist = pd.DataFrame(load_json("review_score_distribution.json"))
cat_review = pd.DataFrame(load_json("avg_review_by_category.json"))
state_review = pd.DataFrame(load_json("avg_review_by_state.json"))
sat_trend = pd.DataFrame(load_json("satisfaction_trend.json"))
complaints = pd.DataFrame(load_json("top_complaints_summary.json"))

cross_sell = pd.DataFrame(load_json("cross_sell_opportunities.json"))
seller_tiers_data = pd.DataFrame(load_json("seller_tiers.json"))
freight_routes = pd.DataFrame(load_json("freight_optimization_routes.json"))
state_opp = pd.DataFrame(load_json("state_opportunity_score.json"))
cat_matrix = pd.DataFrame(load_json("category_performance_matrix.json"))
pricing_cat = pd.DataFrame(load_json("pricing_strategy_by_category.json"))

shapefile = gpd.read_file("data/shapefiles/BrasilUFPolygon.shp")

# ============================================
# DASHBOARD DE MÉTRICAS-CHAVE
# ============================================
fig, axes = plt.subplots(1, 6, figsize=(18, 3))
metrics = [
    (f"R$ {exec_summary['total_revenue'] / 1e6:.2f} Mi", "Receita Total"),
    (f"{exec_summary['total_orders']:,}", "Pedidos"),
    (f"R$ {exec_summary['avg_ticket_overall']:.2f}", "Ticket Médio"),
    (f"{sat_summary['nps_approx']:.0f}", "NPS"),
    (f"{log_summary['avg_total_lead_time_days']:.1f} dias", "Lead Time Mediano"),
    (f"{log_summary['delay_rate_pct']:.1f}%", "Taxa de Atraso"),
]
for ax, (val, label) in zip(axes, metrics):
    ax.text(
        0.5, 0.6, val,
        ha="center", va="center",
        fontsize=20, fontweight="bold",
        color="#1f77b4",
    )
    ax.text(0.5, 0.2, label, ha="center", va="center", fontsize=10, color="#666")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
plt.tight_layout()
plt.savefig("reports/metrics_key.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
_show_image("reports/metrics_key.png")

# %% [markdown]
# ---
#
# ## 2. Crescimento & Receita
#
# A análise de crescimento e receita revela a trajetória da plataforma ao longo do período,
# identificando os principais motores de receita e as categorias com melhor desempenho.

# %% [markdown]
# **Gráfico:** Evolução Mensal de Pedidos e Receita — gráfico de linhas duplo com eixos contrastantes
#
# **Insight:** A receita atingiu o pico em novembro de 2017 (efeito Black Friday). Os pedidos cresceram consistentemente até o final de 2017, depois estabilizaram em 2018. Último mês possui dados parciais.

# %%
fig, ax1 = plt.subplots(figsize=(14, 6))

ax1.plot(
    monthly["month_key"],
    monthly["order_count"],
    "o-",
    color="#2171B5",
    linewidth=2,
    label="Número de Pedidos",
)
ax1.set_xlabel("Mês")
ax1.set_ylabel("Número de Pedidos", color="#2171B5")
ax1.tick_params(axis="y", labelcolor="#2171B5")
ax1.grid(False)

ax2 = ax1.twinx()
ax2.plot(
    monthly["month_key"],
    monthly["total_revenue"] / 1e6,
    "s-",
    color="#E6550D",
    linewidth=2,
    label="Receita (Milhões R$)",
)
ax2.set_ylabel("Receita (Milhões R$)", color="#E6550D")
ax2.tick_params(axis="y", labelcolor="#E6550D")
ax2.grid(False)

# Highlight peak (Nov/2017)
peak_idx = monthly["total_revenue"].idxmax()
ax2.annotate(
    "Pico Nov/2017 (Black Friday)",
    xy=(peak_idx, monthly.loc[peak_idx, "total_revenue"] / 1e6),
    xytext=(0.55, 0.95),
    textcoords="axes fraction",
    fontsize=9,
    color="#E6550D",
    fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="#E6550D"),
    ha="center",
)

# Add footnote for last month (partial data)
last_month = monthly.iloc[-1]
ax1.annotate(
    "Out/2018: dados parciais",
    xy=(monthly["month_key"].iloc[-1], monthly["order_count"].iloc[-1]),
    xytext=(0.55, 0.15),
    textcoords="axes fraction",
    fontsize=8,
    style="italic",
    color="#888",
    ha="center",
)

# Dual legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

plt.title(
    "Evolução Mensal de Pedidos e Receita", fontsize=14, fontweight="bold", pad=15
)
plt.xticks(rotation=45, ha="right")
fig.tight_layout()
plt.savefig(
    "reports/evolucao_mensal.png", dpi=150, bbox_inches="tight", facecolor="white"
)
plt.close()
_show_image("reports/evolucao_mensal.png")

# %% [markdown]
# **Gráfico:** Receita por Categoria de Produto — barras horizontais com gradiente (Top 15)
#
# **Insight:** Beleza & Saúde lidera com R$ 1,5 Mi+ de receita. Relógios & Presentes e Cama/Mesa/Blanheria seguem.

# %%
top15 = cat_rev.head(15).copy()
top15["category_short"] = top15["category"].apply(
    lambda x: x.replace("_", " ").title() if isinstance(x, str) else x
)

fig, ax = plt.subplots(figsize=(12, 9))
revenue_vals = top15["revenue"].values / 1e6
gradient_colors = plt.cm.RdYlGn_r(1 - revenue_vals / revenue_vals.max())
bars = ax.barh(range(len(top15)), revenue_vals, color=gradient_colors, height=0.7)
ax.set_yticks(range(len(top15)))
ax.set_yticklabels(top15["category_short"], fontsize=9)
ax.set_xlabel("Receita (Milhões R$)")
ax.invert_yaxis()
plt.title("Receita por Categoria de Produto (Top 15)", fontsize=14, fontweight="bold")
for bar, val in zip(bars, revenue_vals):
    ax.text(
        bar.get_width() + 0.05,
        bar.get_y() + bar.get_height() / 2,
        f"R$ {val:.1f} Mi",
        va="center",
        fontsize=9,
        fontweight="bold",
    )
fig.tight_layout()
plt.savefig(
    "reports/receita_categoria.png", dpi=150, bbox_inches="tight", facecolor="white"
)
plt.close()
_show_image("reports/receita_categoria.png")

# %% [markdown]
# **Gráfico:** Mapa de calor de Receita por Estado — interpolação IDW sobre geometria dos estados
#
# **Insight:** São Paulo (SP) sozinho responde por ~30% da receita, seguido por Minas Gerais (MG) e Rio de Janeiro (RJ). O mapa de calor revela clusters regionais de concentração de receita.

# %%
# ============================================
# MAPA DE CALOR DE RECEITA POR ESTADO
# ============================================
# Mapa coroplético usando a geometria dos estados (BrasilUFPolygon.shp)
# Cada estado é preenchido com cor proporcional à receita.

gdf = shapefile.copy()
gdf = gdf.to_crs("EPSG:4326")

# Merge revenue data
gdf_rev = gdf.merge(state_rev, left_on="UF", right_on="uf", how="left")
gdf_rev["revenue"] = gdf_rev["revenue"].fillna(0)

fig, ax = plt.subplots(figsize=(14, 10))
gdf_rev.plot(column="revenue", cmap="YlOrRd", linewidth=0.8, ax=ax, edgecolor="black", legend=True, legend_kwds={"label": "Receita (Milhões R$)", "orientation": "vertical"})

# Highlight top 3 states with thicker border
top3_states = state_rev.nlargest(3, "revenue")["uf"].tolist()
for uf in top3_states:
    mask = gdf_rev["UF"] == uf
    gdf_rev[mask].boundary.plot(ax=ax, color="red", linewidth=2.5, zorder=10)

# Add state labels (UF abbreviations)
for _, row in gdf_rev.iterrows():
    centroid = row["geometry"].centroid
    ax.text(
        centroid.x, centroid.y, row["UF"],
        ha="center", va="center", fontsize=7,
        fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#000000", alpha=0.5),
    )

plt.title("Mapa de Calor de Receita por Estado (Brasil)", fontsize=14, fontweight="bold")
ax.set_axis_off()
fig.tight_layout()
plt.savefig("reports/mapa_receita.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
_show_image("reports/mapa_receita.png")

# %% [markdown]
# ---
#
# ## 3. Desempenho Logístico & SLA
#
# A eficiência logística é um dos principais diferenciais competitivos no e-commerce.
# Esta seção analisa os tempos de entrega, taxas de atraso e sua correlação com a
# satisfação do cliente.

# %% [markdown]
# **Gráfico:** Breakdown do Lead Time — barras horizontais (compra → aprovação → envio → entrega)
#
# **Insight:** A etapa mais longa é o envio (9,2 dias em média). A aprovação leva 0,4 dias.

# %%
lt = lead_time_summary
lt_df = pd.DataFrame(
    [
        {
            "Etapa": "Compra → Aprovação",
            "Dias": lt.get("days_purchase_to_approved", {}).get("mean", 0),
        },
        {
            "Etapa": "Aprovação → Envio",
            "Dias": lt.get("days_approved_to_shipped", {}).get("mean", 0),
        },
        {
            "Etapa": "Envio → Entrega",
            "Dias": lt.get("days_shipped_to_delivered", {}).get("mean", 0),
        },
        {
            "Etapa": "Total (Pedido → Entrega)",
            "Dias": lt.get("total_lead_time_days", {}).get("mean", 0),
        },
    ]
).sort_values("Dias", ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(lt_df["Etapa"], lt_df["Dias"], color=CORES[0])
for i, (_, row) in enumerate(lt_df.iterrows()):
    ax.text(row["Dias"] + 0.2, i, f"{row['Dias']:.1f} dias", va="center", fontsize=10)
ax.set_xlabel("Dias Médios")
plt.title("Lead Time Médio por Etapa do Processo", fontsize=14, fontweight="bold")
fig.tight_layout()
plt.savefig(
    "reports/lead_time_etapas.png", dpi=150, bbox_inches="tight", facecolor="white"
)
plt.close()
_show_image("reports/lead_time_etapas.png")

# %% [markdown]
# **Gráfico 1:** Tempo Estimado vs Avaliação do Cliente — gráfico de bolhas com linha de tendência
# **Gráfico 2:** Nota Média por Faixa de Entrega — gráfico de barras agrupadas
#
# **Insight:** Tempo estimado de entrega >50 dias correlaciona-se com notas de avaliação <2,5. Entregas rápidas (<10 dias) consistentemente atingem 4,5–5,0.

# %%
# Chart 1: Bubble chart - delivery time vs review score
# Filter negative values and reduce bubble sizes
bubble_data = delay_review[delay_review["delivery_estimate_bucket"] >= 0].copy()

fig, ax = plt.subplots(figsize=(10, 7))
scatter = ax.scatter(
    bubble_data["delivery_estimate_bucket"],
    bubble_data["avg_review_score"],
    s=bubble_data["order_count"] * 0.5 + 20,
    c=bubble_data["delay_rate_pct"],
    cmap="RdYlGn_r",
    alpha=0.7,
    edgecolors="gray",
    linewidth=0.5,
)
ax.set_xlabel("Dias Estimados de Entrega")
ax.set_ylabel("Nota Média de Avaliação")
ax.set_xlim(-2, bubble_data["delivery_estimate_bucket"].max() + 5)

# Linear regression trend line
z = np.polyfit(bubble_data["delivery_estimate_bucket"], bubble_data["avg_review_score"], 1)
p = np.poly1d(z)
x_line = np.linspace(bubble_data["delivery_estimate_bucket"].min(), bubble_data["delivery_estimate_bucket"].max(), 100)
ax.plot(x_line, p(x_line), "--r", linewidth=1.5, alpha=0.8, label="Linha de tendência")

plt.title(
    "Tempo Estimado vs Avaliação do Cliente",
    fontsize=14,
    fontweight="bold",
)
plt.colorbar(scatter, label="Taxa de Atraso (%)")
ax.legend(fontsize=9)
fig.tight_layout()
plt.savefig(
    "reports/correlacao_atraso_review.png",
    dpi=150,
    bbox_inches="tight",
    facecolor="white",
)
plt.close()
_show_image("reports/correlacao_atraso_review.png")

# Chart 2: Bar chart - avg review score by delivery time bucket (grouped ranges)
# Group into delivery time ranges
bins = [0, 5, 10, 20, 40, 100]
bin_labels = ["0-5d", "5-10d", "10-20d", "20-40d", ">40d"]
delay_review_filtered = delay_review[delay_review["delivery_estimate_bucket"] >= 0].copy()
delay_review_filtered["range"] = pd.cut(
    delay_review_filtered["delivery_estimate_bucket"],
    bins=bins, labels=bin_labels, right=True
)
range_scores = delay_review_filtered.groupby("range", observed=True)["avg_review_score"].mean()

fig, ax = plt.subplots(figsize=(10, 6))
colors_bar = ["#2ECC71" if s >= 4 else "#F39C12" if s >= 3 else "#E74C3C" for s in range_scores.values]
bars = ax.bar(range_scores.index, range_scores.values, color=colors_bar, edgecolor="white", linewidth=1.5)
ax.set_xlabel("Faixa de Dias Estimados de Entrega")
ax.set_ylabel("Nota Média de Avaliação")
ax.set_ylim(0, 5.5)

# Reference line at 4.5
ax.axhline(y=4.5, color="#2171B5", linestyle="--", linewidth=1.5, alpha=0.8, label="Meta de satisfação (4,5)")

# Add values on bars
for bar, val in zip(bars, range_scores.values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.1,
        f"{val:.2f}",
        ha="center",
        fontsize=10,
        fontweight="bold",
    )

ax.legend(fontsize=9)
plt.title("Nota Média por Faixa de Entrega", fontsize=14, fontweight="bold")
fig.tight_layout()
plt.savefig(
    "reports/nota_por_entrega.png",
    dpi=150,
    bbox_inches="tight",
    facecolor="white",
)
plt.close()
_show_image("reports/nota_por_entrega.png")

# %% [markdown]
# **Gráfico:** Mapa de calor de Taxa de Atraso por Estado — coroplético com geometria dos estados
#
# **Insight:** Alagoas (AL) tem a maior taxa de atraso (24,9%). MA, SE, CE e PI também superam 15%. O mapa revela clusters regionais de atraso no Norte/Nordeste.

# %%
# ============================================
# MAPA DE CALOR DE TAXA DE ATRASO POR ESTADO
# ============================================
# Mapa coroplético usando a geometria dos estados (BrasilUFPolygon.shp)
# Cada estado é preenchido com cor proporcional à taxa de atraso.

gdf_delay = shapefile.copy()
gdf_delay = gdf_delay.to_crs("EPSG:4326")
gdf_delay = gdf_delay.merge(sla_state, left_on="UF", right_on="uf", how="left")
gdf_delay["delay_rate_pct"] = gdf_delay["delay_rate_pct"].fillna(0)

fig, ax = plt.subplots(figsize=(14, 10))
gdf_delay.plot(column="delay_rate_pct", cmap="RdBu_r", linewidth=0.8, ax=ax, edgecolor="black", legend=True, legend_kwds={"label": "Taxa de Atraso (%)", "orientation": "vertical"})

# Highlight top 3 worst states
top3_delay = sla_state.nlargest(3, "delay_rate_pct")
for _, row in top3_delay.iterrows():
    mask = gdf_delay["UF"] == row["uf"]
    gdf_delay[mask].boundary.plot(ax=ax, color="red", linewidth=2.5, zorder=10)

# Add state labels
for _, row in gdf_delay.iterrows():
    centroid = row["geometry"].centroid
    ax.text(
        centroid.x, centroid.y, row["UF"],
        ha="center", va="center", fontsize=7,
        fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#000000", alpha=0.5),
    )

plt.title("Taxa de Atraso por Estado – Concentração no Norte/Nordeste", fontsize=14, fontweight="bold")
ax.set_axis_off()
fig.tight_layout()
plt.savefig("reports/top10_atraso.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
_show_image("reports/top10_atraso.png")

# %% [markdown]
# **Gráfico:** Tempo de Entrega vs Nota de Avaliação — gráfico de bolhas com taxa de atraso como cor
#
# **Insight:** Tempo estimado de entrega >50 dias correlaciona-se com notas de avaliação <2,5. Entregas rápidas (<10 dias) consistentemente atingem 4,5–5,0.

# %% [markdown]
# ---
#
# ## 4. Comportamento do Cliente & Pagamentos
#
# A análise de comportamento revela padrões de compra, preferências de pagamento e
# fidelização dos clientes, informações cruciais para estratégias de retenção e
# crescimento da base de clientes.

# %% [markdown]
# **Gráfico:** Métodos de Pagamento — barras horizontais
#
# **Insight:** Cartão de crédito domina (75,2%), seguido por boleto (19,5%).

# %%
pay_top = pay_dist.head(5)
others_count = pay_dist["order_count"].sum() - pay_top["order_count"].sum()
labels = pay_top["payment_type"].str.replace("_", " ").str.title().tolist() + ["Outros"]
sizes = pay_top["order_count"].tolist() + [int(others_count)]

fig, ax = plt.subplots(figsize=(10, 6))
colors_pay = ["#2171B5", "#E6550D", "#4DAF4A", "#9467BD", "#8C8C8C"]
bars = ax.barh(range(len(labels)), sizes, color=colors_pay[:len(labels)], height=0.6)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=10)
ax.set_xlabel("Número de Pedidos")
ax.invert_yaxis()
plt.title("Distribuição de Métodos de Pagamento", fontsize=14, fontweight="bold")
for bar, val in zip(bars, sizes):
    pct = val / sum(sizes) * 100
    ax.text(
        bar.get_width() + 200,
        bar.get_y() + bar.get_height() / 2,
        f"{val:,}  ({pct:.1f}%)",
        va="center",
        fontsize=10,
        fontweight="bold",
    )
fig.tight_layout()
plt.savefig(
    "reports/metodos_pagamento.png", dpi=150, bbox_inches="tight", facecolor="white"
)
plt.close()
_show_image("reports/metodos_pagamento.png")

# %% [markdown]
# **Gráfico:** Parcelas Médias por Tipo de Pagamento — gráfico de barras
#
# **Insight:** Cartão de crédito média 3,5 parcelas; todos os outros são 1 parcela.

# %%
installments_clean = installments.dropna(subset=["payment_type"])

fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(
    installments_clean["payment_type"].str.replace("_", " ").str.title(),
    installments_clean["avg_installments"].round(1),
    color=CORES[5],
)
ax.set_ylabel("Média de Parcelas")
ax.set_title(
    "Média de Parcelas por Método de Pagamento", fontsize=14, fontweight="bold"
)
fig.tight_layout()
plt.savefig("reports/parcelamento.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
_show_image("reports/parcelamento.png")

# %% [markdown]
# ---
#
# ## 5. Satisfação do Cliente & Churn
#
# A satisfação do cliente é um indicador fundamental de saúde do negócio.
# Esta seção analisa as avaliações dos clientes, seus drivers e riscos de churn.

# %% [markdown]
# **Gráfico:** Distribuição de Notas de Avaliação — barras com cores por sentimento e linha de referência
#
# **Insight:** 57,3% das avaliações são 5 estrelas, mas 11,4% são 1 estrela. NPS ≈ 58.

# %%
score_dist_clean = score_dist.dropna(subset=["score"]).sort_values("score")

score_colors = [
    "#8B0000" if s <= 2 else "#ff7f0e" if s == 3 else "#2ca02c"
    for s in score_dist_clean["score"]
]
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(
    score_dist_clean["score"].astype(int),
    score_dist_clean["pct_of_total"],
    color=score_colors,
    edgecolor="white",
    linewidth=1.5,
)
ax.set_xlabel("Nota de Avaliação")
ax.set_ylabel("Percentual de Avaliações (%)")
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_ylim(0, score_dist_clean["pct_of_total"].max() * 1.2)

# Reference line at note 4
ax.axvline(x=4, color="#2171B5", linestyle="--", linewidth=1.5, alpha=0.8)
ax.text(4.05, ax.get_ylim()[1] * 0.95, "Nota 4", fontsize=9, color="#2171B5", fontweight="bold")

# Add values on bars
for bar, val in zip(bars, score_dist_clean["pct_of_total"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f"{val:.1f}%",
        ha="center",
        fontsize=11,
        fontweight="bold",
    )

ax.set_title("Distribuição de Notas de Avaliação", fontsize=14, fontweight="bold")
# Add legend
ax.legend(["1-2 = Insatisfeito", "3 = Neutro", "4-5 = Satisfeito", "Referência nota 4"],
          fontsize=8, loc="upper right")
fig.tight_layout()
plt.savefig(
    "reports/distribuicao_scores.png", dpi=150, bbox_inches="tight", facecolor="white"
)
plt.close()
_show_image("reports/distribuicao_scores.png")

# %% [markdown]
# **Gráfico:** Nota Média por Categoria — barras horizontais com destaque para top 3 e linha de média
#
# **Insight:** CDs & DVDs, moda infantil e livros têm as maiores notas (>4,5). Eletrônicos e móveis têm notas menores.

# %%
top20 = cat_review.head(20).copy()
top20["category_short"] = top20["category"].apply(
    lambda x: x.replace("_", " ").title() if isinstance(x, str) else x
)
# Simplify category names (remove repeated words)
top20["category_short"] = top20["category_short"].apply(
    lambda x: " ".join(dict.fromkeys(x.split()))
)

overall_mean = top20["avg_score"].mean()
top3 = top20.nlargest(3, "avg_score")

fig, ax = plt.subplots(figsize=(12, 9))
colors_cat = ["#2171B5" if top20.index.get_loc(idx) in top3.index else "#8C8C8C" for idx in top20.index]
bars = ax.barh(range(len(top20)), top20["avg_score"], color=colors_cat, height=0.7)
ax.set_yticks(range(len(top20)))
ax.set_yticklabels(top20["category_short"], fontsize=9)
ax.set_xlabel("Nota Média")
ax.set_xlim(0, 5)
ax.invert_yaxis()

# Overall mean line
ax.axvline(x=overall_mean, color="#E6550D", linestyle="--", linewidth=1.5, alpha=0.8)
ax.text(overall_mean + 0.05, len(top20) / 2, f"Média: {overall_mean:.2f}",
        fontsize=9, color="#E6550D", fontweight="bold", va="center")

for bar, val in zip(bars, top20["avg_score"]):
    ax.text(
        val + 0.05,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.2f}",
        va="center",
        fontsize=9,
    )

plt.title("Nota Média por Categoria (Top 20)", fontsize=14, fontweight="bold")
ax.legend(["Top 3 categorias", f"Média geral ({overall_mean:.2f})"], fontsize=9, loc="lower right")
fig.tight_layout()
plt.savefig(
    "reports/nota_categoria.png", dpi=150, bbox_inches="tight", facecolor="white"
)
plt.close()
_show_image("reports/nota_categoria.png")

# %% [markdown]
# **Gráfico:** Satisfação e Avaliações Negativas ao Longo do Tempo — gráfico de linhas duplo com tendência suavizada
#
# **Insight:** Uma queda acentuada na satisfação ocorreu no final de 2018 (outubro), coincidindo com um pico de avaliações negativas.

# %%
fig, ax1 = plt.subplots(figsize=(14, 5))

# Smooth trend line (rolling mean)
smooth_score = sat_trend["avg_score"].rolling(window=3, min_periods=1).mean()
ax1.plot(
    sat_trend["month_key"],
    smooth_score,
    "-",
    color="#2171B5",
    linewidth=2.5,
    label="Nota Média (suavizada)",
    alpha=0.8,
)
ax1.plot(
    sat_trend["month_key"],
    sat_trend["avg_score"],
    "o",
    color="#2171B5",
    linewidth=2,
    markersize=5,
    alpha=0.6,
)
ax1.set_xlabel("Mês")
ax1.set_ylabel("Nota Média (1-5)", color="#2171B5")
ax1.tick_params(axis="y", labelcolor="#2171B5")

ax2 = ax1.twinx()
ax2.plot(
    sat_trend["month_key"],
    sat_trend["negative_rate_pct"],
    "-s",
    color="#D62728",
    linewidth=2,
    label="Taxa de Reviews Negativos (%)",
    markersize=5,
)
ax2.set_ylabel("Taxa de Reviews Negativos (%)", color="#D62728")
ax2.tick_params(axis="y", labelcolor="#D62728")

# Highlight Oct/2018 drop
oct_idx = sat_trend["month_key"].str.contains("2018-10").any()
oct_mask = sat_trend["month_key"].str.contains("2018-10")
if oct_mask.any():
    oct_val = sat_trend.loc[oct_mask, "avg_score"].iloc[0]
    ax1.annotate(
        "Queda acentuada (out/2018)",
        xy=(sat_trend.loc[oct_mask, "month_key"].iloc[0], oct_val),
        xytext=(0.5, 0.05),
        textcoords="axes fraction",
        fontsize=9,
        color="#D62728",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#D62728"),
        ha="center",
    )

# Dual legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=9)

plt.title(
    "Evolução da Satisfação e Taxa de Reviews Negativos", fontsize=14, fontweight="bold"
)
plt.xticks(rotation=45, ha="right")
fig.tight_layout()
plt.savefig(
    "reports/evolucao_satisfacao.png", dpi=150, bbox_inches="tight", facecolor="white"
)
plt.close()
_show_image("reports/evolucao_satisfacao.png")

# %% [markdown]
# **Gráfico:** Principais Títulos de Avaliações Negativas — barras horizontais
#
# **Insight:** Títulos como "Não recomendo", "Ruim" e "Produto errado" aparecem com maior frequência. O "avg_score" médio confirma que estas são avaliações predominantemente negativas (nota média baixa).

# %%
top15_comp = complaints.head(15).copy()
top15_comp["title_short"] = (
    top15_comp["review_comment_title"].str.replace("_", " ").str.title()
)

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(range(len(top15_comp)), top15_comp["count"], color="#E74C3C")
ax.set_yticks(range(len(top15_comp)))
ax.set_yticklabels(top15_comp["title_short"])
ax.set_xlabel("Contagem")
ax.invert_yaxis()
plt.title("Principais Títulos de Avaliações Negativas (1-2 estrelas)", fontsize=14, fontweight="bold")
fig.tight_layout()
plt.savefig(
    "reports/top_reclamacoes.png", dpi=150, bbox_inches="tight", facecolor="white"
)
plt.close()
_show_image("reports/top_reclamacoes.png")

# %% [markdown]
# ---
#
# ## 6. Oportunidades Estratégicas
#
# Com base nas análises anteriores, esta seção identifica oportunidades concretas
# de otimização e crescimento, com recomendações acionáveis para investidores.

# %% [markdown]
# **Gráfico:** Oportunidades de Cross-Sell — barras horizontais com gradiente e linha de corte
#
# **Insight:** PCs, utensílios de cozinha e produtos agroindustriais mostram maior potencial de cross-sell.

# %%
top15_cross = cross_sell.head(15).copy()
top15_cross["category_short"] = top15_cross["category"].apply(
    lambda x: x.replace("_", " ").title() if isinstance(x, str) else x
)

fig, ax = plt.subplots(figsize=(12, 8))
scores = top15_cross["revenue_potential_score"].values
gradient_colors = plt.cm.YlOrRd(1 - scores / scores.max())
bars = ax.barh(
    range(len(top15_cross)), scores, color=gradient_colors, height=0.7
)
ax.set_yticks(range(len(top15_cross)))
ax.set_yticklabels(top15_cross["category_short"], fontsize=9)
ax.set_xlabel("Índice de Oportunidade (0-2)")
ax.invert_yaxis()

# Cutoff line
cutoff = scores.mean()
ax.axvline(x=cutoff, color="#D62728", linestyle="--", linewidth=1.5, alpha=0.8)
ax.text(cutoff + 0.05, len(top15_cross) / 2, f"Média: {cutoff:.2f}",
        fontsize=9, color="#D62728", fontweight="bold", va="center")

for bar, val in zip(bars, scores):
    ax.text(
        bar.get_width() + 0.05,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.2f}",
        va="center",
        fontsize=9,
        fontweight="bold",
    )

plt.title("Oportunidades de Cross-Sell: Categorias com maior potencial", fontsize=14, fontweight="bold")
fig.tight_layout()
plt.savefig("reports/cross_sell.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
_show_image("reports/cross_sell.png")

# %% [markdown]
# **Gráfico:** Tiers de Vendedores — gráfico de barras com anotação e legenda
#
# **Insight:** 41,7% dos vendedores são Platina (alto NPS + entrega rápida), 44,2% Ouro.

# %%
TIER_COLORS = {
    "Platinum": "#2ECC71",  # vivid green
    "Gold":     "#F1C40F",  # vivid gold
    "Silver":   "#E67E22",  # vivid orange
    "Bronze":   "#E74C3C",  # vivid red
}

tier_counts = seller_tiers_data["tier"].value_counts().reset_index()
tier_counts.columns = ["tier", "count"]
tier_order = ["Platinum", "Gold", "Silver", "Bronze"]
tier_counts["tier"] = pd.Categorical(
    tier_counts["tier"], categories=tier_order, ordered=True
)
tier_counts = tier_counts.sort_values("tier").dropna()

colors = [TIER_COLORS[tier] for tier in tier_counts["tier"]]

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(
    tier_counts["tier"],
    tier_counts["count"],
    color=colors,
    edgecolor="white",
    linewidth=1.5,
)
ax.set_ylabel("Número de Vendedores")
ax.set_title("Vendedores Platina e Ouro dominam o marketplace", fontsize=14, fontweight="bold")

# Add values on bars
for bar, val in zip(bars, tier_counts["count"]):
    pct = val / tier_counts["count"].sum() * 100
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 200,
        f"{val:,}\n({pct:.1f}%)",
        ha="center",
        fontsize=10,
        fontweight="bold",
    )

# Add annotation
platinum_gold = tier_counts.loc[tier_counts["tier"].isin(["Platinum", "Gold"]), "count"].sum()
total = tier_counts["count"].sum()
pct_pg = platinum_gold / total * 100
ax.annotate(
    f"{pct_pg:.1f}% dos vendedores são Platinum ou Gold",
    xy=(0.5, 0.95),
    xycoords="axes fraction",
    fontsize=10,
    fontweight="bold",
    ha="center",
    va="top",
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#F2F2F2", edgecolor="#CCCCCC"),
)

# Add legend
ax.legend(["Platinum = NPS alto + entrega rápida",
           "Gold = bom desempenho",
           "Silver = médio",
           "Bronze = baixo"],
          fontsize=8, loc="upper right")
fig.tight_layout()
plt.savefig("reports/sellers_tier.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
_show_image("reports/sellers_tier.png")

# %% [markdown]
# **Gráfico:** Top 10 Rotas com Maior Atraso — barras horizontais filtradas (≥50 pedidos)
#
# **Insight:** CE → AM, AM → AL e MA → AL excedem 70% de taxa de atraso. Estas são gargalos logísticos críticos.

# %%
# Filter routes with minimum order count to avoid bias from small samples
filtered_routes = freight_routes[freight_routes["order_count"] >= 50].copy()
top10_routes = filtered_routes.nlargest(10, "delay_rate_pct").head(10).copy()
top10_routes["route_display"] = top10_routes["route"]

# Color based on delay rate
route_colors = ["#E6550D" if r > 70 else "#F1C40F" if r > 50 else "#F39C12" for r in top10_routes["delay_rate_pct"]]

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(range(len(top10_routes)), top10_routes["delay_rate_pct"], color=route_colors, height=0.7)
ax.set_yticks(range(len(top10_routes)))
ax.set_yticklabels(top10_routes["route_display"], fontsize=9)
ax.set_xlabel("Taxa de Atraso (%)")
ax.set_title("Top 10 Rotas com Maior Taxa de Atraso (≥50 pedidos)", fontsize=14, fontweight="bold")
for bar, val in zip(bars, top10_routes["delay_rate_pct"]):
    ax.text(
        bar.get_width() + 0.2,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.1f}%",
        va="center",
        fontsize=9,
        fontweight="bold",
    )
ax.invert_yaxis()
fig.tight_layout()
plt.savefig(
    "reports/rotas_criticas.png", dpi=150, bbox_inches="tight", facecolor="white"
)
plt.close()
_show_image("reports/rotas_criticas.png")

# %% [markdown]
# ---
#
# ## 7. Recomendações Executivas

# %%
recs = [
    {
        "Área": "Logística",
        "Recomendação": "Priorizar rotas CE → AM, AM → AL, MA → AL. Considerar armazéns regionais ou parcerias com transportadoras.",
    },
    {
        "Área": "Vendedores",
        "Recomendação": "Incentivar transição Ouro → Platina através de recompensas de entrega mais rápida.",
    },
    {
        "Área": "Retenção de Clientes",
        "Recomendação": "Implementar programa de fidelidade (pontos, descontos para segunda compra). Taxa atual de 0% é insustentável.",
    },
    {
        "Área": "Cross-Sell",
        "Recomendação": "Combinar PCs + monitores, utensílios de cozinha + acessórios. Alvo: clientes de Beleza & Saúde com acessórios de cuidados pessoais.",
    },
    {
        "Área": "Precificação",
        "Recomendação": "Categorias premium (alta nota, alto preço) mantêm precificação; categorias competitivas (baixa nota, alto atraso) revisam logística primeiro.",
    },
]

rec_df = pd.DataFrame(recs)

fig, ax = plt.subplots(figsize=(16, 5))
ax.axis("off")

table = ax.table(
    cellText=rec_df.values,
    colLabels=rec_df.columns,
    cellLoc="left",
    loc="center",
    colWidths=[0.18, 0.82],
)
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.8)

# Header row: red background, white text
for j in range(2):
    cell = table[(0, j)]
    cell.set_facecolor("#F23064")
    cell.set_text_props(color="white", weight="bold", fontsize=11)
    cell.set_edgecolor("#F23064")
    cell.set_linewidth(1.0)

# Data rows
for i in range(1, len(rec_df) + 1):
    bg = "#ffffff" if i % 2 == 1 else "#f8f9fa"
    for j in range(2):
        cell = table[(i, j)]
        cell.set_facecolor(bg)
        cell.set_text_props(fontsize=11)
        cell.set_edgecolor("#e0e0e0")
        cell.set_linewidth(0.8)

    # Área column (j==0): dark background, white bold text
    area_cell = table[(i, 0)]
    area_cell.set_facecolor("#1a1a2e")
    area_cell.set_text_props(color="white", weight="bold", fontsize=11)

# No title here - already in markdown above
fig.text(0.5, 0.01, "Recomendações baseadas nas análises de logística, vendedores, retenção, cross-sell e precificação.",
         ha="center", fontsize=9, style="italic", color="#888")
fig.tight_layout()
plt.savefig("reports/recomendacoes.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
_show_image("reports/recomendacoes.png")

# =============================================================================
# ENTRY POINT — run as script to generate all charts
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("RELATÓRIO EXECUTIVO — Gerando gráficos...")
    print("=" * 60)
    print()
    print("Arquivos gerados:")
    print("  reports/metrics_key.png          — Dashboard de métricas-chave")
    print("  reports/evolucao_mensal.png      — Evolução de pedidos e receita (pico destacado)")
    print("  reports/receita_categoria.png    — Receita por categoria (Top 15, gradiente)")
    print("  reports/mapa_receita.png         — Mapa de calor de receita (UF labels, top 3)")
    print("  reports/lead_time_etapas.png     — Lead time por etapa")
    print("  reports/correlacao_atraso_review.png — Bolhas + tendência (eixo >= 0)")
    print("  reports/nota_por_entrega.png     — Nota por faixa de entrega (com referência 4,5)")
    print("  reports/top10_atraso.png         — Mapa de calor de atraso (RdBu_r, top 3)")
    print("  reports/metodos_pagamento.png    — Distribuição de pagamentos (barras)")
    print("  reports/parcelamento.png         — Parcelas por método")
    print("  reports/distribuicao_scores.png  — Distribuição de notas (com legenda)")
    print("  reports/nota_categoria.png       — Nota por categoria (top 3 destacados)")
    print("  reports/evolucao_satisfacao.png  — Satisfação (tendência suavizada)")
    print("  reports/top_reclamacoes.png      — Principais reclamações")
    print("  reports/cross_sell.png           — Cross-sell (gradiente + corte)")
    print("  reports/sellers_tier.png         — Tiers (anotação + legenda)")
    print("  reports/rotas_criticas.png       — Rotas críticas (≥50 pedidos)")
    print("  reports/recomendacoes.png        — Recomendações executivas")
    print()
    print("=" * 60)
    print("Geração concluída!")
    print("=" * 60)
