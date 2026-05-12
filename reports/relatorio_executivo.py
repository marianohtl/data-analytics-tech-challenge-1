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
# **Gráfico:** Evolução Mensal de Pedidos e Receita — gráfico de linhas com eixo duplo
#
# **Insight:** A receita atingiu o pico em novembro de 2017 (efeito Black Friday). Os pedidos cresceram consistentemente até o final de 2017, depois estabilizaram em 2018.

# %%
fig, ax1 = plt.subplots(figsize=(14, 6))

ax1.plot(
    monthly["month_key"],
    monthly["order_count"],
    "o-",
    color=CORES[0],
    linewidth=2,
    label="Pedidos",
)
ax1.set_xlabel("Mês")
ax1.set_ylabel("Número de Pedidos", color=CORES[0])
ax1.tick_params(axis="y", labelcolor=CORES[0])

ax2 = ax1.twinx()
ax2.plot(
    monthly["month_key"],
    monthly["total_revenue"] / 1e6,
    "s-",
    color=CORES[1],
    linewidth=2,
    label="Receita (R$ Mi)",
)
ax2.set_ylabel("Receita (Milhões R$)", color=CORES[1])
ax2.tick_params(axis="y", labelcolor=CORES[1])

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
# **Gráfico:** Receita por Categoria de Produto — barras horizontais (Top 15)
#
# **Insight:** Beleza & Saúde lidera com R$ 1,5 Mi+ de receita. Relógios & Presentes e Cama/Mesa/Blanheria seguem.

# %%
top15 = cat_rev.head(15).copy()
top15["category_short"] = top15["category"].apply(
    lambda x: x.replace("_", " ").title() if isinstance(x, str) else x
)

fig, ax = plt.subplots(figsize=(10, 8))
bars = ax.barh(range(len(top15)), top15["revenue"] / 1e6, color=CORES[:15])
ax.set_yticks(range(len(top15)))
ax.set_yticklabels(top15["category_short"])
ax.set_xlabel("Receita (Milhões R$)")
ax.invert_yaxis()
plt.title("Receita por Categoria de Produto (Top 15)", fontsize=14, fontweight="bold")
for bar, val in zip(bars, top15["revenue"] / 1e6):
    ax.text(
        bar.get_width() + 0.05,
        bar.get_y() + bar.get_height() / 2,
        f"R$ {val:.1f} Mi",
        va="center",
        fontsize=9,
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
# HEATMAP DE RECEITA POR ESTADO (com geometria dos estados)
# ============================================
# Usa interpolação por distância inversa (IDW) sobre os centroides dos estados
# para criar um mapa de calor contínuo da receita por região do Brasil.

from scipy.spatial import KDTree

gdf = shapefile.copy()
gdf = gdf.to_crs("EPSG:4326")
gdf["centroid"] = gdf.geometry.centroid
gdf["lon"] = gdf.centroid.x
gdf["lat"] = gdf.centroid.y

# Merge revenue data
gdf_rev = gdf.merge(state_rev, left_on="UF", right_on="uf", how="left")
gdf_rev["revenue"] = gdf_rev["revenue"].fillna(0)

# Create grid for heatmap
lat_min, lat_max = -33.7, 5.3
lon_min, lon_max = -73.9, -34.8
grid_lat = np.linspace(lat_min, lat_max, 150)
grid_lon = np.linspace(lon_min, lon_max, 150)
grid_lon, grid_lat = np.meshgrid(grid_lon, grid_lat)

# IDW interpolation
coords = np.column_stack((gdf_rev["lon"], gdf_rev["lat"]))
values = gdf_rev["revenue"].values / 1e6  # convert to millions
kdt = KDTree(coords)

def idw_interp(x, y, power=2, k=5):
    flat_x, flat_y = x.ravel(), y.ravel()
    dist, idx = kdt.query(np.column_stack((flat_x, flat_y)), k=k)
    weights = 1.0 / (dist ** power + 1e-10)
    indexed = values[idx]  # 2D: (n_points, k)
    weighted_values = np.sum(weights * indexed, axis=1) / np.sum(weights, axis=1)
    return weighted_values.reshape(x.shape)

grid_values = idw_interp(grid_lon, grid_lat)

fig, ax = plt.subplots(figsize=(14, 10))
heatmap = ax.contourf(grid_lon, grid_lat, grid_values, levels=20, cmap="YlOrRd", alpha=0.7)
gdf.boundary.plot(ax=ax, color="black", linewidth=0.5)
gdf_rev.plot(column="revenue", ax=ax, edgecolor="black", linewidth=0.5, zorder=5)
cbar = plt.colorbar(heatmap, ax=ax, label="Receita (Milhões R$)")
plt.title("Mapa de Calor de Receita por Estado (Brasil)", fontsize=14, fontweight="bold")
ax.set_xlim(lon_min, lon_max)
ax.set_ylim(lat_min, lat_max)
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
# **Gráfico 1:** Tempo Estimado vs Avaliação do Cliente — gráfico de bolhas
# **Gráfico 2:** Nota Média por Estimativa de Entrega — gráfico de barras
#
# **Insight:** Tempo estimado de entrega >50 dias correlaciona-se com notas de avaliação <2,5. Entregas rápidas (<10 dias) consistentemente atingem 4,5–5,0.

# %%
# Chart 1: Bubble chart - delivery time vs review score
fig, ax = plt.subplots(figsize=(10, 7))
scatter = ax.scatter(
    delay_review["delivery_estimate_bucket"],
    delay_review["avg_review_score"],
    s=delay_review["order_count"] * 2,
    c=delay_review["delay_rate_pct"],
    cmap="RdYlGn_r",
    alpha=0.7,
    edgecolors="gray",
    linewidth=0.5,
)
ax.set_xlabel("Dias Estimados de Entrega")
ax.set_ylabel("Nota Média de Avaliação")
plt.title(
    "Tempo Estimado vs Avaliação do Cliente",
    fontsize=14,
    fontweight="bold",
)
plt.colorbar(scatter, label="Taxa de Atraso (%)")
fig.tight_layout()
plt.savefig(
    "reports/correlacao_atraso_review.png",
    dpi=150,
    bbox_inches="tight",
    facecolor="white",
)
plt.close()
_show_image("reports/correlacao_atraso_review.png")

# Chart 2: Bar chart - avg review score by delivery time bucket
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(
    delay_review["delivery_estimate_bucket"],
    delay_review["avg_review_score"],
    color=["#2ECC71" if s >= 4 else "#F39C12" if s >= 3 else "#E74C3C" for s in delay_review["avg_review_score"]],
    edgecolor="white",
    linewidth=1.5,
)
ax.set_xlabel("Dias Estimados de Entrega")
ax.set_ylabel("Nota Média de Avaliação")
ax.set_ylim(0, 5.5)
plt.title("Nota Média por Estimativa de Entrega", fontsize=14, fontweight="bold")

# Add values on bars
for bar, val in zip(bars, delay_review["avg_review_score"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.1,
        f"{val:.2f}",
        ha="center",
        fontsize=9,
        fontweight="bold",
    )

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
# **Gráfico:** Mapa de calor de Taxa de Atraso por Estado — interpolação IDW sobre geometria dos estados
#
# **Insight:** Alagoas (AL) tem a maior taxa de atraso (24,9%). MA, SE, CE e PI também superam 15%. O mapa revela clusters regionais de atraso no Nordeste.

# %%
# ============================================
# HEATMAP DE TAXA DE ATRASO POR ESTADO
# ============================================
# Mapa de calor usando geometria dos estados para visualização contínua
# da taxa de atraso por região do Brasil.

gdf_delay = gdf.copy()
gdf_delay = gdf_delay.merge(sla_state, left_on="UF", right_on="uf", how="left")
gdf_delay["delay_rate_pct"] = gdf_delay["delay_rate_pct"].fillna(0)

# Create grid for heatmap
lat_min, lat_max = -33.7, 5.3
lon_min, lon_max = -73.9, -34.8
grid_lat = np.linspace(lat_min, lat_max, 150)
grid_lon = np.linspace(lon_min, lon_max, 150)
grid_lon, grid_lat = np.meshgrid(grid_lon, grid_lat)

# IDW interpolation
coords = np.column_stack((gdf_delay["lon"], gdf_delay["lat"]))
values = gdf_delay["delay_rate_pct"].values
kdt = KDTree(coords)

grid_values_delay = idw_interp(grid_lon, grid_lat)

fig, ax = plt.subplots(figsize=(14, 10))
heatmap = ax.contourf(grid_lon, grid_lat, grid_values_delay, levels=20, cmap="RdYlGn_r", alpha=0.7)
gdf_delay.boundary.plot(ax=ax, color="black", linewidth=0.5)
gdf_delay.plot(column="delay_rate_pct", ax=ax, edgecolor="black", linewidth=0.5, zorder=5)
cbar = plt.colorbar(heatmap, ax=ax, label="Taxa de Atraso (%)")
plt.title("Mapa de Calor de Taxa de Atraso por Estado (Brasil)", fontsize=14, fontweight="bold")
ax.set_xlim(lon_min, lon_max)
ax.set_ylim(lat_min, lat_max)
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
# **Gráfico:** Métodos de Pagamento — gráfico de pizza
#
# **Insight:** Cartão de crédito domina (75,2%), seguido por boleto (19,5%).

# %%
pay_top = pay_dist.head(5)
others_count = pay_dist["order_count"].sum() - pay_top["order_count"].sum()
labels = pay_top["payment_type"].str.replace("_", " ").str.title().tolist() + ["Outros"]
sizes = pay_top["order_count"].tolist() + [int(others_count)]
colors = CORES[: len(labels)]

fig, ax = plt.subplots(figsize=(8, 8))
wedges, texts, autotexts = ax.pie(
    sizes,
    labels=labels,
    autopct="%1.1f%%",
    colors=colors,
    startangle=90,
    textprops={"fontsize": 10},
    wedgeprops=dict(width=0.5, edgecolor="white", linewidth=1.5),
)
for t in autotexts:
    t.set_fontweight("bold")
# Center text with total
total_orders = sum(sizes)
ax.text(
    0, 0, f"{total_orders:,}",
    ha="center", va="center", fontsize=18, fontweight="bold", color="#262626"
)
ax.text(
    0, -0.15, "total",
    ha="center", va="center", fontsize=10, color="#8C8C8C"
)
ax.set_title("Distribuição de Métodos de Pagamento", fontsize=14, fontweight="bold")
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
# **Gráfico:** Distribuição de Notas de Avaliação — histograma com barras coloridas por sentimento
#
# **Insight:** 57,3% das avaliações são 5 estrelas, mas 11,4% são 1 estrela. NPS ≈ 58.

# %%
score_dist_clean = score_dist.dropna(subset=["score"])

score_colors = [
    "#d62728" if s <= 2 else "#ff7f0e" if s == 3 else "#2ca02c"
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
ax.set_ylabel("Percentual (%)")
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_ylim(0, score_dist_clean["pct_of_total"].max() * 1.2)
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
fig.tight_layout()
plt.savefig(
    "reports/distribuicao_scores.png", dpi=150, bbox_inches="tight", facecolor="white"
)
plt.close()
_show_image("reports/distribuicao_scores.png")

# %% [markdown]
# **Gráfico:** Nota Média por Categoria — barras horizontais (Top 20)
#
# **Insight:** CDs & DVDs, moda infantil e livros têm as maiores notas (>4,5). Eletrônicos e móveis têm notas menores.

# %%
top20 = cat_review.head(20).copy()
top20["category_short"] = top20["category"].apply(
    lambda x: x.replace("_", " ").title() if isinstance(x, str) else x
)
fig, ax = plt.subplots(figsize=(10, 9))
bars = ax.barh(range(len(top20)), top20["avg_score"], color=CORES[0])
ax.set_yticks(range(len(top20)))
ax.set_yticklabels(top20["category_short"])
ax.set_xlabel("Nota Média")
ax.set_xlim(0, 5)
ax.invert_yaxis()
for bar, val in zip(bars, top20["avg_score"]):
    ax.text(
        val + 0.05,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.2f}",
        va="center",
        fontsize=9,
    )
plt.title("Nota Média por Categoria (Top 20)", fontsize=14, fontweight="bold")
fig.tight_layout()
plt.savefig(
    "reports/nota_categoria.png", dpi=150, bbox_inches="tight", facecolor="white"
)
plt.close()
_show_image("reports/nota_categoria.png")

# %% [markdown]
# **Gráfico:** Satisfação e Avaliações Negativas ao Longo do Tempo — gráfico de linhas duplo
#
# **Insight:** Uma queda acentuada na satisfação ocorreu no final de 2018 (outubro), coincidindo com um pico de avaliações negativas.

# %%
fig, ax1 = plt.subplots(figsize=(14, 5))
ax1.plot(
    sat_trend["month_key"],
    sat_trend["avg_score"],
    "o-",
    color=CORES[2],
    linewidth=2,
    label="Nota Média",
)
ax1.set_xlabel("Mês")
ax1.set_ylabel("Nota Média", color=CORES[2])
ax1.tick_params(axis="y", labelcolor=CORES[2])
ax2 = ax1.twinx()
ax2.plot(
    sat_trend["month_key"],
    sat_trend["negative_rate_pct"],
    "--s",
    color=CORES[3],
    linewidth=2,
    label="Taxa Negativa",
)
ax2.set_ylabel("Taxa de Reviews Negativos (%)", color=CORES[3])
ax2.tick_params(axis="y", labelcolor=CORES[3])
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
# **Gráfico:** Potencial de Cross-Sell por Categoria — barras horizontais
#
# **Insight:** PCs, utensílios de cozinha e produtos agroindustriais mostram maior potencial de cross-sell.

# %%
top15_cross = cross_sell.head(15).copy()
top15_cross["category_short"] = top15_cross["category"].apply(
    lambda x: x.replace("_", " ").title() if isinstance(x, str) else x
)
fig, ax = plt.subplots(figsize=(10, 8))
bars = ax.barh(
    range(len(top15_cross)), top15_cross["revenue_potential_score"], color=CORES[4]
)
ax.set_yticks(range(len(top15_cross)))
ax.set_yticklabels(top15_cross["category_short"])
ax.set_xlabel("Score de Potencial de Receita")
ax.invert_yaxis()
plt.title("Oportunidades de Cross-Sell por Categoria", fontsize=14, fontweight="bold")
fig.tight_layout()
plt.savefig("reports/cross_sell.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
_show_image("reports/cross_sell.png")

# %% [markdown]
# **Gráfico:** Tiers de Vendedores — gráfico de barras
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
ax.set_title("Distribuição de Vendedores por Tier", fontsize=14, fontweight="bold")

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

fig.tight_layout()
plt.savefig("reports/sellers_tier.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
_show_image("reports/sellers_tier.png")

# %% [markdown]
# **Gráfico:** Top 10 Rotas com Maior Atraso — barras horizontais
#
# **Insight:** CE → AM, AM → AL e AM → MA excedem 70% de taxa de atraso. Estas são gargalos logísticos críticos.

# %%
top10_routes = freight_routes.nlargest(10, "delay_rate_pct").head(10).copy()
top10_routes["route_display"] = top10_routes["route"].str.replace(" → ", " → ")
fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(range(len(top10_routes)), top10_routes["delay_rate_pct"], color=CORES[3])
ax.set_yticks(range(len(top10_routes)))
ax.set_yticklabels(top10_routes["route_display"])
ax.set_xlabel("Taxa de Atraso (%)")
ax.set_title("Top 10 Rotas com Maior Taxa de Atraso", fontsize=14, fontweight="bold")
for bar, val in zip(bars, top10_routes["delay_rate_pct"]):
    ax.text(
        bar.get_width() + 0.2,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.1f}%",
        va="center",
        fontsize=9,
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
    print("  reports/evolucao_mensal.png      — Evolução de pedidos e receita")
    print("  reports/receita_categoria.png    — Receita por categoria (Top 15)")
    print("  reports/mapa_receita.png         — Mapa de calor de receita por estado")
    print("  reports/lead_time_etapas.png     — Lead time por etapa")
    print("  reports/correlacao_atraso_review.png — Atraso vs avaliação")
    print("  reports/nota_por_entrega.png     — Nota por estimativa de entrega")
    print("  reports/top10_atraso.png         — Mapa de calor de taxa de atraso")
    print("  reports/metodos_pagamento.png    — Distribuição de pagamentos (donut)")
    print("  reports/parcelamento.png         — Parcelas por método")
    print("  reports/distribuicao_scores.png  — Distribuição de notas")
    print("  reports/nota_categoria.png       — Nota por categoria (Top 20)")
    print("  reports/evolucao_satisfacao.png  — Satisfação ao longo do tempo")
    print("  reports/top_reclamacoes.png      — Principais reclamações")
    print("  reports/cross_sell.png           — Oportunidades de cross-sell")
    print("  reports/sellers_tier.png         — Tiers de vendedores")
    print("  reports/rotas_criticas.png       — Rotas com maior atraso")
    print("  reports/recomendacoes.png        — Recomendações executivas")
    print()
    print("=" * 60)
    print("Geração concluída!")
    print("=" * 60)
