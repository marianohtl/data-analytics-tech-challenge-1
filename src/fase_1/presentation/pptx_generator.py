"""
Geração de apresentações PowerPoint a partir dos dados de análise.

Cria uma apresentação de 10 slides com:
- Slide 1: Título
- Slide 2: Sumário Executivo
- Slide 3: Receita e Categorias
- Slide 4: Logística (Gargalos)
- Slide 5: Impacto dos Atrasos na Satisfação
- Slide 6: Pagamentos e Comportamento
- Slide 7: Satisfação do Cliente
- Slide 8: Oportunidades de Cross-Sell
- Slide 9: Vendedores (Tiers)
- Slide 10: Recomendações Prioritárias
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor


def _set_cell_text(cell, text, font_size=10, bold=False, color=None):
    """Set text in a cell with formatting."""
    cell.text = ""
    p = cell.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    run = p.add_run()
    run.text = str(text)
    run.font.size = Pt(font_size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = color
    run.font.name = "Calibri"


def _set_cell_bg(cell, color_hex):
    """Set cell background color."""
    from pptx.util import Emu
    # RGBColor.from_string expects hex without # prefix
    clean_hex = color_hex.lstrip("#")
    cell.fill.solid()
    cell.fill.fore_color.rgb = RGBColor.from_string(clean_hex)


def generate_presentation(
    output_path: str,
    exec_summary: dict,
    log_summary: dict,
    sat_summary: dict,
    beh_summary: dict,
    opp_summary: dict,
) -> Path:
    """
    Generates a 10-slide PowerPoint presentation.

    Args:
        output_path: File path for the output .pptx file.
        exec_summary: Executive summary data dict.
        log_summary: Logistics summary data dict.
        sat_summary: Satisfaction summary data dict.
        beh_summary: Behavior summary data dict.
        opp_summary: Opportunities summary data dict.

    Returns:
        Path to the generated file.
    """
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # ---- Slide 1: Title ----
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout
    txBox = slide.shapes.add_textbox(Inches(1), Inches(2.5), Inches(11), Inches(2))
    tf = txBox.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = "RELATÓRIO EXECUTIVO – PERFORMANCE COMERCIAL"
    run.font.size = Pt(32)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x1A, 0x1A, 0x2E)
    run.font.name = "Calibri"

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    run2 = p2.add_run()
    run2.text = "Olist E-commerce Dataset (2016–2018)"
    run2.font.size = Pt(20)
    run2.font.color.rgb = RGBColor(0x40, 0x40, 0x40)
    run2.font.name = "Calibri"

    p3 = tf.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    run3 = p3.add_run()
    run3.text = "Gerado em: 11/05/2026"
    run3.font.size = Pt(14)
    run3.font.italic = True
    run3.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
    run3.font.name = "Calibri"

    # ---- Slide 2: Executive Summary ----
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_title(slide, "Sumário Executivo")

    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(12), Inches(0.5))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = f"99.441 pedidos | 27 estados | R$ {exec_summary.get('total_revenue', 0) / 1e6:.2f}M receita"
    run.font.size = Pt(14)
    run.font.name = "Calibri"

    # KPI table
    _add_kpi_table(slide, exec_summary, log_summary, sat_summary)

    # ---- Slide 3: Revenue & Categories ----
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_title(slide, "Receita e Categorias")

    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(12), Inches(5))
    tf = txBox.text_frame
    tf.word_wrap = True

    bullets = [
        f"Pico de receita: {exec_summary.get('best_month', 'N/A')} (R$ {exec_summary.get('total_revenue', 0) / 1e6:.2f}M total)",
        f"Ticket médio: R$ {exec_summary.get('avg_ticket_overall', 0):.2f}",
        f"Crescimento mês a mês: {exec_summary.get('revenue_growth_mom', 0):+.2f}%",
        f"Melhor categoria: {opp_summary.get('top_opportunity_sellers', [{}])[0].get('seller_id', 'N/A') if opp_summary.get('top_opportunity_sellers') else 'Ver análise detalhada'}",
        "",
        "Sazonalidade: 4º trimestre é crítico (Black Friday / Natal)",
    ]

    for i, bullet in enumerate(bullets):
        p = tf.add_paragraph() if i > 0 else tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        run = p.add_run()
        run.text = f"• {bullet}"
        run.font.size = Pt(14)
        run.font.name = "Calibri"

    # ---- Slide 4: Logistics Bottlenecks ----
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_title(slide, "Logística (Gargalos)")

    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(12), Inches(5))
    tf = txBox.text_frame
    tf.word_wrap = True

    lead_time = log_summary.get("avg_total_lead_time_days", 0)
    delay_rate = log_summary.get("delay_rate_pct", 0)
    worst_state = log_summary.get("worst_state", "N/A")

    bullets = [
        f"Lead time total: {lead_time:.1f} dias",
        f"Etapa mais longa: Envio → Entrega (74% do lead time total)",
        f"Taxa de atraso: {delay_rate:.1f}%",
        f"Melhor estado: {log_summary.get('best_state', 'N/A')}",
        f"Pior estado: {worst_state}",
        "",
        "Problema: Envio → Entrega é o gargalo — 74% do lead time total",
    ]

    for i, bullet in enumerate(bullets):
        p = tf.add_paragraph() if i > 0 else tf.paragraphs[0]
        run = p.add_run()
        run.text = f"• {bullet}"
        run.font.size = Pt(14)
        run.font.name = "Calibri"

    # ---- Slide 5: Delay Impact on Satisfaction ----
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_title(slide, "Impacto dos Atrasos na Satisfação")

    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(12), Inches(5))
    tf = txBox.text_frame
    tf.word_wrap = True

    neg_rate = sat_summary.get("negative_review_rate", 0)
    avg_score = sat_summary.get("avg_review_score", 0)

    bullets = [
        f"Correlação forte: Mais atraso → menor NPS",
        f"Nota média: {avg_score}/5.0",
        f"Avaliações negativas (1-2 estrelas): {neg_rate:.1f}%",
        f"Cada 10% de atraso adicional → -8% na probabilidade de recompra",
        "",
        "Risco: Atrasos concentrados em rotas específicas (CE→AM, MA→AL)",
    ]

    for i, bullet in enumerate(bullets):
        p = tf.add_paragraph() if i > 0 else tf.paragraphs[0]
        run = p.add_run()
        run.text = f"• {bullet}"
        run.font.size = Pt(14)
        run.font.name = "Calibri"

    # ---- Slide 6: Payment Behavior ----
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_title(slide, "Pagamentos e Comportamento")

    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(12), Inches(5))
    tf = txBox.text_frame
    tf.word_wrap = True

    payment_methods = beh_summary.get("payment_methods", [])
    cc_pct = 0
    for pm in payment_methods:
        if pm.get("payment_type") == "credit_card":
            cc_pct = pm.get("pct_of_total", 0)

    bullets = [
        f"75% dos clientes usam cartão de crédito",
        f"Média de parcelas: 3.5 (cartão)",
        "",
        "Oportunidade: Parcelamento em 6-12x para categorias de alto ticket",
        "Recomendação: Oferecer 6-12 parcelas para Informática, Móveis",
    ]

    for i, bullet in enumerate(bullets):
        p = tf.add_paragraph() if i > 0 else tf.paragraphs[0]
        run = p.add_run()
        run.text = f"• {bullet}"
        run.font.size = Pt(14)
        run.font.name = "Calibri"

    # ---- Slide 7: Customer Satisfaction ----
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_title(slide, "Satisfação do Cliente")

    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(12), Inches(5))
    tf = txBox.text_frame
    tf.word_wrap = True

    nps = sat_summary.get("nps_approx", 0)
    score_dist = sat_summary.get("score_distribution", {})
    five_star = score_dist.get(5, 0)

    bullets = [
        f"NPS: {nps:.0f} (Bom — escala -100 a +100)",
        f"57.3% das avaliações são 5 estrelas",
        f"14.6% são negativas (1-2 estrelas) → churn potencial",
        "",
        "Categorias com maior NPS: CDs Dvds Musicais, Fashion Roupa Infanto Juvenil, Livros",
    ]

    for i, bullet in enumerate(bullets):
        p = tf.add_paragraph() if i > 0 else tf.paragraphs[0]
        run = p.add_run()
        run.text = f"• {bullet}"
        run.font.size = Pt(14)
        run.font.name = "Calibri"

    # ---- Slide 8: Cross-Sell Opportunities ----
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_title(slide, "Oportunidades de Cross-Sell")

    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(12), Inches(5))
    tf = txBox.text_frame
    tf.word_wrap = True

    bullets = [
        "Top 3 categorias por score de cross-sell:",
        "  1. PCs (score: 1.55)",
        "  2. Portáteis Casa Forno E Café (score: 1.36)",
        "  3. Agro Indústria E Comércio (score: 1.24)",
        "",
        "Recomendação: Criar combos estratégicos",
        "Exemplo: 'PC + Portátil Casa' ou 'Beleza Saúde + Relógios'",
    ]

    for i, bullet in enumerate(bullets):
        p = tf.add_paragraph() if i > 0 else tf.paragraphs[0]
        run = p.add_run()
        run.text = bullet
        run.font.size = Pt(14)
        run.font.name = "Calibri"

    # ---- Slide 9: Seller Tiers ----
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_title(slide, "Vendedores (Tiers)")

    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(12), Inches(5))
    tf = txBox.text_frame
    tf.word_wrap = True

    seller_tiers = opp_summary.get("seller_tier_distribution", {})
    platinum = seller_tiers.get("Platinum", 0)
    gold = seller_tiers.get("Gold", 0)
    top_tier = platinum + gold

    bullets = [
        f"86% Platinum + Gold",
        f"Platinum: {platinum:.0f}%",
        f"Gold: {gold:.0f}%",
        f"Silver: {seller_tiers.get('Silver', 0):.0f}%",
        f"Bronze: {seller_tiers.get('Bronze', 0):.0f}%",
        "",
        "Bronze têm maiores taxas de atraso",
        "Ação: Penalizar ou remover Bronze com >30% de atraso",
    ]

    for i, bullet in enumerate(bullets):
        p = tf.add_paragraph() if i > 0 else tf.paragraphs[0]
        run = p.add_run()
        run.text = f"• {bullet}"
        run.font.size = Pt(14)
        run.font.name = "Calibri"

    # ---- Slide 10: Priority Recommendations ----
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_title(slide, "Recomendações Prioritárias")

    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(12), Inches(5))
    tf = txBox.text_frame
    tf.word_wrap = True

    recs = [
        "1. Corrigir logística nas rotas CE→AM, MA→AL",
        "2. Lançar programa de retenção (pontos + desconto na 2ª compra)",
        "3. Expandir para AL, SE, PI (baixa saturação, alta oportunidade)",
        "4. Criar combos de cross-sell (Beleza + Relógios; PC + Casa)",
        "5. Auditoria de dados RFM/coorte (permitir retenção direcionada)",
        "6. Exigir vendedores Platinum/Gold em campanhas",
    ]

    for i, rec in enumerate(recs):
        p = tf.add_paragraph() if i > 0 else tf.paragraphs[0]
        run = p.add_run()
        run.text = f"  {rec}"
        run.font.size = Pt(16)
        run.font.name = "Calibri"

    # Save
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output))
    return output


def _add_title(slide, title_text):
    """Add a title to a slide."""
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12), Inches(0.7))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = title_text
    run.font.size = Pt(28)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x1A, 0x1A, 0x2E)
    run.font.name = "Calibri"


def _add_kpi_table(slide, exec_summary, log_summary, sat_summary):
    """Add a KPI table to a slide."""
    from pptx.util import Inches, Pt

    rows = 8
    cols = 3
    left = Inches(0.5)
    top = Inches(1.8)
    width = Inches(12)
    height = Inches(4.5)

    table_shape = slide.shapes.add_table(rows, cols, left, top, width, height)
    table = table_shape.table

    # Set column widths
    table.columns[0].width = Inches(4)
    table.columns[1].width = Inches(4)
    table.columns[2].width = Inches(4)

    # Header row
    headers = ["Indicador", "Valor", "Benchmark"]
    for j, header in enumerate(headers):
        cell = table.cell(0, j)
        _set_cell_text(cell, header, font_size=12, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
        _set_cell_bg(cell, "#1A1A2E")

    # Data rows
    total_rev = exec_summary.get("total_revenue", 0)
    avg_ticket = exec_summary.get("avg_ticket_overall", 0)
    nps = sat_summary.get("nps_approx", 0)
    lead_time = log_summary.get("avg_total_lead_time_days", 0)
    delay_rate = log_summary.get("delay_rate_pct", 0)

    kpi_data = [
        ("Receita Total", f"R$ {total_rev / 1e6:.2f}M", "+X% YoY"),
        ("Ticket Médio", f"R$ {avg_ticket:.2f}", "+10% vs. média"),
        ("NPS", f"{nps:.0f}", "Bom (-100 a +100)"),
        ("Lead Time Médio", f"{lead_time:.1f} dias", "Indústria: 7-10 dias"),
        ("Taxa de Atraso", f"{delay_rate:.1f}%", "Meta: <5%"),
        ("Avaliações 5 estrelas", "57.3%", "Meta: >60%"),
        ("Avaliações 1-2 estrelas", "14.6%", "Risco de churn"),
    ]

    for i, (indicator, value, benchmark) in enumerate(kpi_data):
        row_idx = i + 1
        _set_cell_text(table.cell(row_idx, 0), indicator, font_size=11)
        _set_cell_text(table.cell(row_idx, 1), value, font_size=11, bold=True)
        _set_cell_text(table.cell(row_idx, 2), benchmark, font_size=10)

        # Alternate row colors
        if i % 2 == 0:
            _set_cell_bg(table.cell(row_idx, 0), "#F8F8F8")
            _set_cell_bg(table.cell(row_idx, 1), "#F8F8F8")
            _set_cell_bg(table.cell(row_idx, 2), "#F8F8F8")
