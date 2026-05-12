"""
Testes unitários para o módulo de geração de apresentações PowerPoint.
"""

from __future__ import annotations

import pytest
from pathlib import Path

from fase_1.presentation.pptx_generator import generate_presentation


@pytest.fixture
def sample_summaries():
    """Sample summary data for testing."""
    return {
        "exec_summary": {
            "total_revenue": 16570000,
            "avg_ticket_overall": 140.87,
            "total_orders": 99441,
            "best_month": "2017-11",
            "revenue_growth_mom": 5.2,
        },
        "log_summary": {
            "avg_total_lead_time_days": 12.5,
            "delay_rate_pct": 7.7,
            "best_state": "AL",
            "worst_state": "AC",
        },
        "sat_summary": {
            "nps_approx": 58,
            "avg_review_score": 4.02,
            "negative_review_rate": 16.4,
            "score_distribution": {"5": 57.3, "4": 19.2, "3": 8.2, "2": 3.2, "1": 11.4},
        },
        "beh_summary": {
            "payment_methods": [
                {"payment_type": "credit_card", "pct_of_total": 75.2},
                {"payment_type": "boleto", "pct_of_total": 19.5},
            ],
            "rfm_distribution": {"Champions": 1000, "Loyal": 2000},
            "repeat_purchase_rate": 2.5,
            "avg_customer_lifetime_value": 154.1,
        },
        "opp_summary": {
            "seller_tier_distribution": {
                "Platinum": 41.7,
                "Gold": 44.2,
                "Silver": 6.1,
                "Bronze": 7.9,
            },
            "top_opportunity_routes": [
                {"route": "SP → SP", "delay_rate_pct": 6.92},
                {"route": "SP → RJ", "delay_rate_pct": 16.6},
            ],
            "top_opportunity_sellers": [
                {"seller_id": "seller-001", "nps_score": 85, "total_revenue": 50000},
            ],
            "category_quadrant_distribution": {"Star": 17, "Cash Cow": 20},
            "high_potential_states": [
                {"uf": "SP", "opportunity_score": 0.73},
            ],
        },
    }


class TestGeneratePresentation:
    def test_creates_file(self, tmp_path, sample_summaries):
        output = tmp_path / "test_presentation.pptx"
        result = generate_presentation(
            output_path=str(output),
            exec_summary=sample_summaries["exec_summary"],
            log_summary=sample_summaries["log_summary"],
            sat_summary=sample_summaries["sat_summary"],
            beh_summary=sample_summaries["beh_summary"],
            opp_summary=sample_summaries["opp_summary"],
        )
        assert result.exists()
        assert result == output

    def test_creates_parent_directory(self, tmp_path, sample_summaries):
        output = tmp_path / "subdir" / "presentation.pptx"
        result = generate_presentation(
            output_path=str(output),
            exec_summary=sample_summaries["exec_summary"],
            log_summary=sample_summaries["log_summary"],
            sat_summary=sample_summaries["sat_summary"],
            beh_summary=sample_summaries["beh_summary"],
            opp_summary=sample_summaries["opp_summary"],
        )
        assert result.exists()

    def test_returns_path(self, tmp_path, sample_summaries):
        output = tmp_path / "test.pptx"
        result = generate_presentation(
            output_path=str(output),
            exec_summary=sample_summaries["exec_summary"],
            log_summary=sample_summaries["log_summary"],
            sat_summary=sample_summaries["sat_summary"],
            beh_summary=sample_summaries["beh_summary"],
            opp_summary=sample_summaries["opp_summary"],
        )
        assert isinstance(result, Path)

    def test_has_exactly_10_slides(self, tmp_path, sample_summaries):
        output = tmp_path / "test.pptx"
        result = generate_presentation(
            output_path=str(output),
            exec_summary=sample_summaries["exec_summary"],
            log_summary=sample_summaries["log_summary"],
            sat_summary=sample_summaries["sat_summary"],
            beh_summary=sample_summaries["beh_summary"],
            opp_summary=sample_summaries["opp_summary"],
        )

        from pptx import Presentation
        prs = Presentation(str(result))
        assert len(prs.slides) == 10

    def test_slide_1_has_title(self, tmp_path, sample_summaries):
        output = tmp_path / "test.pptx"
        generate_presentation(
            output_path=str(output),
            exec_summary=sample_summaries["exec_summary"],
            log_summary=sample_summaries["log_summary"],
            sat_summary=sample_summaries["sat_summary"],
            beh_summary=sample_summaries["beh_summary"],
            opp_summary=sample_summaries["opp_summary"],
        )

        from pptx import Presentation
        prs = Presentation(str(output))
        slide1 = prs.slides[0]
        text_content = _get_all_text(slide1)
        assert "RELATÓRIO EXECUTIVO" in text_content
        assert "Olist" in text_content

    def test_slide_2_has_kpi_table(self, tmp_path, sample_summaries):
        output = tmp_path / "test.pptx"
        generate_presentation(
            output_path=str(output),
            exec_summary=sample_summaries["exec_summary"],
            log_summary=sample_summaries["log_summary"],
            sat_summary=sample_summaries["sat_summary"],
            beh_summary=sample_summaries["beh_summary"],
            opp_summary=sample_summaries["opp_summary"],
        )

        from pptx import Presentation
        prs = Presentation(str(output))
        slide2 = prs.slides[1]
        text_content = _get_all_text(slide2)
        assert "Sumário Executivo" in text_content
        assert "Receita Total" in text_content
        assert "Ticket Médio" in text_content
        assert "NPS" in text_content

    def test_slide_10_has_recommendations(self, tmp_path, sample_summaries):
        output = tmp_path / "test.pptx"
        generate_presentation(
            output_path=str(output),
            exec_summary=sample_summaries["exec_summary"],
            log_summary=sample_summaries["log_summary"],
            sat_summary=sample_summaries["sat_summary"],
            beh_summary=sample_summaries["beh_summary"],
            opp_summary=sample_summaries["opp_summary"],
        )

        from pptx import Presentation
        prs = Presentation(str(output))
        slide10 = prs.slides[9]
        text_content = _get_all_text(slide10)
        assert "Recomendações Prioritárias" in text_content
        assert "Corrigir logística" in text_content
        assert "programa de retenção" in text_content


def _get_all_text(slide):
    """Extract all text from a slide, including tables."""
    texts = []
    for shape in slide.shapes:
        if shape.has_table:
            table = shape.table
            for row in table.rows:
                for cell in row.cells:
                    texts.append(cell.text)
        elif shape.has_text_frame:
            for paragraph in shape.text_frame.paragraphs:
                texts.append(paragraph.text)
    return " ".join(texts)
