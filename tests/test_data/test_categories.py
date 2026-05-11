from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd
import pytest

from fase_1.data.categories import (
    get_pt_to_en_map,
    get_en_to_pt_map,
    add_category_columns,
)
from fase_1.data.config import (
    CATEGORY_MAP,
    CATEGORY_MAP_PT_TO_EN,
    CATEGORY_MAP_EN_TO_PT,
)


class TestGetPtToEnMap:
    def test_returns_dict(self):
        result = get_pt_to_en_map()
        assert isinstance(result, dict)

    def test_returns_copy_not_same_object(self):
        a = get_pt_to_en_map()
        b = get_pt_to_en_map()
        assert a is not b

    def test_contains_expected_mappings(self):
        result = get_pt_to_en_map()
        assert result.get("saude") == "health"
        assert result.get("beleza") == "beauty"
        assert result.get("livros") == "books"
        assert result.get("eletronicos") == "electronics"

    def test_contains_all_category_map_values_as_keys(self):
        result = get_pt_to_en_map()
        for v in CATEGORY_MAP.values():
            assert v in result

    def test_size_matches_category_map(self):
        result = get_pt_to_en_map()
        unique_pt_values = len(set(CATEGORY_MAP.values()))
        assert len(result) == unique_pt_values

    def test_no_duplicate_pt_keys(self):
        result = get_pt_to_en_map()
        assert len(result) == len(set(result.keys()))

    def test_all_values_are_strings(self):
        result = get_pt_to_en_map()
        for k, v in result.items():
            assert isinstance(k, str)
            assert isinstance(v, str)

    def test_unmapped_pt_returns_none_in_map(self):
        result = get_pt_to_en_map()
        assert "nonexistent_category_xyz" not in result

    def test_contains_automotive_mapping(self):
        result = get_pt_to_en_map()
        assert result.get("automotivo") == "automotive"

    def test_contains_clothing_mapping(self):
        result = get_pt_to_en_map()
        assert result.get("vestuário") == "clothing"

    def test_contains_baby_mapping(self):
        result = get_pt_to_en_map()
        assert result.get("bebê") == "baby"


class TestGetEnToPtMap:
    def test_returns_dict(self):
        result = get_en_to_pt_map()
        assert isinstance(result, dict)

    def test_returns_copy_not_same_object(self):
        a = get_en_to_pt_map()
        b = get_en_to_pt_map()
        assert a is not b

    def test_contains_expected_mappings(self):
        result = get_en_to_pt_map()
        assert result.get("health") == "saude"
        assert result.get("beauty") == "beleza"
        assert result.get("books") == "livros"
        assert result.get("electronics") == "eletronicos"

    def test_contains_all_category_map_keys_as_keys(self):
        result = get_en_to_pt_map()
        for k in CATEGORY_MAP.keys():
            assert k in result

    def test_size_matches_category_map(self):
        result = get_en_to_pt_map()
        assert len(result) == len(CATEGORY_MAP)

    def test_all_values_are_strings(self):
        result = get_en_to_pt_map()
        for k, v in result.items():
            assert isinstance(k, str)
            assert isinstance(v, str)

    def test_contains_automotive_mapping(self):
        result = get_en_to_pt_map()
        assert result.get("automotive") == "automotivo"

    def test_contains_clothing_mapping(self):
        result = get_en_to_pt_map()
        assert result.get("clothing") == "vestuário"

    def test_contains_baby_mapping(self):
        result = get_en_to_pt_map()
        assert result.get("baby") == "bebê"


class TestAddCategoryColumns:
    def _make_products_df(self):
        return pd.DataFrame({
            "product_id": ["prod_001", "prod_002", "prod_003", "prod_004"],
            "product_category_name": ["eletronicos", "saude", "nonexistent_cat", "livros"],
            "product_name_lenght": [10, 12, 8, 15],
        })

    def test_returns_dataframe(self):
        df = self._make_products_df()
        result = add_category_columns(df)
        assert isinstance(result, pd.DataFrame)

    def test_adds_product_category_name_en_column(self):
        df = self._make_products_df()
        result = add_category_columns(df)
        assert "product_category_name_en" in result.columns

    def test_adds_product_category_name_pt_column(self):
        df = self._make_products_df()
        result = add_category_columns(df)
        assert "product_category_name_pt" in result.columns

    def test_preserves_original_columns(self):
        df = self._make_products_df()
        result = add_category_columns(df)
        for col in df.columns:
            assert col in result.columns

    def test_does_not_modify_original_dataframe(self):
        df = self._make_products_df()
        original_cols = list(df.columns)
        add_category_columns(df)
        assert list(df.columns) == original_cols

    def test_en_column_has_correct_mappings(self):
        df = self._make_products_df()
        result = add_category_columns(df)
        assert result.iloc[0]["product_category_name_en"] == "electronics"
        assert result.iloc[1]["product_category_name_en"] == "health"
        assert result.iloc[3]["product_category_name_en"] == "books"

    def test_unmapped_category_gets_none(self):
        df = self._make_products_df()
        result = add_category_columns(df)
        assert pd.isna(result.iloc[2]["product_category_name_en"])

    def test_pt_column_matches_original_category_name(self):
        df = self._make_products_df()
        result = add_category_columns(df)
        assert list(result["product_category_name_pt"]) == list(df["product_category_name"])

    def test_row_count_unchanged(self):
        df = self._make_products_df()
        result = add_category_columns(df)
        assert len(result) == len(df)

    def test_all_columns_correct_count(self):
        df = self._make_products_df()
        result = add_category_columns(df)
        assert len(result.columns) == len(df.columns) + 2

    def test_empty_dataframe(self):
        df = pd.DataFrame({
            "product_id": [],
            "product_category_name": [],
        })
        result = add_category_columns(df)
        assert "product_category_name_en" in result.columns
        assert "product_category_name_pt" in result.columns
        assert len(result) == 0

    def test_all_none_category(self):
        df = pd.DataFrame({
            "product_id": ["p1", "p2"],
            "product_category_name": [None, None],
        })
        result = add_category_columns(df)
        assert pd.isna(result.iloc[0]["product_category_name_en"])
        assert pd.isna(result.iloc[1]["product_category_name_en"])

    def test_multiple_products_same_category(self):
        df = pd.DataFrame({
            "product_id": ["p1", "p2", "p3"],
            "product_category_name": ["eletronicos", "eletronicos", "livros"],
        })
        result = add_category_columns(df)
        assert result.iloc[0]["product_category_name_en"] == "electronics"
        assert result.iloc[1]["product_category_name_en"] == "electronics"
        assert result.iloc[2]["product_category_name_en"] == "books"


class TestMappingConsistency:
    def test_inversion_symmetry_en_to_pt_to_en(self):
        en_to_pt = get_en_to_pt_map()
        pt_to_en = get_pt_to_en_map()
        for en, pt in en_to_pt.items():
            result = pt_to_en.get(pt)
            assert result is not None, f"PT key '{pt}' (from EN '{en}') not in pt_to_en"
            assert en_to_pt.get(result) == pt, f"Broken round-trip for {en} -> {pt} -> {result}"

    def test_inversion_symmetry_pt_to_en_to_pt(self):
        en_to_pt = get_en_to_pt_map()
        pt_to_en = get_pt_to_en_map()
        for pt, en in pt_to_en.items():
            assert en_to_pt.get(en) == pt, f"Broken symmetry for {pt} -> {en}"

    def test_config_mappings_are_consistent_with_functions(self):
        assert get_en_to_pt_map() == CATEGORY_MAP_EN_TO_PT
        assert get_pt_to_en_map() == CATEGORY_MAP_PT_TO_EN

    def test_category_map_keys_match_en_to_pt_keys(self):
        en_to_pt = get_en_to_pt_map()
        assert set(CATEGORY_MAP.keys()) == set(en_to_pt.keys())

    def test_category_map_values_match_pt_to_en_keys(self):
        pt_to_en = get_pt_to_en_map()
        assert set(CATEGORY_MAP.values()) == set(pt_to_en.keys())

    def test_no_en_key_missing_in_pt_to_en(self):
        en_to_pt = get_en_to_pt_map()
        pt_to_en = get_pt_to_en_map()
        for en in en_to_pt.keys():
            pt = en_to_pt[en]
            assert pt in pt_to_en, f"Portuguese '{pt}' (from EN '{en}') not found in pt_to_en"

    def test_no_pt_key_missing_in_en_to_pt(self):
        en_to_pt = get_en_to_pt_map()
        pt_to_en = get_pt_to_en_map()
        for pt in pt_to_en.keys():
            en = pt_to_en[pt]
            assert en in en_to_pt, f"English '{en}' (from PT '{pt}') not found in en_to_pt"
