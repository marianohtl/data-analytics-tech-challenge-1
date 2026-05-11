from pathlib import Path

import pandas as pd

from .config import CATEGORY_MAP_PT_TO_EN, CATEGORY_MAP_EN_TO_PT


def get_pt_to_en_map() -> dict[str, str]:
    return CATEGORY_MAP_PT_TO_EN.copy()


def get_en_to_pt_map() -> dict[str, str]:
    return CATEGORY_MAP_EN_TO_PT.copy()


def add_category_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    pt_map = get_pt_to_en_map()
    df["product_category_name_en"] = df["product_category_name"].map(pt_map)
    df["product_category_name_pt"] = df["product_category_name"]
    return df
