import pandas as pd
import geopandas as gpd


def load_csv(filepath: str) -> pd.DataFrame:
    raise NotImplementedError("load_csv is not implemented yet")


def load_shapefile(filepath: str) -> gpd.GeoDataFrame:
    raise NotImplementedError("load_shapefile is not implemented yet")


def save_parquet(df: pd.DataFrame, filepath: str, compression: str = "snappy") -> None:
    raise NotImplementedError("save_parquet is not implemented yet")
