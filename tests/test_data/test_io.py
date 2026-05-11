import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fase_1.data import io


def test_load_csv_raises_not_implemented_error():
    try:
        io.load_csv("dummy.csv")
        assert False, "Expected NotImplementedError"
    except NotImplementedError:
        pass


def test_load_shapefile_raises_not_implemented_error():
    try:
        io.load_shapefile("dummy.shp")
        assert False, "Expected NotImplementedError"
    except NotImplementedError:
        pass


def test_save_parquet_raises_not_implemented_error():
    import pandas as pd
    df = pd.DataFrame({"a": [1]})
    try:
        io.save_parquet(df, "dummy.parquet")
        assert False, "Expected NotImplementedError"
    except NotImplementedError:
        pass


def test_all_functions_importable_from_module():
    assert callable(io.load_csv)
    assert callable(io.load_shapefile)
    assert callable(io.save_parquet)
