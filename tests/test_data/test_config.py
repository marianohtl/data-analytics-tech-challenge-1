from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fase_1.data import config


def test_source_dir_points_to_correct_path():
    expected = Path(__file__).resolve().parents[2] / "data" / "source"
    assert config.SOURCE_DIR == expected
    assert config.SOURCE_DIR.exists()


def test_processed_dir_points_to_correct_path():
    expected = Path(__file__).resolve().parents[2] / "data" / "processed"
    assert config.PROCESSED_DIR == expected


def test_shapesource_dir_points_to_correct_path():
    expected = Path(__file__).resolve().parents[2] / "data" / "shapefiles"
    assert config.SHAPESOURCE_DIR == expected
    assert config.SHAPESOURCE_DIR.exists()


def test_category_map_is_dict_with_expected_keys():
    assert isinstance(config.CATEGORY_MAP, dict)
    assert "health" in config.CATEGORY_MAP
    assert "beauty" in config.CATEGORY_MAP
    assert "electronics" in config.CATEGORY_MAP
    assert "books" in config.CATEGORY_MAP


def test_column_mappings_is_accessible():
    assert isinstance(config.COLUMN_MAPPINGS, dict)
    assert "orders" in config.COLUMN_MAPPINGS
    assert "products" in config.COLUMN_MAPPINGS
    assert "customers" in config.COLUMN_MAPPINGS


def test_file_names_accessible():
    assert isinstance(config.FILE_NAMES, dict)
    assert "orders" in config.FILE_NAMES
    assert config.FILE_NAMES["orders"] == "olist_orders_dataset.csv"


def test_shapefile_name_accessible():
    assert config.SHAPEFILE_NAME == "BrasilUFPolygon.shp"
