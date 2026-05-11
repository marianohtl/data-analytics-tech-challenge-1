import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd

from fase_1.data import validate


@pytest.fixture
def valid_datasets():
    return {
        "growth_revenue": pd.DataFrame({
            "customer_state": ["SP", "RJ", "MG", "SP", "RS"],
            "order_purchase_timestamp": pd.to_datetime([
                "2017-01-01", "2017-06-15", "2017-12-31", "2018-03-15", "2018-09-01"
            ]),
            "price": [10.0, 20.0, 30.0, 40.0, 50.0],
            "freight_value": [5.0, 6.0, 7.0, 8.0, 9.0],
        }),
        "logistics_sla": pd.DataFrame({
            "customer_state": ["PR", "SC", "BA", "PR"],
            "order_purchase_timestamp": pd.to_datetime([
                "2017-02-01", "2017-07-15", "2017-11-30", "2018-04-10"
            ]),
            "review_score": [5, 4, 3, 2],
        }),
    }


@pytest.fixture
def invalid_uf_datasets():
    return {
        "bad_data": pd.DataFrame({
            "customer_state": ["SP", "RJ", "XX", "ZZ"],
            "price": [10.0, 20.0, 30.0, 40.0],
        }),
    }


@pytest.fixture
def invalid_timestamp_datasets():
    return {
        "future_data": pd.DataFrame({
            "customer_state": ["SP"],
            "order_purchase_timestamp": pd.to_datetime(["2025-01-01"]),
        }),
    }


@pytest.fixture
def negative_value_datasets():
    return {
        "bad_values": pd.DataFrame({
            "customer_state": ["SP", "RJ"],
            "price": [-10.0, 20.0],
            "freight_value": [5.0, -3.0],
        }),
    }


class TestValidateRowCounts:
    def test_passes_with_correct_counts(self, tmp_path, valid_datasets):
        # Save datasets to parquet
        processed_files = {}
        expected_counts = {}
        for name, df in valid_datasets.items():
            filepath = tmp_path / f"{name}.parquet"
            df.to_parquet(filepath, engine="pyarrow", index=False)
            processed_files[name] = filepath
            expected_counts[name] = len(df)

        result = validate.validate_row_counts(processed_files, expected_counts)
        assert result == {"growth_revenue": True, "logistics_sla": True}

    def test_fails_with_wrong_counts(self, tmp_path, valid_datasets):
        processed_files = {}
        expected_counts = {}
        for name, df in valid_datasets.items():
            filepath = tmp_path / f"{name}.parquet"
            df.to_parquet(filepath, engine="pyarrow", index=False)
            processed_files[name] = filepath
            expected_counts[name] = len(df) + 100  # Wrong count

        with pytest.raises(validate.ValidationError):
            validate.validate_row_counts(processed_files, expected_counts)

    def test_raises_on_missing_file(self):
        with pytest.raises(validate.ValidationError):
            validate.validate_row_counts(
                {"missing": Path("/nonexistent/file.parquet")},
                {"missing": 10},
            )


class TestValidateStateColumn:
    def test_passes_when_all_have_state(self, valid_datasets):
        result = validate.validate_state_column(valid_datasets)
        assert result == {"growth_revenue": True, "logistics_sla": True}

    def test_fails_when_missing_state(self):
        datasets = {
            "no_state": pd.DataFrame({"a": [1, 2]}),
            "has_state": pd.DataFrame({"customer_state": ["SP", "RJ"]}),
        }
        with pytest.raises(validate.ValidationError):
            validate.validate_state_column(datasets)

    def test_raises_on_missing_state(self):
        datasets = {
            "no_state": pd.DataFrame({"a": [1, 2]}),
        }
        with pytest.raises(validate.ValidationError):
            validate.validate_state_column(datasets)

    def test_accepts_state_column(self):
        datasets = {
            "data": pd.DataFrame({"state": ["SP", "RJ"]}),
        }
        result = validate.validate_state_column(datasets)
        assert result["data"] is True

    def test_accepts_uf_column(self):
        datasets = {
            "data": pd.DataFrame({"uf": ["SP", "RJ"]}),
        }
        result = validate.validate_state_column(datasets)
        assert result["data"] is True


class TestValidateValidUfs:
    def test_passes_with_valid_ufs(self, valid_datasets):
        result = validate.validate_valid_ufs(valid_datasets)
        assert result == {"growth_revenue": True, "logistics_sla": True}

    def test_fails_with_invalid_ufs(self, invalid_uf_datasets):
        with pytest.raises(validate.ValidationError):
            validate.validate_valid_ufs(invalid_uf_datasets)

    def test_skips_when_no_state_column(self):
        datasets = {
            "no_state": pd.DataFrame({"a": [1, 2]}),
        }
        result = validate.validate_valid_ufs(datasets)
        assert result == {"no_state": True}

    def test_skips_when_all_null(self):
        datasets = {
            "null_state": pd.DataFrame({"customer_state": [None, None]}),
        }
        result = validate.validate_valid_ufs(datasets)
        assert result == {"null_state": True}


class TestValidateTimestamps:
    def test_passes_with_valid_timestamps(self, valid_datasets):
        result = validate.validate_timestamps(valid_datasets)
        assert result == {"growth_revenue": True, "logistics_sla": True}

    def test_fails_with_future_timestamps(self, invalid_timestamp_datasets):
        with pytest.raises(validate.ValidationError):
            validate.validate_timestamps(invalid_timestamp_datasets)

    def test_fails_with_past_timestamps(self):
        datasets = {
            "old_data": pd.DataFrame({
                "order_timestamp": pd.to_datetime(["2010-01-01", "2011-06-15"]),
            }),
        }
        with pytest.raises(validate.ValidationError):
            validate.validate_timestamps(datasets, min_year=2016, max_year=2018)

    def test_skips_when_no_timestamp_columns(self):
        datasets = {
            "no_ts": pd.DataFrame({"a": [1, 2], "b": [3, 4]}),
        }
        result = validate.validate_timestamps(datasets)
        assert result == {"no_ts": True}


class TestValidateNonNegativeValues:
    def test_passes_with_non_negative(self, valid_datasets):
        result = validate.validate_non_negative_values(valid_datasets)
        assert result == {"growth_revenue": True, "logistics_sla": True}

    def test_fails_with_negative_values(self, negative_value_datasets):
        with pytest.raises(validate.ValidationError):
            validate.validate_non_negative_values(negative_value_datasets)

    def test_skips_when_no_numeric_cols(self):
        datasets = {
            "no_numeric": pd.DataFrame({"name": ["alice", "bob"]}),
        }
        result = validate.validate_non_negative_values(datasets)
        assert result == {"no_numeric": True}


class TestValidateShapefile:
    def test_returns_shapefile_loaded_false_on_missing(self):
        result = validate.validate_shapefile("/nonexistent/path.shp")
        assert result["shapefile_loaded"] is False

    def test_returns_valid_when_shapefile_exists(self):
        from fase_1.data.config import SHAPESOURCE_DIR, SHAPEFILE_NAME
        filepath = SHAPESOURCE_DIR / SHAPEFILE_NAME
        if filepath.exists():
            result = validate.validate_shapefile(str(filepath))
            assert result["shapefile_loaded"] is True


class TestValidateAll:
    def test_returns_all_validation_categories(self, valid_datasets, tmp_path):
        # Save to parquet
        processed_files = {}
        expected_counts = {}
        for name, df in valid_datasets.items():
            filepath = tmp_path / f"{name}.parquet"
            df.to_parquet(filepath, engine="pyarrow", index=False)
            processed_files[name] = filepath
            expected_counts[name] = len(df)

        from fase_1.data.config import SHAPESOURCE_DIR, SHAPEFILE_NAME
        shapefile_path = str(SHAPESOURCE_DIR / SHAPEFILE_NAME) if (SHAPESOURCE_DIR / SHAPEFILE_NAME).exists() else None

        result = validate.validate_all(
            valid_datasets,
            processed_files,
            expected_counts,
            shapefile_path,
        )
        assert "row_counts" in result
        assert "state_column" in result
        assert "valid_ufs" in result
        assert "timestamps" in result
        assert "non_negative" in result
        assert "shapefile" in result

    def test_all_pass_on_valid_data(self, valid_datasets, tmp_path):
        processed_files = {}
        expected_counts = {}
        for name, df in valid_datasets.items():
            filepath = tmp_path / f"{name}.parquet"
            df.to_parquet(filepath, engine="pyarrow", index=False)
            processed_files[name] = filepath
            expected_counts[name] = len(df)

        from fase_1.data.config import SHAPESOURCE_DIR, SHAPEFILE_NAME
        shapefile_path = str(SHAPESOURCE_DIR / SHAPEFILE_NAME) if (SHAPESOURCE_DIR / SHAPEFILE_NAME).exists() else None

        result = validate.validate_all(
            valid_datasets,
            processed_files,
            expected_counts,
            shapefile_path,
        )
        assert result["state_column"] == {"growth_revenue": True, "logistics_sla": True}
        assert result["valid_ufs"] == {"growth_revenue": True, "logistics_sla": True}
        assert result["timestamps"] == {"growth_revenue": True, "logistics_sla": True}
        assert result["non_negative"] == {"growth_revenue": True, "logistics_sla": True}
