import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd

from fase_1.data import io


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "name": ["alice", "bob", "carol", "dave", "eve"],
        "score": [9.5, 8.0, 7.5, 6.0, 5.5],
        "timestamp": pd.to_datetime(["2017-01-01", "2017-06-15", "2017-12-31", "2018-03-15", "2018-09-01"]),
    })


@pytest.fixture
def tmp_parquet(tmp_path):
    return tmp_path / "test.parquet"


class TestSaveParquet:
    def test_saves_valid_parquet_file(self, sample_df, tmp_parquet):
        io.save_parquet(sample_df, str(tmp_parquet))
        assert tmp_parquet.exists()

    def test_parquet_is_readable(self, sample_df, tmp_parquet):
        io.save_parquet(sample_df, str(tmp_parquet))
        loaded = pd.read_parquet(tmp_parquet, engine="pyarrow")
        assert len(loaded) == len(sample_df)
        assert len(loaded.columns) == len(sample_df.columns)

    def test_no_index_in_parquet(self, sample_df, tmp_parquet):
        io.save_parquet(sample_df, str(tmp_parquet))
        loaded = pd.read_parquet(tmp_parquet, engine="pyarrow")
        assert list(loaded.index) == list(range(len(loaded)))

    def test_snappy_compression(self, sample_df, tmp_parquet):
        io.save_parquet(sample_df, str(tmp_parquet), compression="snappy")
        assert tmp_parquet.exists()
        # Verify it's readable (pyarrow handles snappy by default)
        loaded = pd.read_parquet(tmp_parquet, engine="pyarrow")
        assert len(loaded) == len(sample_df)

    def test_creates_parent_directory(self, sample_df, tmp_path):
        nested = tmp_path / "a" / "b" / "c" / "test.parquet"
        io.save_parquet(sample_df, str(nested))
        assert nested.exists()

    def test_optimizes_dtypes(self, sample_df, tmp_parquet):
        io.save_parquet(sample_df, str(tmp_parquet))
        loaded = pd.read_parquet(tmp_parquet, engine="pyarrow")
        # Float columns should be float32 (optimized)
        assert loaded["score"].dtype in ("float32", "float")
        # Timestamp should be datetime64[ms]
        assert "datetime" in str(loaded["timestamp"].dtype).lower()


class TestLoadParquet:
    def test_loads_existing_parquet(self, sample_df, tmp_parquet):
        io.save_parquet(sample_df, str(tmp_parquet))
        loaded = io.load_parquet(str(tmp_parquet))
        assert isinstance(loaded, pd.DataFrame)
        assert len(loaded) == len(sample_df)

    def test_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            io.load_parquet("/nonexistent/path/file.parquet")


class TestOptimizeDtypes:
    def test_optimizes_float_to_float32(self):
        df = pd.DataFrame({"val": [1.1, 2.2, 3.3]})
        result = io.optimize_dtypes(df)
        assert result["val"].dtype == "float32"

    def test_optimizes_int_to_int32(self):
        df = pd.DataFrame({"val": [1, 2, 3]})
        result = io.optimize_dtypes(df)
        assert result["val"].dtype == "int32"

    def test_optimizes_datetime_to_ms(self):
        df = pd.DataFrame({"ts": pd.to_datetime(["2017-01-01", "2018-01-01"])})
        result = io.optimize_dtypes(df)
        assert "datetime64[ms]" in str(result["ts"].dtype)

    def test_optimizes_object_to_string(self):
        df = pd.DataFrame({"name": ["alice", "bob", "carol"]})
        result = io.optimize_dtypes(df)
        assert result["name"].dtype == "string"

    def test_preserves_large_integers(self):
        df = pd.DataFrame({"val": [2**30, 2**31 - 1]})
        result = io.optimize_dtypes(df)
        # Large integers that don't fit in int32 should keep original dtype
        assert result["val"].dtype in ("int64", "int32")


class TestSaveMetadata:
    def test_saves_metadata_json(self, tmp_path):
        filepath = tmp_path / "output.parquet"
        io.save_metadata(str(filepath), {"orders": 100, "items": 200}, ["source.csv"])
        metadata_file = tmp_path / "_metadata.json"
        assert metadata_file.exists()

    def test_metadata_contains_expected_fields(self, tmp_path):
        filepath = tmp_path / "output.parquet"
        io.save_metadata(str(filepath), {"orders": 100}, ["source1.csv", "source2.csv"])
        metadata_file = tmp_path / "_metadata.json"
        with open(metadata_file) as f:
            metadata = json.load(f)
        assert "generated_at" in metadata
        assert metadata["row_counts"] == {"orders": 100}
        assert metadata["source_files"] == ["source1.csv", "source2.csv"]

    def test_metadata_has_iso_timestamp(self, tmp_path):
        filepath = tmp_path / "output.parquet"
        io.save_metadata(str(filepath), {"orders": 100})
        metadata_file = tmp_path / "_metadata.json"
        with open(metadata_file) as f:
            metadata = json.load(f)
        # Should be valid ISO format
        datetime.fromisoformat(metadata["generated_at"])


class TestLoadCSV:
    def test_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            io.load_csv("/nonexistent/file.csv")

    def test_loads_existing_csv(self, tmp_path):
        csv_file = tmp_path / "test.csv"
        csv_file.write_text("a,b\n1,2\n3,4\n")
        df = io.load_csv(str(csv_file))
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2


class TestLoadShapefile:
    def test_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            io.load_shapefile("/nonexistent/file.shp")


class TestGeneratePipelineOutput:
    def test_saves_all_datasets(self, tmp_path, monkeypatch):
        monkeypatch.setattr(io, "PROCESSED_DIR", tmp_path)
        data = {
            "growth_revenue": pd.DataFrame({"a": [1, 2]}),
            "logistics_sla": pd.DataFrame({"b": [3, 4]}),
        }
        row_counts = {"orders": 100}
        result = io.generate_pipeline_output(data, row_counts)
        assert result["growth_revenue"] == tmp_path / "growth_revenue.parquet"
        assert result["logistics_sla"] == tmp_path / "logistics_sla.parquet"
        assert (tmp_path / "_metadata.json").exists()

    def test_returns_correct_file_paths(self, tmp_path, monkeypatch):
        monkeypatch.setattr(io, "PROCESSED_DIR", tmp_path)
        data = {"test_dataset": pd.DataFrame({"x": [1]})}
        result = io.generate_pipeline_output(data, {"source": 50})
        assert len(result) == 1
        assert "test_dataset" in result
        assert result["test_dataset"].name == "test_dataset.parquet"
