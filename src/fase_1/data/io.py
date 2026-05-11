"""
Entrada e saída de dados.

Funções para:
- Carregar CSVs e shapefiles
- Salvar datasets como parquet com schema otimizado
- Gerar metadados dos arquivos processados
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd

from .config import PROCESSED_DIR

logger = logging.getLogger(__name__)


def load_csv(filepath: str) -> pd.DataFrame:
    """Carrega um arquivo CSV como DataFrame."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {filepath}")
    logger.info("Carregando CSV: %s", filepath)
    df = pd.read_csv(filepath)
    logger.info("  %d rows, %d columns", len(df), len(df.columns))
    return df


def load_shapefile(filepath: str) -> gpd.GeoDataFrame:
    """Carrega um shapefile como GeoDataFrame."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Shapefile not found: {filepath}")
    logger.info("Carregando shapefile: %s", filepath)
    gdf = gpd.read_file(filepath)
    logger.info("  %d features", len(gdf))
    return gdf


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Otimiza dtypes de um DataFrame para节省 espaço em parquet.

    - datetime64[ms] para timestamps
    - float32 para colunas float
    - int32 para colunas int menores
    - string para colunas de texto
    """
    df = df.copy()

    for col in df.columns:
        dtype = df[col].dtype

        # Datetime columns
        if pd.api.types.is_datetime64_any_dtype(dtype):
            df[col] = df[col].astype("datetime64[ms]")

        # Float columns -> float32
        elif pd.api.types.is_float_dtype(dtype):
            df[col] = df[col].astype("float32")

        # Integer columns -> int32 if values fit
        elif pd.api.types.is_integer_dtype(dtype):
            try:
                df[col] = df[col].astype("int32")
            except (OverflowError, ValueError):
                pass  # Keep original dtype if values don't fit

        # Object columns that look like strings -> string
        elif pd.api.types.is_object_dtype(dtype):
            non_null = df[col].dropna()
            if len(non_null) > 0 and all(isinstance(v, str) for v in non_null.head(1000)):
                df[col] = df[col].astype("string")

    return df


def save_parquet(df: pd.DataFrame, filepath: str, compression: str = "snappy") -> None:
    """
    Salva um DataFrame como arquivo parquet otimizado.

    - Compression: snappy (padrão)
    - Sem índice
    - Dtypes otimizados (datetime64[ms], float32, int32, string)
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Salvando parquet: %s (%d rows, %d cols)", filepath, len(df), len(df.columns))

    df_optimized = optimize_dtypes(df)
    df_optimized.to_parquet(path, engine="pyarrow", compression=compression, index=False)

    logger.info("  salvo: %s", path)


def save_metadata(filepath: str, row_counts: dict[str, int], source_files: list[str] | None = None) -> None:
    """
    Salva metadados de um arquivo parquet processado.

    Cria _metadata.json com:
    - timestamp: quando foi gerado
    - source_files: arquivos fonte utilizados
    - row_counts: contagem de rows por dataset fonte
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "row_counts": row_counts,
        "source_files": source_files or [],
    }

    metadata_path = path.parent / "_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info("  metadados salvos: %s", metadata_path)


def load_parquet(filepath: str) -> pd.DataFrame:
    """Carrega um arquivo parquet."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Parquet not found: {filepath}")
    logger.info("Carregando parquet: %s", filepath)
    df = pd.read_parquet(path, engine="pyarrow")
    logger.info("  %d rows, %d columns", len(df), len(df.columns))
    return df


def generate_pipeline_output(data: dict[str, pd.DataFrame], row_counts: dict[str, int]) -> dict[str, Path]:
    """
    Salva todos os datasets derivados como parquet e gera metadados.

    Args:
        data: dicionário com datasets transformados
        row_counts: contagem de rows por fonte

    Returns:
        dicionário com caminhos dos arquivos parquet gerados
    """
    output_files = {}

    for name, df in data.items():
        filename = f"{name}.parquet"
        filepath = PROCESSED_DIR / filename
        save_parquet(df, str(filepath))
        output_files[name] = filepath

    # Generate metadata
    metadata_path = PROCESSED_DIR / "_metadata.json"
    save_metadata(str(metadata_path), row_counts)

    logger.info("Pipeline concluído: %d arquivos parquet gerados", len(output_files))
    return output_files
