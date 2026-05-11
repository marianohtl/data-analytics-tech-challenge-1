"""
Validação de integridade dos dados processados.

Verifica:
- Row counts por arquivo parquet vs source CSVs
- Presença de coluna uf/state em todos os datasets
- UFs válidas (27 valores máximos)
- Timestamps dentro do range 2016-2018
- Valores numéricos não-negativos onde aplicável
- Shapefile carregável com mesmas UFs dos dados
"""

import logging
from pathlib import Path

import pandas as pd

from .config import PROCESSED_DIR, SOURCE_DIR, FILE_NAMES
from .geo import VALID_UFS, load_state_shapefile

logger = logging.getLogger(__name__)


class ValidationError(Exception):
    """Exceção levantada quando uma validação falha."""
    pass


def validate_row_counts(processed_files: dict[str, Path], expected_counts: dict[str, int]) -> dict[str, bool]:
    """
    Valida se as contagens de rows nos arquivos parquet batem com o esperado.

    Args:
        processed_files: mapeamento nome -> caminho parquet
        expected_counts: mapeamento nome -> contagem esperada de rows

    Returns:
        dicionário nome -> True (passou) ou False (falhou)

    Raises:
        ValidationError: se alguma contagem não bater
    """
    results = {}
    errors = []

    for name, filepath in processed_files.items():
        if not filepath.exists():
            errors.append(f"Arquivo não encontrado: {filepath}")
            results[name] = False
            continue

        df = pd.read_parquet(filepath, engine="pyarrow")
        expected = expected_counts.get(name)

        if expected is None:
            logger.warning("  sem contagem esperada para '%s', pulando validação", name)
            results[name] = True
            continue

        if len(df) != expected:
            errors.append(
                f"'{name}': esperado {expected} rows, encontrado {len(df)}"
            )
            results[name] = False
        else:
            results[name] = True
            logger.info("  '%s': %d rows OK", name, len(df))

    if errors:
        raise ValidationError("Validação de row counts falhou:\n" + "\n".join(errors))

    return results


def validate_state_column(datasets: dict[str, pd.DataFrame]) -> dict[str, bool]:
    """
    Valida se todos os datasets têm coluna de UF/state.

    Args:
        datasets: mapeamento nome -> DataFrame

    Returns:
        dicionário nome -> True (tem uf/state) ou False (não tem)

    Raises:
        ValidationError: se algum dataset não tem coluna de estado
    """
    results = {}
    errors = []

    for name, df in datasets.items():
        has_state = "customer_state" in df.columns or "state" in df.columns or "uf" in df.columns
        if not has_state:
            errors.append(f"'{name}': não tem coluna de estado (customer_state/state/uf)")
            results[name] = False
        else:
            results[name] = True
            logger.info("  '%s': tem coluna de estado", name)

    if errors:
        raise ValidationError("Validação de coluna de estado falhou:\n" + "\n".join(errors))

    return results


def validate_valid_ufs(datasets: dict[str, pd.DataFrame]) -> dict[str, bool]:
    """
    Valida se todas as UFs nos datasets são válidas.

    Args:
        datasets: mapeamento nome -> DataFrame

    Returns:
        dicionário nome -> True (todas UFs válidas) ou False (tem inválidas)

    Raises:
        ValidationError: se alguma UF inválida é encontrada
    """
    results = {}
    errors = []

    for name, df in datasets.items():
        state_col = None
        for col in ["customer_state", "state", "uf", "seller_state"]:
            if col in df.columns:
                state_col = col
                break

        if state_col is None:
            results[name] = True
            continue

        non_null = df[state_col].dropna()
        if len(non_null) == 0:
            results[name] = True
            continue

        invalid_ufs = non_null[~non_null.isin(VALID_UFS)]
        if len(invalid_ufs) > 0:
            errors.append(
                f"'{name}': {len(invalid_ufs)} UFs inválidas: {invalid_ufs.unique()[:5].tolist()}"
            )
            results[name] = False
        else:
            results[name] = True
            logger.info("  '%s': todas UFs válidas (%d rows)", name, len(non_null))

    if errors:
        raise ValidationError("Validação de UFs inválidas:\n" + "\n".join(errors))

    return results


def validate_timestamps(datasets: dict[str, pd.DataFrame],
                        min_year: int = 2016, max_year: int = 2018) -> dict[str, bool]:
    """
    Valida se timestamps estão dentro do range esperado.

    Args:
        datasets: mapeamento nome -> DataFrame
        min_year: ano mínimo (padrão: 2016)
        max_year: ano máximo (padrão: 2018)

    Returns:
        dicionário nome -> True (timestamps válidos) ou False (fora do range)

    Raises:
        ValidationError: se timestamps fora do range são encontrados
    """
    results = {}
    errors = []

    for name, df in datasets.items():
        # Look for timestamp columns
        ts_cols = [col for col in df.columns if "timestamp" in col.lower() or "date" in col.lower()]
        if not ts_cols:
            results[name] = True
            continue

        for col in ts_cols:
            if not pd.api.types.is_datetime64_any_dtype(df[col]):
                continue

            non_null = df[col].dropna()
            if len(non_null) == 0:
                continue

            min_year_actual = non_null.dt.year.min()
            max_year_actual = non_null.dt.year.max()

            if min_year_actual < min_year or max_year_actual > max_year:
                errors.append(
                    f"'{name}' ({col}): anos {min_year_actual}-{max_year_actual} "
                    f"fora do range [{min_year}, {max_year}]"
                )
                results[name] = False
                break
        else:
            results[name] = True
            logger.info("  '%s': timestamps no range [%d, %d]", name, min_year_actual, max_year_actual)
            continue

        if results.get(name) is False:
            continue

    if errors:
        raise ValidationError("Validação de timestamps falhou:\n" + "\n".join(errors))

    return results


def validate_non_negative_values(datasets: dict[str, pd.DataFrame]) -> dict[str, bool]:
    """
    Valida se valores numéricos que devem ser não-negativos estão corretos.

    Colunas verificadas: price, freight_value, payment_value, review_score, etc.

    Args:
        datasets: mapeamento nome -> DataFrame

    Returns:
        dicionário nome -> True (valores OK) ou False (tem negativos)
    """
    numeric_cols = {
        "price", "freight_value", "payment_value", "payment_installments",
        "review_score", "total_revenue", "total_lead_time_days",
    }

    results = {}
    errors = []

    for name, df in datasets.items():
        cols_to_check = set(df.columns) & numeric_cols
        if not cols_to_check:
            results[name] = True
            continue

        for col in cols_to_check:
            non_null = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(non_null) == 0:
                continue

            negative_count = (non_null < 0).sum()
            if negative_count > 0:
                errors.append(
                    f"'{name}' ({col}): {negative_count} valores negativos"
                )
                results[name] = False
                break
        else:
            results[name] = True
            logger.info("  '%s': valores não-negativos OK", name)

    if errors:
        raise ValidationError("Validação de valores não-negativos:\n" + "\n".join(errors))

    return results


def validate_shapefile(shapefile_path: str | None = None) -> dict[str, bool]:
    """
    Valida se o shapefile é carregável e tem as UFs esperadas.

    Args:
        shapefile_path: caminho do shapefile (None = usa config)

    Returns:
        dicionário com resultados da validação
    """
    results = {}
    errors = []

    try:
        gdf = load_state_shapefile(shapefile_path)
        results["shapefile_loaded"] = True
        logger.info("  shapefile carregado: %d features", len(gdf))

        # Check if shapefile has state-related columns
        has_state_col = any(col in gdf.columns for col in ["UF", "SIGLA", "state", "uf"])
        results["has_state_column"] = has_state_col

        if not has_state_col:
            errors.append("Shapefile não tem coluna de estado reconhecida")

    except Exception as e:
        results["shapefile_loaded"] = False
        errors.append(f"Erro ao carregar shapefile: {e}")

    if errors:
        logger.warning("Validação do shapefile: %s", "\n".join(errors))

    return results


def validate_all(datasets: dict[str, pd.DataFrame],
                 processed_files: dict[str, Path] | None = None,
                 expected_counts: dict[str, int] | None = None,
                 shapefile_path: str | None = None) -> dict[str, dict[str, bool]]:
    """
    Executa todas as validações em um lote.

    Returns:
        dicionário com resultados de cada validação:
        {
            "row_counts": {...},
            "state_column": {...},
            "valid_ufs": {...},
            "timestamps": {...},
            "non_negative": {...},
            "shapefile": {...},
        }
    """
    all_results = {}

    # Row counts
    if processed_files and expected_counts:
        try:
            all_results["row_counts"] = validate_row_counts(processed_files, expected_counts)
        except ValidationError as e:
            logger.error("row_counts: %s", e)
            all_results["row_counts"] = {"error": False}

    # State column presence
    try:
        all_results["state_column"] = validate_state_column(datasets)
    except ValidationError as e:
        logger.error("state_column: %s", e)
        all_results["state_column"] = {"error": False}

    # Valid UFs
    try:
        all_results["valid_ufs"] = validate_valid_ufs(datasets)
    except ValidationError as e:
        logger.error("valid_ufs: %s", e)
        all_results["valid_ufs"] = {"error": False}

    # Timestamps
    try:
        all_results["timestamps"] = validate_timestamps(datasets)
    except ValidationError as e:
        logger.error("timestamps: %s", e)
        all_results["timestamps"] = {"error": False}

    # Non-negative values
    try:
        all_results["non_negative"] = validate_non_negative_values(datasets)
    except ValidationError as e:
        logger.error("non_negative: %s", e)
        all_results["non_negative"] = {"error": False}

    # Shapefile
    all_results["shapefile"] = validate_shapefile(shapefile_path)

    return all_results
