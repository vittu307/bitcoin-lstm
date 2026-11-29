"""Coleta e validação dos dados históricos brutos do Bitcoin."""
from __future__ import annotations
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
from .config import DATA_PROCESSED, DATA_RAW, METRICS, RAW_FEATURES, SYMBOL, ensure_directories


def _save_integrity_report(report: dict) -> None:
    for directory in (METRICS, DATA_PROCESSED):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "data_integrity.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def collect_data(output_path: Path | None = None, years: int = 5) -> pd.DataFrame:
    """Baixa BTC-USD, valida colunas/linhas e salva o relatório de integridade."""
    ensure_directories()
    output_path = output_path or (DATA_RAW / "bitcoin.csv")
    end = datetime.now(timezone.utc).date()
    start = end - timedelta(days=365 * years + 5)
    frame = yf.download(SYMBOL, start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(), interval="1d", auto_adjust=False, progress=False, threads=False)
    if frame.empty:
        raise RuntimeError("A fonte Yahoo Finance não retornou dados para BTC-USD.")
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    received_columns = [str(column) for column in frame.columns]
    missing_columns = [column for column in RAW_FEATURES if column not in frame.columns]
    if missing_columns:
        report = {"source": "Yahoo Finance via yfinance", "symbol": SYMBOL, "requested_period": {"start": start.isoformat(), "end": end.isoformat()}, "columns_expected": RAW_FEATURES, "columns_received": received_columns, "missing_columns": missing_columns, "validation_passed": False}
        _save_integrity_report(report)
        raise ValueError(f"Colunas ausentes na resposta do Yahoo Finance: {missing_columns}")
    raw_rows = len(frame)
    selected = frame[RAW_FEATURES].copy()
    date_index = pd.to_datetime(selected.index, utc=True, errors="coerce")
    invalid_date_count = int(date_index.isna().sum())
    selected.index = date_index.tz_convert(None).normalize()
    selected.index.name = "Date"
    duplicate_dates = int(selected.index.duplicated(keep="last").sum())
    selected = selected[~selected.index.isna()]
    selected = selected[~selected.index.duplicated(keep="last")].sort_index()
    missing_by_column = {column: int(selected[column].isna().sum()) for column in RAW_FEATURES}
    invalid_by_column = {}
    for column in RAW_FEATURES:
        numeric = pd.to_numeric(selected[column], errors="coerce")
        invalid_by_column[column] = int((~np.isfinite(numeric)).sum() + (numeric < 0).sum())
        selected[column] = numeric
    rows_with_missing = int(selected.isna().any(axis=1).sum())
    rows_with_invalid = int(((~np.isfinite(selected[RAW_FEATURES])).any(axis=1) | (selected[RAW_FEATURES] < 0).any(axis=1)).sum())
    selected = selected.replace([np.inf, -np.inf], np.nan).dropna()
    selected = selected[(selected[RAW_FEATURES] >= 0).all(axis=1)]
    if len(selected) < 100:
        raise ValueError(f"Quantidade insuficiente de observações: {len(selected)}")
    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "source": "Yahoo Finance via yfinance", "symbol": SYMBOL, "requested_period": {"start": start.isoformat(), "end": end.isoformat()}, "available_period": {"start": selected.index.min().strftime("%Y-%m-%d"), "end": selected.index.max().strftime("%Y-%m-%d")}, "columns_expected": RAW_FEATURES, "columns_received": received_columns, "columns_verified": RAW_FEATURES, "missing_columns": [], "rows_downloaded": raw_rows, "rows_final": len(selected), "duplicate_dates_detected": duplicate_dates, "duplicate_rows_removed": duplicate_dates, "invalid_dates": invalid_date_count, "missing_values_by_column": missing_by_column, "rows_with_missing_values_removed": rows_with_missing, "invalid_values_by_column": invalid_by_column, "rows_with_invalid_values_removed": rows_with_invalid, "validation_passed": True, "checks": {"chronologically_sorted": bool(selected.index.is_monotonic_increasing), "unique_dates_after_cleaning": bool(not selected.index.has_duplicates), "required_columns_present": True, "finite_numeric_values": bool(np.isfinite(selected[RAW_FEATURES].to_numpy()).all()), "non_negative_values": bool((selected[RAW_FEATURES] >= 0).all().all())}}
    _save_integrity_report(report)
    selected.to_csv(output_path, index=True, date_format="%Y-%m-%d")
    return selected


def load_data(path: Path | None = None) -> pd.DataFrame:
    """Carrega o CSV bruto salvo em ordem cronológica."""
    path = path or (DATA_RAW / "bitcoin.csv")
    if not path.exists():
        raise FileNotFoundError(f"CSV não encontrado: {path}. Execute a coleta primeiro.")
    return pd.read_csv(path, parse_dates=["Date"], index_col="Date").sort_index()
