"""A flat paper book must publish as an empty positions snapshot, not a corrupt one."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from services.build_effective_lifecycle import (
    build_staged_effective_lifecycle,
    read_positions_snapshot_evidence,
)
from services.coherent_signal_bundle import stage_effective_from_candidate
from services.lifecycle_artifact_guard import file_sha256
from services.snapshot_live_orders import _ensure_positions_contract, _to_df, _write_csv

SESSION = "2026-10-20"
SNAPSHOT_TS = "2026-12-24T15:00:00Z"
BUNDLE_ID = "ef" * 32


@pytest.fixture(autouse=True)
def _isolate_lifecycle_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import services.lifecycle_artifact_guard as guard

    monkeypatch.setattr(guard, "DIAGNOSTICS_JSON", tmp_path / "lifecycle_diag.json")
    monkeypatch.setattr(guard, "BACKUPS_DIR", tmp_path / "backups")


def _write_flat_snapshot(path: Path) -> None:
    frame = _ensure_positions_contract(_to_df([], SNAPSHOT_TS))
    _write_csv(path, frame)


def test_flat_snapshot_writer_keeps_qty_header(tmp_path: Path) -> None:
    path = tmp_path / "positions_snapshot.csv"
    _write_flat_snapshot(path)
    text = path.read_text(encoding="utf-8")
    header = text.splitlines()[0]
    assert "qty" in header.split(",")
    assert "snapshot_ts" in header.split(",")
    frame = pd.read_csv(path)
    assert frame.empty


def test_flat_snapshot_is_valid_evidence(tmp_path: Path) -> None:
    path = tmp_path / "positions_snapshot.csv"
    _write_flat_snapshot(path)
    evidence = read_positions_snapshot_evidence(path)
    assert evidence["rows"] == 0
    assert evidence["snapshot_ts"] == "empty"
    assert evidence["sha256"] == file_sha256(path)


def test_header_only_snapshot_without_qty_stays_malformed(tmp_path: Path) -> None:
    path = tmp_path / "positions_snapshot.csv"
    path.write_text("snapshot_ts,ticker,symbol\n", encoding="utf-8")
    with pytest.raises(ValueError, match="positions_snapshot_malformed"):
        read_positions_snapshot_evidence(path)


def test_missing_snapshot_still_fails(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positions_snapshot_missing"):
        read_positions_snapshot_evidence(tmp_path / "missing.csv")


def test_stage_effective_accepts_flat_book(tmp_path: Path) -> None:
    production = tmp_path / "production"
    staging = tmp_path / "stage"
    production.mkdir()
    staging.mkdir()
    names = ["NVDA", "VOO"]
    pd.DataFrame(
        [
            {
                "ticker": name,
                "stance": "BUY",
                "lifecycle_action": "BUY",
                "position_state": "FLAT",
                "delta_pct": 0.02,
                "confidence": 0.9,
            }
            for name in names
        ]
    ).to_csv(staging / "signal_lifecycle.csv", index=False)
    _write_flat_snapshot(production / "positions_snapshot.csv")
    pd.DataFrame(columns=["ticker", "mismatch_reason"]).to_csv(
        production / "lifecycle_reconciliation.csv", index=False
    )
    (production / "open_orders_snapshot.csv").write_text("snapshot_ts\n", encoding="utf-8")

    rc = stage_effective_from_candidate(
        production,
        staging,
        {
            "bundle_id": BUNDLE_ID,
            "session_as_of_date": SESSION,
            "expected_symbols": names,
        },
    )
    assert rc == 0
    effective = pd.read_csv(staging / "signal_lifecycle_effective.csv")
    assert set(effective["ticker"].astype(str)) == set(names)
    assert set(effective["positions_snapshot_ts"].astype(str)) == {"empty"}
    evidence = read_positions_snapshot_evidence(production / "positions_snapshot.csv")
    rebuilt = build_staged_effective_lifecycle(
        lifecycle_path=staging / "signal_lifecycle.csv",
        reconciliation_path=production / "lifecycle_reconciliation.csv",
        open_orders_path=production / "open_orders_snapshot.csv",
        output_path=staging / "signal_lifecycle_effective_rebuild.csv",
        positions_snapshot=production / "positions_snapshot.csv",
        snapshot_evidence=evidence,
        bundle_id=BUNDLE_ID,
        session_as_of_date=SESSION,
        lifecycle_sha256=file_sha256(staging / "signal_lifecycle.csv"),
        expected_symbols=names,
        min_rows=len(names),
    )
    assert rebuilt["ok"] is True
    assert rebuilt["positions_snapshot_ts"] == "empty"
