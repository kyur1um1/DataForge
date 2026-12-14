"""Audit trail, undo and reset.

``TransformationHistory`` is the single owner of the data being cleaned:

* ``original`` - the dataset exactly as loaded. It is never modified.
* ``current``  - the working copy after the approved operations.
* ``logger``   - one entry per changed cell (plus entries for removed rows,
                 renamed columns and operations that only flagged values).
* a stack of snapshots so every applied operation can be undone.

Rows keep their original ``row_id`` (the DataFrame index) for their whole life,
so any log entry can be traced back to the original file.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .cleaner import FLAG_COLUMNS, OperationResult
from .standardiser import mask_array

LOG_COLUMNS = [
    "timestamp", "operation", "target_column", "row_id", "original_value", "updated_value",
    "reason", "affected_records", "mode",
]
MAX_SNAPSHOTS = 25  # undo depth; memory grows with dataset size x depth


def _row_summary(row: pd.Series, limit: int = 6) -> str:
    parts = [f"{k}={v}" for k, v in row.head(limit).items() if pd.notna(v)]
    text = " | ".join(parts)
    return text[:200] + ("..." if len(text) > 200 else "")


class AuditLogger:
    """Collects audit-trail entries as plain dictionaries."""

    def __init__(self) -> None:
        self.entries: List[dict] = []

    def __len__(self) -> int:
        return len(self.entries)

    def truncate(self, length: int) -> None:
        del self.entries[length:]

    def clear(self) -> None:
        self.entries.clear()

    def log_result(self, result: OperationResult, before: pd.DataFrame, mode: str) -> None:
        """Write every entry describing ``result`` (``before`` is the frame the operation ran on)."""
        ts = datetime.now().isoformat(timespec="seconds")
        affected = result.affected_records
        base = {"timestamp": ts, "operation": result.operation, "reason": result.reason,
                "affected_records": affected, "mode": mode}
        start = len(self.entries)

        if not result.changes.empty:
            for rec in result.changes.itertuples(index=False):
                self.entries.append({**base, "target_column": rec.column, "row_id": rec.row_id,
                                     "original_value": rec.original_value, "updated_value": rec.updated_value})
        for rid in result.removed_ids:
            self.entries.append({**base, "target_column": "(row)", "row_id": rid,
                                 "original_value": _row_summary(before.loc[rid]), "updated_value": "(row removed)"})
        for old, new in result.renames.items():
            self.entries.append({**base, "target_column": "(column header)", "row_id": None,
                                 "original_value": old, "updated_value": new})
        if result.info.get("dtype_change"):
            col, old_t, new_t = result.info["dtype_change"]
            self.entries.append({**base, "target_column": col, "row_id": None,
                                 "original_value": f"dtype: {old_t}", "updated_value": f"dtype: {new_t}"})
        if result.info.get("reordered"):
            self.entries.append({**base, "target_column": "(column order)", "row_id": None,
                                 "original_value": ", ".join(result.info["old_order"]),
                                 "updated_value": ", ".join(result.info["new_order"])})
        if not result.flagged.empty:
            self.entries.append({**base, "target_column": "(review flags)", "row_id": None,
                                 "original_value": "", "updated_value": f"{len(result.flagged)} value(s) flagged for review, data unchanged"})
        if len(self.entries) == start:  # operation had nothing to record: still leave a trace
            self.entries.append({**base, "target_column": "(none)", "row_id": None, "original_value": "",
                                 "updated_value": "(no values needed changing)"})

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.entries, columns=LOG_COLUMNS)

    def summary(self) -> pd.DataFrame:
        """One row per applied operation (for the history table)."""
        log = self.to_dataframe()
        if log.empty:
            return pd.DataFrame(columns=["timestamp", "operation", "reason", "affected_records", "mode"])
        return (log.groupby(["timestamp", "operation", "reason", "mode"], sort=False)["affected_records"].max()
                .reset_index()[["timestamp", "operation", "reason", "affected_records", "mode"]])


@dataclass
class _Snapshot:
    df: pd.DataFrame
    log_length: int
    current_to_original: Dict[str, str]
    flags: pd.DataFrame
    label: str


class TransformationHistory:
    """Holds original + current data, the audit log and the undo stack."""

    def __init__(self, original: pd.DataFrame) -> None:
        self.original = original.copy()
        self.current = original.copy()
        self.logger = AuditLogger()
        self.current_to_original: Dict[str, str] = {c: c for c in original.columns}
        self.flags = pd.DataFrame(columns=["operation"] + FLAG_COLUMNS)
        self._stack: List[_Snapshot] = []
        self.version = 0  # bumped on every change so callers can cache derived results

    # -- state ------------------------------------------------------------------
    @property
    def can_undo(self) -> bool:
        return bool(self._stack)

    @property
    def last_operation(self) -> Optional[str]:
        return self._stack[-1].label if self._stack else None

    @property
    def removed_ids(self) -> List:
        return list(self.original.index.difference(self.current.index))

    # -- actions ------------------------------------------------------------------
    def apply(self, result: OperationResult, mode: str = "user-approved", expected_version: Optional[int] = None) -> None:
        """Adopt the result of an approved operation and record it in the audit trail.

        ``expected_version`` is the ``history.version`` the preview was computed on. If the data has
        changed since (another operation, undo, reset) the preview is stale and is rejected, so an
        operation can never be applied to data it was not previewed on.
        """
        if expected_version is not None and expected_version != self.version:
            raise ValueError("The data changed after this preview was created. Please preview the operation again.")
        if result.is_noop and result.flagged.empty:
            raise ValueError("This operation would not change anything.")
        self._stack.append(_Snapshot(self.current.copy(), len(self.logger), dict(self.current_to_original),
                                     self.flags.copy(), result.operation))
        if len(self._stack) > MAX_SNAPSHOTS:
            self._stack.pop(0)
        self.logger.log_result(result, self.current, mode)
        self.current = result.df.copy()
        for old, new in result.renames.items():
            self.current_to_original[new] = self.current_to_original.pop(old, old)
        if not result.flagged.empty:
            fl = result.flagged.copy()
            fl.insert(0, "operation", result.operation)
            self.flags = pd.concat([self.flags, fl], ignore_index=True)
        self.version += 1

    def undo(self) -> str:
        """Revert the most recent operation. Returns its name."""
        if not self._stack:
            raise ValueError("Nothing to undo.")
        snap = self._stack.pop()
        self.current = snap.df
        self.logger.truncate(snap.log_length)
        self.current_to_original = snap.current_to_original
        self.flags = snap.flags
        self.version += 1
        return snap.label

    def reset(self) -> None:
        """Discard every transformation and return to the original dataset."""
        self.current = self.original.copy()
        self.logger.clear()
        self._stack.clear()
        self.current_to_original = {c: c for c in self.original.columns}
        self.flags = pd.DataFrame(columns=["operation"] + FLAG_COLUMNS)
        self.version += 1


# --------------------------------------------------------------------------
# Comparison helpers
# --------------------------------------------------------------------------


def changed_cells(original: pd.DataFrame, current: pd.DataFrame, current_to_original: Dict[str, str]) -> pd.DataFrame:
    """Cells that differ between the original and the current data (rows still present only).

    Columns are matched through ``current_to_original`` so renamed columns still compare correctly.
    """
    rows = []
    common = original.index.intersection(current.index)
    for cur_col in current.columns:
        orig_col = current_to_original.get(cur_col, cur_col)
        if orig_col not in original.columns:
            continue
        b = original.loc[common, orig_col].astype("string")
        a = current.loc[common, cur_col].astype("string")
        same = mask_array(b == a) | (b.isna() & a.isna()).to_numpy(dtype=bool)
        if same.all():
            continue
        keep = ~same
        rows.append(pd.DataFrame({
            "row_id": np.asarray(common)[keep],
            "column": cur_col,
            "original_value": original.loc[common, orig_col].to_numpy(dtype=object)[keep],
            "updated_value": current.loc[common, cur_col].to_numpy(dtype=object)[keep],
        }))
    if not rows:
        return pd.DataFrame(columns=["row_id", "column", "original_value", "updated_value"])
    return pd.concat(rows, ignore_index=True).sort_values(["row_id", "column"], kind="stable").reset_index(drop=True)


def change_mask(original: pd.DataFrame, current: pd.DataFrame, current_to_original: Dict[str, str]) -> pd.DataFrame:
    """Boolean frame shaped like ``current``: True where the cell differs from the original."""
    mask = pd.DataFrame(False, index=current.index, columns=current.columns)
    common = original.index.intersection(current.index)
    for cur_col in current.columns:
        orig_col = current_to_original.get(cur_col, cur_col)
        if orig_col not in original.columns:
            continue
        b = original.loc[common, orig_col].astype("string")
        a = current.loc[common, cur_col].astype("string")
        same = mask_array(b == a) | (b.isna() & a.isna()).to_numpy(dtype=bool)
        mask.loc[common, cur_col] = ~same
    return mask
