"""Unit tests for SessionBuffer in scripts/collect_data.py."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "collect_data.py"
_SPEC = importlib.util.spec_from_file_location("collect_data_script", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

SessionBuffer = _MOD.SessionBuffer
CSV_HEADER = _MOD.CSV_HEADER


def _fake_row(label: str, idx: int) -> list[str]:
    return [f"{1700000000 + idx:.3f}", "subject1", "sess1", "Right", label] + ["0.1"] * 63


def test_undo_last_burst_removes_only_latest_burst() -> None:
    buf = SessionBuffer()
    buf.start_burst()
    buf.add("jempol", _fake_row("jempol", 1))
    buf.add("jempol", _fake_row("jempol", 2))

    buf.start_burst()
    buf.add("jempol", _fake_row("jempol", 3))
    buf.add("jempol", _fake_row("jempol", 4))
    buf.add("jempol", _fake_row("jempol", 5))

    removed = buf.undo_last_burst()
    assert removed == 3
    assert len(buf) == 2
    assert buf.label_counts()["jempol"] == 2

    assert buf.undo_last_burst() == 2
    assert len(buf) == 0
    assert buf.undo_last_burst() == 0


def test_reset_label_preserves_other_labels() -> None:
    buf = SessionBuffer()
    buf.start_burst()
    buf.add("jempol", _fake_row("jempol", 1))
    buf.add("jempol", _fake_row("jempol", 2))
    buf.start_burst()
    buf.add("ok", _fake_row("ok", 3))

    removed = buf.reset_label("jempol")
    assert removed == 2
    assert len(buf) == 1
    assert buf.label_counts()["jempol"] == 0
    assert buf.label_counts()["ok"] == 1


def test_reset_all_clears_buffer() -> None:
    buf = SessionBuffer()
    buf.add("mengepal", _fake_row("mengepal", 1))
    buf.add("ok", _fake_row("ok", 2))

    removed = buf.reset_all()
    assert removed == 2
    assert len(buf) == 0


def test_save_to_csv_writes_header_once_and_ignores_empty(tmp_path: Path) -> None:
    csv_path = tmp_path / "landmarks_dataset.csv"
    empty_buf = SessionBuffer()

    assert empty_buf.save_to_csv(csv_path, CSV_HEADER) == 0
    assert not csv_path.exists()

    buf1 = SessionBuffer()
    buf1.add("jempol", _fake_row("jempol", 1))
    buf1.add("ok", _fake_row("ok", 2))
    assert buf1.save_to_csv(csv_path, CSV_HEADER) == 2

    buf2 = SessionBuffer()
    buf2.add("mengepal", _fake_row("mengepal", 3))
    assert buf2.save_to_csv(csv_path, CSV_HEADER) == 1

    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 4  # 1 header + 3 data rows
    assert rows[0] == CSV_HEADER
    assert [r[4] for r in rows[1:]] == ["jempol", "ok", "mengepal"]
