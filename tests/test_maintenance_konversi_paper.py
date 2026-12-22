"""Test maintenance konversi stake nyata lama -> Paper Rp0.

Memakai arsip asli sebelum konversi (push/ pasca-hapus data lama,
byte-identik produksi 22 Des 2026 pagi). Bila arsip tidak ada di
mesin ini, test arsip dilewati; test guard sintetis tetap jalan.
"""
import csv
import io
import os
from datetime import datetime, timezone

import pytest

from services.maintenance_konversi_paper import (
    EXPECTED, MaintenanceAbort, convert_csv_bytes, run,
)
from services.resource_registry import ResourceRegistry

ARSIP = os.path.expanduser(
    "~/workspace/goals/football-ai-app-optimization/hidden_files/"
    "konversi_paper_20261222/arsip_sebelum_konversi")
SINCE = "2026-12-22T01:30:00Z"


class FakeStorage:
    def __init__(self, files):
        self.files = dict(files)  # filename -> bytes
        self.writes = []

    def load_raw(self, resource):
        return self.files[resource.default_filename]

    def save_raw(self, resource, data):
        self.writes.append(resource.default_filename)
        self.files[resource.default_filename] = bytes(data)


def _arsip_files():
    files = {}
    for fn in EXPECTED:
        path = os.path.join(ARSIP, fn)
        if not os.path.exists(path):
            pytest.skip(f"arsip {fn} tidak ada di mesin ini")
        files[fn] = open(path, "rb").read()
    return files


def _rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def test_konversi_arsip_asli_cocok_rencana():
    storage = FakeStorage(_arsip_files())
    result = run(storage, now=datetime(2026, 12, 22, 1, 30,
                                       tzinfo=timezone.utc))
    assert result["status"] == "done"
    assert sorted(result["written"]) == sorted(EXPECTED)
    hist = _rows(storage.files["history_ou.csv"])
    assert len(hist) == 1161
    # Tidak ada stake nyata OU/AH tersisa.
    assert sum(_num(r["stake"]) > 0 for r in hist) == 0
    assert sum(_num(r["stake_ah"]) > 0 for r in hist) == 0
    assert sum(_num(r["profit"]) for r in hist) == 0.0
    ou_retro = [r for r in hist
                if r["ou_paper_version"] == "paper-ou-retro-20261222"]
    ah_retro = [r for r in hist
                if r["ah_paper_version"] == "paper-ah-retro-20261222"]
    assert len(ou_retro) == 478 and len(ah_retro) == 519
    assert all(r["ou_stake_would_be"] == "100000.0" for r in ou_retro)
    assert abs(sum(_num(r["ah_stake_would_be"]) for r in ah_retro)
               - 57465842.96233233) < 0.01
    assert all(r["ou_paper_since_utc"] == SINCE for r in ou_retro)
    # Kolom lain tidak disentuh: pilihan/odds/skor kandidat tetap.
    before = _rows(_arsip_files()["history_ou.csv"])
    for old, new in zip(before, hist):
        for col in ("match_uid", "recommendation", "prediction_ah",
                    "home_goals", "away_goals", "current_ou",
                    "ah_line", "stake_1x2", "stake_btts"):
            assert old[col] == new[col]


def test_idempoten_pemicuan_kedua_tidak_menulis():
    storage = FakeStorage(_arsip_files())
    run(storage, now=datetime(2026, 12, 22, 1, 30, tzinfo=timezone.utc))
    writes = list(storage.writes)
    result = run(storage, now=datetime(2026, 12, 22, 2, 0,
                                       tzinfo=timezone.utc))
    assert result["status"] == "already"
    assert storage.writes == writes


def test_guard_repo_berubah_abort_tanpa_menulis():
    files = _arsip_files()
    rows = _rows(files["history_ou.csv"])
    # Satu taruhan nyata tambahan = kandidat beda dari rencana.
    for row in rows:
        if _num(row["stake"]) == 0 and row["recommendation"].startswith(
                "TARUHAN"):
            row["stake"] = "100000.0"
            row["profit"] = "-100000.0"
            break
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()),
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    files["history_ou.csv"] = out.getvalue().encode()
    storage = FakeStorage(files)
    with pytest.raises(MaintenanceAbort):
        run(storage)
    assert storage.writes == []


def test_baris_paper_baru_tidak_mengganggu_guard():
    files = _arsip_files()
    rows = _rows(files["history_ou.csv"])
    paper = dict(rows[-1])
    paper["match_uid"] = "Baru|Paper|2026-12-22 08:00:00"
    paper["stake"] = "0.0"
    paper["profit"] = "0.0"
    paper["stake_ah"] = "0.0"
    rows.append(paper)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()),
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    files["history_ou.csv"] = out.getvalue().encode()
    storage = FakeStorage(files)
    result = run(storage, now=datetime(2026, 12, 22, 1, 30,
                                       tzinfo=timezone.utc))
    assert result["status"] == "done"
    hist = _rows(storage.files["history_ou.csv"])
    assert len(hist) == 1162
    assert hist[-1]["match_uid"] == "Baru|Paper|2026-12-22 08:00:00"


def test_evaluator_paper_sesudah_konversi_cocok_rencana():
    import io as _io

    import pandas as pd

    from services.shadow_governance import (
        evaluate_paper_ah, evaluate_paper_ou,
    )
    storage = FakeStorage(_arsip_files())
    run(storage, now=datetime(2026, 12, 22, 1, 30, tzinfo=timezone.utc))
    df = pd.read_csv(_io.BytesIO(storage.files["history_ou.csv"]),
                     low_memory=False)
    ou = evaluate_paper_ou(df)
    ah = evaluate_paper_ah(df)
    # Baseline backtest terpisah: Paper seragam persis rencana.
    assert ou["paper_bets"] == 670
    assert ou["profit_paper"] == pytest.approx(-3321500.0)
    assert ah["paper_bets"] == 834
    assert ah["profit_paper"] == pytest.approx(-5248500.0)
