# services/maintenance_hapus_lama.py
"""Maintenance sekali jalan: hapus fisik 1.327 baris lama non-seragam.

Disetujui Ery 22 Des 2026. Kandidat = baris history yang bukan baseline 109
dan bukan dataset seragam (settlement_time >= 2026-12-04). Guard keras:
hitungan per file harus cocok rencana persis sebelum menulis; bila repo data
berubah, ABORT tanpa menulis. Idempoten: keadaan sesudah terdeteksi dan
pemicuan kedua tidak menulis apa pun. Baris yang dipertahankan byte-per-byte.
Fungsi ini dicabut sesudah terbukti selesai.
"""
import csv
import io
import json

from config import BASE_DIR
from services.resource_registry import ResourceRegistry

CURRENT_DATASET_START = "2026-12-04"
TRIGGER_VALUE = "hapus-lama-20261222"

# (resource, baris sebelum, baris sesudah) sesuai rencana terverifikasi.
EXPECTED = [
    (ResourceRegistry.HISTORY, 2488, 1161),
    (ResourceRegistry.DATASET_WITH_GOAL, 2490, 1163),
    (ResourceRegistry.DATASET, 2519, 1189),
    (ResourceRegistry.CS_ODDS_HISTORY, 1294, 1181),
]
EXPECTED_CANDIDATES = 1327


class MaintenanceAbort(RuntimeError):
    """Guard gagal: tidak ada file yang ditulis."""


def load_baseline_uids():
    with open(BASE_DIR / "baseline_109.json", encoding="utf-8") as fh:
        data = json.load(fh)
    uids = set(data.get("match_uids") or [])
    if len(uids) != 109:
        raise MaintenanceAbort(f"baseline_109 berisi {len(uids)} uid, bukan 109")
    return uids


def _parse_lines(raw: bytes, filename: str):
    """Pecah CSV jadi baris mentah; abort bila ada newline di dalam field."""
    text = raw.decode("utf-8")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) != len(lines):
        raise MaintenanceAbort(
            f"{filename}: baris CSV {len(rows)} != baris fisik {len(lines)}")
    if not rows:
        raise MaintenanceAbort(f"{filename}: kosong")
    header = rows[0]
    if "match_uid" not in header:
        raise MaintenanceAbort(f"{filename}: kolom match_uid tidak ada")
    return lines, header, rows[1:]


def compute_candidates(history_raw: bytes, baseline_uids):
    lines, header, rows = _parse_lines(history_raw, "history_ou.csv")
    uid_i = header.index("match_uid")
    settle_i = header.index("settlement_time")
    candidates = set()
    for row in rows:
        uid = row[uid_i] if uid_i < len(row) else ""
        settle = (row[settle_i] if settle_i < len(row) else "") or ""
        if uid in baseline_uids:
            continue
        if settle.strip()[:10] >= CURRENT_DATASET_START:
            continue
        candidates.add(uid)
    return candidates


def filter_raw(raw: bytes, filename: str, candidate_uids):
    lines, header, rows = _parse_lines(raw, filename)
    uid_i = header.index("match_uid")
    kept = [lines[0]]
    removed = 0
    for line, row in zip(lines[1:], rows):
        uid = row[uid_i] if uid_i < len(row) else ""
        if uid in candidate_uids:
            removed += 1
        else:
            kept.append(line)
    return ("\n".join(kept) + "\n").encode("utf-8"), len(rows), len(kept) - 1, removed


def run_maintenance(storage, baseline_uids=None):
    """Jalankan sekali. Mengembalikan dict status; abort = MaintenanceAbort."""
    if baseline_uids is None:
        baseline_uids = load_baseline_uids()

    raws = {}
    for resource, _before, _after in EXPECTED:
        raws[resource.id] = storage.load_raw(resource)

    candidates = compute_candidates(raws[ResourceRegistry.HISTORY.id],
                                     baseline_uids)

    plan = []
    for resource, before, after in EXPECTED:
        filtered, n_before, n_after, removed = filter_raw(
            raws[resource.id], resource.default_filename, candidates)
        plan.append((resource, before, after, filtered, n_before, n_after,
                     removed))

    # Idempoten: sudah keadaan sesudah dan tidak ada kandidat tersisa.
    if len(candidates) == 0 and all(
            n_before == after for _r, _b, after, _f, n_before, _a, _rm in plan):
        return {"status": "already_done",
                "counts": {r.default_filename: n_before
                           for r, _b, _a, _f, n_before, _na, _rm in plan}}

    # Guard keras: semua hitungan harus cocok rencana persis.
    problems = []
    if len(candidates) != EXPECTED_CANDIDATES:
        problems.append(
            f"kandidat {len(candidates)} != {EXPECTED_CANDIDATES}")
    for resource, before, after, _f, n_before, n_after, _rm in plan:
        if n_before != before or n_after != after:
            problems.append(
                f"{resource.default_filename} {n_before}->{n_after} "
                f"!= rencana {before}->{after}")
    if problems:
        raise MaintenanceAbort("ABORT tanpa menulis: " + "; ".join(problems))

    # Tulis keempat file lewat jalur file besar storage (Git Data API).
    for resource, _b, _a, filtered, _nb, _na, _rm in plan:
        storage.save_raw(resource, filtered)

    return {"status": "done", "candidates": len(candidates),
            "counts": {r.default_filename: (n_before, n_after)
                       for r, _b, _a, _f, n_before, n_after, _rm in plan}}
