"""Maintenance sekali jalan: stake nyata lama -> Paper Rp0 (22 Des 2026).

Disetujui Ery 22 Des 2026 08:20 WIB sesudah melihat rencana
workspace/review/rencana-stake-nyata-jadi-paper-20261222.md.
Pelabelan ulang sejarah: taruhan nyata lama OU/AH menjadi Paper
stake nyata Rp0, stake lama disimpan di *_stake_would_be, hasil
hipotetis flat Rp100.000. Pilihan/garis/odds/skor/CLV/provenance/
shadow tidak disentuh; stake pasar info lama tidak disentuh.

Guard keras: kandidat per file harus cocok hitungan rencana persis
(OU/AH n + jumlah stake + profit OU). Baris Paper baru sesudah
rencana tidak mengubah kandidat sehingga tidak ikut terkonversi.
Beda = ABORT tanpa menulis file itu. Idempoten per file: keadaan
sudah terkonversi (kandidat 0 + baris retro sesuai hitungan) tidak
ditulis ulang, sehingga pemicuan ulang sesudah kegagalan sebagian
hanya menyelesaikan file yang belum terkonversi.
Fungsi ini dicabut sesudah pemicuan terbukti sukses.
"""
import csv
import io
from datetime import datetime, timezone

from services.resource_registry import ResourceRegistry

OU_RETRO_VERSION = "paper-ou-retro-20261222"
AH_RETRO_VERSION = "paper-ah-retro-20261222"

# Hitungan rencana persis per file (rencana 22 Des 2026).
EXPECTED = {
    "history_ou.csv": {
        "ou_n": 478, "ou_stake": 47800000.0, "ou_profit": -1276500.0,
        "ah_n": 519, "ah_stake": 57465842.96233233,
    },
    "dataset_withgoal.csv": {
        "ou_n": 484, "ou_stake": 48400000.0, "ou_profit": -1245500.0,
        "ah_n": 522, "ah_stake": 57802842.96233233,
    },
}

_RESOURCES = {
    "history_ou.csv": ResourceRegistry.HISTORY,
    "dataset_withgoal.csv": ResourceRegistry.DATASET_WITH_GOAL,
}


class MaintenanceAbort(RuntimeError):
    """Guard gagal: tidak ada yang ditulis untuk file terkait."""


def _num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if number == number else 0.0


def _fmt(value):
    return repr(float(value))


def convert_csv_bytes(data, filename, since_utc):
    """Konversi satu CSV; kembalikan (bytes_baru|None, stats).

    bytes_baru None berarti sudah terkonversi (idempoten, jangan
    tulis). MaintenanceAbort bila kandidat tidak cocok rencana.
    """
    expected = EXPECTED[filename]
    text = data.decode("utf-8")
    reader = csv.DictReader(io.StringIO(text))
    fieldnames = reader.fieldnames or []
    required = {
        "stake", "profit", "stake_ah",
        "ou_paper_mode", "ou_paper_version", "ou_paper_since_utc",
        "ou_paper_label", "ou_stake_real", "ou_stake_would_be",
        "ou_paper_stake_hypothetical", "ou_paper_would_be_active",
        "ah_paper_mode", "ah_paper_version", "ah_paper_since_utc",
        "ah_paper_label", "ah_stake_real", "ah_stake_would_be",
        "ah_paper_stake_hypothetical", "ah_paper_would_be_active",
    }
    missing = required - set(fieldnames)
    if missing:
        raise MaintenanceAbort(
            f"{filename}: kolom hilang {sorted(missing)}")
    rows = list(reader)

    ou_cand = [r for r in rows if _num(r.get("stake")) > 0]
    ah_cand = [r for r in rows if _num(r.get("stake_ah")) > 0]
    ou_retro = [r for r in rows
                if r.get("ou_paper_version") == OU_RETRO_VERSION]
    ah_retro = [r for r in rows
                if r.get("ah_paper_version") == AH_RETRO_VERSION]
    stats = {
        "rows": len(rows),
        "ou_candidates": len(ou_cand), "ah_candidates": len(ah_cand),
        "ou_retro": len(ou_retro), "ah_retro": len(ah_retro),
    }

    if not ou_cand and not ah_cand:
        if (len(ou_retro) == expected["ou_n"]
                and len(ah_retro) == expected["ah_n"]):
            stats["state"] = "already"
            return None, stats
        raise MaintenanceAbort(
            f"{filename}: kandidat 0 tetapi retro OU {len(ou_retro)}/"
            f"{expected['ou_n']} AH {len(ah_retro)}/{expected['ah_n']}")

    checks = [
        ("ou_n", len(ou_cand), expected["ou_n"]),
        ("ah_n", len(ah_cand), expected["ah_n"]),
        ("ou_stake", sum(_num(r["stake"]) for r in ou_cand),
         expected["ou_stake"]),
        ("ou_profit", sum(_num(r["profit"]) for r in ou_cand),
         expected["ou_profit"]),
        ("ah_stake", sum(_num(r["stake_ah"]) for r in ah_cand),
         expected["ah_stake"]),
        ("ou_retro_before", len(ou_retro), 0),
        ("ah_retro_before", len(ah_retro), 0),
    ]
    for name, got, want in checks:
        if abs(float(got) - float(want)) > 0.01:
            raise MaintenanceAbort(
                f"{filename}: guard {name} dapat {got} rencana {want}")

    for row in ou_cand:
        would_be = _num(row["stake"])
        row["stake"] = "0.0"
        row["profit"] = "0.0"
        row["ou_paper_mode"] = "True"
        row["ou_paper_version"] = OU_RETRO_VERSION
        row["ou_paper_since_utc"] = since_utc
        row["ou_paper_label"] = "Paper OU"
        row["ou_stake_real"] = "0.0"
        row["ou_stake_would_be"] = _fmt(would_be)
        row["ou_paper_stake_hypothetical"] = "100000.0"
        row["ou_paper_would_be_active"] = "True"
    for row in ah_cand:
        would_be = _num(row["stake_ah"])
        row["stake_ah"] = "0.0"
        row["ah_paper_mode"] = "1.0"
        row["ah_paper_version"] = AH_RETRO_VERSION
        row["ah_paper_since_utc"] = since_utc
        row["ah_paper_label"] = "Paper AH"
        row["ah_stake_real"] = "0.0"
        row["ah_stake_would_be"] = _fmt(would_be)
        row["ah_paper_stake_hypothetical"] = "100000.0"
        row["ah_paper_would_be_active"] = "1.0"

    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    stats["state"] = "converted"
    return out.getvalue().encode("utf-8"), stats


def run(storage, now=None):
    """Jalankan konversi kedua file lewat storage aplikasi.

    Kedua file dibaca dan divalidasi dulu sebelum menulis apa pun;
    abort guard di file mana pun berarti tidak ada tulisan.
    Tulis memakai save_raw (jalur file besar Git Data API).
    """
    now_utc = now or datetime.now(timezone.utc)
    since_utc = now_utc.astimezone(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")
    prepared = {}
    results = {}
    for filename, resource in _RESOURCES.items():
        raw = storage.load_raw(resource)
        new_bytes, stats = convert_csv_bytes(raw, filename, since_utc)
        prepared[filename] = (resource, new_bytes)
        results[filename] = stats
    written = []
    for filename, (resource, new_bytes) in prepared.items():
        if new_bytes is not None:
            storage.save_raw(resource, new_bytes)
            written.append(filename)
    return {
        "status": "done" if written else "already",
        "since_utc": since_utc,
        "written": written,
        "files": results,
        "ou_converted": EXPECTED["history_ou.csv"]["ou_n"],
        "ah_converted": EXPECTED["history_ou.csv"]["ah_n"],
    }
