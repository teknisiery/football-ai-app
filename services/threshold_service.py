# services/threshold_service.py
"""Threshold service untuk EV Over/Under dan BTTS."""
from pathlib import Path
from typing import Optional, Tuple, Any

BASE_DIR = Path(__file__).resolve().parent.parent

# P0-7: SATU-SATUNYA sumber nilai default threshold. Nilainya SAMA dengan isi
# ev_threshold.json online (0.02/0.02). Sebelumnya ada TIGA nilai yang bisa
# berbeda diam-diam: file online (0.02/0.02), file lokal, dan fallback
# hardcode (0.01/0.02) — sehingga bila file online hilang, aplikasi diam-diam
# memakai threshold Over 0.01 (lebih longgar) tanpa peringatan. Semua fallback
# dan semua default parameter di codebase harus memakai konstanta ini.
DEFAULT_EV_OVER = 0.02
DEFAULT_EV_UNDER = 0.02


def _as_float(value, default):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class ThresholdService:
    @staticmethod
    def get_thresholds_with_source(storage: Optional[Any] = None) -> Tuple[float, float, str]:
        """Kembalikan (ev_over, ev_under, source).

        source 'storage'  : dibaca dari ev_threshold.json di storage (GitHub
                            saat online, file lokal saat offline). Ini sumber
                            kebenaran utama.
        source 'default'  : file tidak ada / gagal dibaca, memakai nilai
                            default (DEFAULT_EV_OVER / DEFAULT_EV_UNDER).
                            Pemanggil di UI wajib menampilkan peringatan.
        """
        from services.resource_registry import ResourceRegistry

        if storage is not None:
            try:
                if storage.exists(ResourceRegistry.THRESHOLD):
                    data = storage.load_json(ResourceRegistry.THRESHOLD)
                    return (
                        _as_float(data.get('ev_over'), DEFAULT_EV_OVER),
                        _as_float(data.get('ev_under'), DEFAULT_EV_UNDER),
                        'storage',
                    )
            except Exception:
                pass
        return DEFAULT_EV_OVER, DEFAULT_EV_UNDER, 'default'

    @staticmethod
    def get_thresholds(storage: Optional[Any] = None) -> Tuple[float, float]:
        over, under, _ = ThresholdService.get_thresholds_with_source(storage)
        return over, under

    @staticmethod
    def get_btts_threshold(storage, league_code):
        from services.resource_registry import ResourceRegistry

        if storage and storage.exists(ResourceRegistry.LEAGUE_PROFILE):
            df = storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
            if 'btts_threshold' in df.columns and 'league_code' in df.columns:
                # Alias lama = liga kanonis yang sama (90003 = 229).
                from services.league_alias import preferred_league_row
                _idx, row = preferred_league_row(df, league_code)
                if row is not None:
                    return row['btts_threshold']
        return 0.22
