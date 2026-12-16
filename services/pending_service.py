# services/pending_service.py
"""Proses settlement pertandingan dari pending predictions."""
import pandas as pd
from typing import Dict, Any, Tuple, Optional
from services.settlement import SettlementEngine
from services.resource_registry import ResourceRegistry
from services.storage import StorageProvider, DatabaseManager
from services.league_profile import update_league_profile
from services.provenance import build_ou_closing_provenance
from utils import normalize_kickoff, reorder_columns

try:
    from services.shadow_governance import (
        CLV_ADJUSTED_COLUMNS, clv_adjusted, utc_fields)
except Exception:  # redeploy sebagian: modul lama/belum termuat
    CLV_ADJUSTED_COLUMNS = [
        "clv_adj_ou", "clv_adj_ah", "close_quality_ou",
        "close_quality_ah", "close_ou_minutes_before_kickoff",
        "close_ah_minutes_before_kickoff", "clv_same_line_ou",
        "clv_same_line_ah", "clv_baseline_margin_ou",
        "clv_baseline_margin_ah", "clv_adj_minus_baseline_ou",
        "clv_adj_minus_baseline_ah", "clv_adj_method",
    ]
    clv_adjusted = None
    utc_fields = None


def refresh_clv_adjusted(record):
    """Hitung ulang CLV adj/close_quality dari closing final.

    Kolom ini pertama diisi saat Save Pending (closing masih kosong,
    quality unknown). Tanpa refresh saat settlement, nilai basi itu
    terbawa ke history dan gerbang CLV membaca 0 baris valid padahal
    closing exact terisi. Gagal hitung (modul lama partial redeploy)
    tidak memblokir simpan skor, tetapi nilai basi dikosongkan agar
    tidak dibaca sebagai bukti (fail-closed untuk gerbang).
    """
    try:
        if clv_adjusted is None:
            raise RuntimeError("clv_adjusted tidak tersedia")
        record.update(clv_adjusted(record))
        if utc_fields is not None:
            record.update(utc_fields(record))
    except Exception:
        for column in CLV_ADJUSTED_COLUMNS:
            record[column] = None
    return record


class PendingService:
    @staticmethod
    def process_settlement(
        row_dict: Dict[str, Any],
        ht_home_goals: int,
        ht_away_goals: int,
        ft_home_goals: int,
        ft_away_goals: int,
        storage: StorageProvider,
        session=None,
        close_over_odds=None,
        close_under_odds=None,
        closing_odds=None,
    ) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """Proses settlement untuk satu baris pending.

        close_over_odds / close_under_odds (P1-3): closing odds (desimal)
        pada garis taruhan, diisi dari UI settlement. Bila None/0, CLV tidak
        dihitung (None), bukan 0.

        Returns:
            Tuple[bool, str, dict | None]:
                (berhasil, pesan, data history lengkap jika berhasil, None jika gagal)
        """
        db = DatabaseManager(storage)

        # Siapkan record lengkap
        full_record = dict(row_dict)
        full_record['kickoff_time'] = normalize_kickoff(full_record.get('kickoff_time'))
        full_record['home_ht_goals'] = ht_home_goals
        full_record['away_ht_goals'] = ht_away_goals
        full_record['home_goals'] = ft_home_goals
        full_record['away_goals'] = ft_away_goals
        full_record['totalgol_ft'] = ft_home_goals + ft_away_goals
        full_record['totalgol_ht'] = ht_home_goals + ht_away_goals
        full_record['settlement_time'] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        # Closing odds OU/AH/1X2 + garis + waktu record. Kosong berarti
        # tidak ada data; tidak pernah diisi dari odds upload.
        closing = dict(closing_odds or {})
        if close_over_odds is not None:
            closing['close_over_odds'] = close_over_odds
        if close_under_odds is not None:
            closing['close_under_odds'] = close_under_odds
        for col in (
                'close_ou_line', 'close_over_odds', 'close_under_odds',
                'close_ah_line_internal', 'close_ah_home_odds',
                'close_ah_away_odds', 'close_1x2_home_odds',
                'close_1x2_draw_odds', 'close_1x2_away_odds'):
            if col not in closing:
                continue
            try:
                value = float(closing[col])
            except (TypeError, ValueError):
                value = None
            if col.endswith('_odds'):
                full_record[col] = value if value and value > 1.0 else None
            else:
                full_record[col] = value
        for col in ('close_ou_record_at', 'close_ah_record_at',
                    'close_1x2_record_at', 'closing_source',
                    'close_ou_record_at_raw',
                    'close_ou_timezone_offset_minutes',
                    'close_ou_timezone_verified', 'close_ou_source',
                    'close_ou_bookmaker', 'close_ou_bookmaker_cid',
                    'close_ou_record_id'):
            if col in closing:
                value = closing[col]
                if isinstance(value, bool):
                    full_record[col] = value
                elif col == 'close_ou_timezone_offset_minutes':
                    try:
                        full_record[col] = int(float(value))
                    except (TypeError, ValueError):
                        full_record[col] = None
                else:
                    full_record[col] = (
                        str(value).strip() if value is not None
                        and str(value).strip() else None)
        # Raw + offset terverifikasi -> UTC eksplisit. Tanpa offset,
        # UTC tidak dikarang; close_ou_record_at lama tetap kompatibel.
        _ou_close_prov = build_ou_closing_provenance(full_record)
        full_record.update(_ou_close_prov)
        if _ou_close_prov.get('close_ou_record_at_utc'):
            full_record['close_ou_record_at'] = (
                _ou_close_prov['close_ou_record_at_utc'])

        # Pastikan status VALIDATED terbawa ke history meskipun row_dict tidak mengirimkannya
        full_record['prediction_status'] = 'VALIDATED'

        settlement = SettlementEngine.evaluate(full_record, ft_home_goals, ft_away_goals)
        full_record.update(settlement)
        # Closing baru terisi di settlement ini: CLV adj/close_quality
        # wajib dihitung dari closing final, bukan snapshot Pending.
        refresh_clv_adjusted(full_record)

        # Cek duplikasi di history
        existing_hist = db.load_history()
        if not existing_hist.empty and 'match_uid' in existing_hist.columns:
            if full_record['match_uid'] in existing_hist['match_uid'].values:
                # Jika sudah ada di history, hapus dari pending jika masih ada
                pend = db.load_pending()
                if not pend.empty and 'match_uid' in pend.columns:
                    mask_pend = pend['match_uid'] == full_record['match_uid']
                    if mask_pend.any():
                        pend = pend[~mask_pend]
                        db.save_pending(pend)
                return True, "Pertandingan sudah ada di History. Pending telah dibersihkan.", full_record

        # Simpan ke history
        hist_record_df = pd.DataFrame([full_record])
        hist_record_df = reorder_columns(hist_record_df)
        hist = db.load_history()
        hist = pd.concat([hist, hist_record_df], ignore_index=True)
        db.save_history(hist)

        # Simpan ke dataset dengan goal
        dataset_record_df = hist_record_df.copy()
        if 'league_name' in dataset_record_df.columns:
            dataset_record_df = dataset_record_df.drop(columns=['league_name'])

        dataset_wg = db.load_dataset_with_goal()
        if not dataset_wg.empty and 'match_uid' in dataset_wg.columns:
            if full_record['match_uid'] not in dataset_wg['match_uid'].values:
                dataset_wg = pd.concat([dataset_wg, dataset_record_df], ignore_index=True)
                db.save_dataset_with_goal(dataset_wg)
        else:
            db.save_dataset_with_goal(dataset_record_df)

        # Hapus dari pending
        pend = db.load_pending()
        mask = pend['match_uid'] == full_record['match_uid']
        pend = pend[~mask]
        db.save_pending(pend)

        # Perbarui profil liga secara inkremental dengan data pertandingan ini
        league_code = int(row_dict.get('league_code', 0))
        update_league_profile(storage, league_code, full_record, session)

        return True, "Skor disimpan dan dipindahkan ke History.", full_record
