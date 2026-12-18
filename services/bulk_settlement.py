# services/bulk_settlement.py
"""Bulk settlement Pending dari satu CSV (antrean akhir pekan).

Operator mengunduh template berisi match_uid Pending saat ini,
mengisi skor HT/FT dan closing odds, lalu mengunggahnya kembali.
Modul ini hanya memvalidasi dan membuat rencana (pratinjau);
penyimpanan dilakukan PendingService.process_bulk_settlement
dengan anti-duplikat match_uid ditegakkan ulang dari storage
segar, sehingga pratinjau basi tidak bisa menduplikasi History.

Aturan validasi fail-closed:
- match_uid wajib ada dan harus cocok persis dengan Pending.
- UID ganda di dalam file ditolak (baris pertama yang dinilai).
- Skor wajib bilangan bulat >= 0 dan HT tidak boleh melebihi FT.
- Closing odds kosong berarti tidak ada data; bila diisi harus
  desimal > 1. Garis closing boleh kosong hanya bila odds-nya
  kosong; odds tanpa garis ditolak agar CLV tidak salah baca.
- Baris yang skornya kosong semua dilewati sebagai BELUM DIISI,
  bukan error: template berisi semua Pending, operator hanya
  mengisi match yang sudah selesai.
"""
import pandas as pd

BULK_COLUMNS = [
    'match_uid', 'home_team', 'away_team', 'kickoff_time',
    'ht_home_goals', 'ht_away_goals', 'ft_home_goals', 'ft_away_goals',
    'close_ou_line', 'close_over_odds', 'close_under_odds',
    'close_ou_record_at',
    'close_ah_line_internal', 'close_ah_home_odds', 'close_ah_away_odds',
    'close_ah_record_at',
    'close_1x2_home_odds', 'close_1x2_draw_odds', 'close_1x2_away_odds',
    'close_1x2_record_at', 'closing_source',
    'close_ou_record_at_raw', 'close_ou_timezone_offset_minutes',
    'close_ou_timezone_verified', 'close_ou_source',
    'close_ou_bookmaker', 'close_ou_bookmaker_cid', 'close_ou_record_id',
]

# Alias yang diterima dari CSV operator lama / file lanjutan pipeline.
COLUMN_ALIASES = {
    'home_ht_goals': 'ht_home_goals',
    'away_ht_goals': 'ht_away_goals',
    'home_goals': 'ft_home_goals',
    'away_goals': 'ft_away_goals',
    'ht_home': 'ht_home_goals',
    'ht_away': 'ht_away_goals',
    'ft_home': 'ft_home_goals',
    'ft_away': 'ft_away_goals',
}

SCORE_COLUMNS = [
    'ht_home_goals', 'ht_away_goals', 'ft_home_goals', 'ft_away_goals']

CLOSING_COLUMNS = [
    'close_ou_line', 'close_over_odds', 'close_under_odds',
    'close_ou_record_at',
    'close_ah_line_internal', 'close_ah_home_odds', 'close_ah_away_odds',
    'close_ah_record_at',
    'close_1x2_home_odds', 'close_1x2_draw_odds', 'close_1x2_away_odds',
    'close_1x2_record_at', 'closing_source',
    'close_ou_record_at_raw', 'close_ou_timezone_offset_minutes',
    'close_ou_timezone_verified', 'close_ou_source',
    'close_ou_bookmaker', 'close_ou_bookmaker_cid', 'close_ou_record_id',
]

_ODDS_COLUMNS = [
    'close_over_odds', 'close_under_odds',
    'close_ah_home_odds', 'close_ah_away_odds',
    'close_1x2_home_odds', 'close_1x2_draw_odds', 'close_1x2_away_odds',
]

_LINE_FOR_ODDS = {
    'close_over_odds': 'close_ou_line',
    'close_under_odds': 'close_ou_line',
    'close_ah_home_odds': 'close_ah_line_internal',
    'close_ah_away_odds': 'close_ah_line_internal',
}


def _clean(value):
    if value is None:
        return ''
    try:
        if pd.isna(value):
            return ''
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return '' if text.lower() in ('nan', 'none') else text


def build_bulk_template(pending_df):
    """Template CSV: satu baris per Pending, match_uid terisi."""
    rows = []
    if pending_df is not None and not pending_df.empty:
        for _, row in pending_df.iterrows():
            rows.append({
                'match_uid': _clean(row.get('match_uid')),
                'home_team': _clean(row.get('home_team')),
                'away_team': _clean(row.get('away_team')),
                'kickoff_time': _clean(row.get('kickoff_time')),
            })
    return pd.DataFrame(rows, columns=BULK_COLUMNS)


def _uid_set(frame):
    if frame is None or frame.empty or 'match_uid' not in frame.columns:
        return set()
    return {_clean(v) for v in frame['match_uid'] if _clean(v)}


def plan_bulk_settlement(upload_df, pending_df, history_df=None):
    """Validasi CSV unggahan terhadap Pending/History saat ini.

    Mengembalikan dict:
      entries: list siap simpan untuk process_bulk_settlement
      preview: DataFrame per baris (match_uid, match, skor, status)
      counts: dict jumlah per status
    Status: SIAP, BELUM DIISI, SUDAH DI HISTORY,
    TIDAK DI PENDING, DUPLIKAT DI FILE, ERROR.
    """
    if upload_df is None:
        upload_df = pd.DataFrame()
    upload = upload_df.copy()
    upload.columns = [str(c).strip() for c in upload.columns]
    for alias, canonical in COLUMN_ALIASES.items():
        if canonical not in upload.columns and alias in upload.columns:
            upload[canonical] = upload[alias]

    pending_by_uid = {}
    if pending_df is not None and not pending_df.empty \
            and 'match_uid' in pending_df.columns:
        for _, row in pending_df.iterrows():
            uid = _clean(row.get('match_uid'))
            if uid:
                pending_by_uid.setdefault(uid, row.to_dict())
    history_uids = _uid_set(history_df)

    entries = []
    preview_rows = []
    seen = set()

    def _preview(uid, label, score, status):
        preview_rows.append({
            'match_uid': uid, 'match': label,
            'skor HT/FT': score, 'status': status})

    if 'match_uid' not in upload.columns:
        return {
            'entries': [],
            'preview': pd.DataFrame([{
                'match_uid': '', 'match': '', 'skor HT/FT': '',
                'status': 'ERROR: kolom match_uid tidak ada'}]),
            'counts': {'ERROR': 1},
        }

    for _, raw in upload.iterrows():
        uid = _clean(raw.get('match_uid'))
        pending_row = pending_by_uid.get(uid)
        if pending_row is not None:
            label = '{} vs {}'.format(
                _clean(pending_row.get('home_team')),
                _clean(pending_row.get('away_team')))
        else:
            label = '{} vs {}'.format(
                _clean(raw.get('home_team')), _clean(raw.get('away_team')))
            if label.strip() == 'vs':
                label = ''

        score_texts = {c: _clean(raw.get(c)) for c in SCORE_COLUMNS}
        if not uid:
            if any(score_texts.values()):
                _preview(uid, label, '', 'ERROR: match_uid kosong')
            continue
        if uid in seen:
            _preview(uid, label, '', 'DUPLIKAT DI FILE')
            continue
        seen.add(uid)
        if not any(score_texts.values()):
            _preview(uid, label, '', 'BELUM DIISI')
            continue
        if uid in history_uids:
            _preview(uid, label, '', 'SUDAH DI HISTORY')
            continue
        if pending_row is None:
            _preview(uid, label, '', 'TIDAK DI PENDING')
            continue

        errors = []
        scores = {}
        for col in SCORE_COLUMNS:
            text = score_texts[col]
            if not text:
                errors.append('{} kosong'.format(col))
                continue
            try:
                value = float(text)
            except ValueError:
                errors.append('{} bukan angka: {}'.format(col, text))
                continue
            if value != int(value) or value < 0:
                errors.append(
                    '{} harus bilangan bulat >= 0: {}'.format(col, text))
                continue
            scores[col] = int(value)
        if not errors:
            if scores['ht_home_goals'] > scores['ft_home_goals'] \
                    or scores['ht_away_goals'] > scores['ft_away_goals']:
                errors.append('skor HT melebihi FT')

        closing = {}
        for col in CLOSING_COLUMNS:
            text = _clean(raw.get(col))
            if text:
                closing[col] = text
        for col in _ODDS_COLUMNS:
            if col not in closing:
                continue
            try:
                odds = float(closing[col])
            except ValueError:
                errors.append('{} bukan angka: {}'.format(col, closing[col]))
                continue
            if odds <= 1.0:
                errors.append(
                    '{} harus odds desimal > 1: {}'.format(col, closing[col]))
            line_col = _LINE_FOR_ODDS.get(col)
            if line_col and line_col not in closing:
                errors.append(
                    '{} terisi tetapi {} kosong'.format(col, line_col))
        for line_col in ('close_ou_line', 'close_ah_line_internal'):
            if line_col in closing:
                try:
                    float(closing[line_col])
                except ValueError:
                    errors.append('{} bukan angka: {}'.format(
                        line_col, closing[line_col]))

        score_label = ''
        if len(scores) == 4:
            score_label = 'HT {}-{} FT {}-{}'.format(
                scores['ht_home_goals'], scores['ht_away_goals'],
                scores['ft_home_goals'], scores['ft_away_goals'])
        if errors:
            _preview(uid, label, score_label,
                     'ERROR: ' + '; '.join(errors))
            continue

        entries.append({
            'row_dict': pending_row,
            'ht_home_goals': scores['ht_home_goals'],
            'ht_away_goals': scores['ht_away_goals'],
            'ft_home_goals': scores['ft_home_goals'],
            'ft_away_goals': scores['ft_away_goals'],
            'closing_odds': closing,
        })
        _preview(uid, label, score_label, 'SIAP')

    preview = pd.DataFrame(
        preview_rows,
        columns=['match_uid', 'match', 'skor HT/FT', 'status'])
    counts = {}
    if not preview.empty:
        for status in preview['status']:
            key = status.split(':')[0]
            counts[key] = counts.get(key, 0) + 1
    return {'entries': entries, 'preview': preview, 'counts': counts}
