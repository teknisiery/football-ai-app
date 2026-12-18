# utils.py
import math
import pandas as pd
import numpy as np
from io import BytesIO
from datetime import datetime
from typing import List, Tuple, Optional, Dict, Any

def safe_html(text) -> str:
    # Nilai tampil bisa float/None/NaN (mis. ou_line 2.5 dari baris
    # Learning): koersi aman, jangan AttributeError .replace.
    if text is None or (isinstance(text, float) and math.isnan(text)):
        text = ""
    else:
        text = str(text)
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                .replace('"', "&quot;").replace("'", "&#x27;"))


def round_stake(stake: float, step: float = 1000.0) -> float:
    """Bulatkan nominal taruhan ke kelipatan terdekat (default Rp1.000).

    Stake dihitung dari target profit bersih (mis. 100000/(odds-1))
    sehingga sering jadi angka panjang seperti Rp111.111 — dibulatkan
    supaya tampil rapi di kartu & Pending (2026-12-06, permintaan Ery).
    Pembulatan ke Rp1.000 mengubah profit bersih maksimal ~Rp500.
    """
    try:
        stake = float(stake)
    except (TypeError, ValueError):
        return 0.0
    if stake <= 0 or step <= 0:
        return 0.0
    return round(stake / step) * step

def calc_kelly(prob: float, odds: float) -> float:
    if odds <= 1.0 or prob <= 0:
        return 0.0
    k = (prob * (odds - 1) - (1 - prob)) / (odds - 1)
    return max(0.0, min(0.25, k))


def kelly_from_ev(ev: float, odds: float, cap: float = 0.25) -> float:
    """Kelly dari EV -- konsisten tanda dengan EV (P0-4).

    Untuk taruhan win/lose biasa (garis setengah) ini sama persis dengan
    Kelly standar: f = EV / (odds - 1). Untuk garis bulat/quarter, EV sudah
    mengandung push / half win-loss, jadi Kelly ini tidak lagi 0 saat EV
    positif. Sebelumnya calc_kelly memakai P(menang) mentah tanpa push,
    sehingga kelly_over = 0 padahal EV Over positif (bertentangan tanda).
    """
    if odds <= 1.0:
        return 0.0
    return max(0.0, min(cap, ev / (odds - 1.0)))

def reorder_columns(df: pd.DataFrame) -> pd.DataFrame:
    front = ['league_code', 'kickoff_time', 'home_team', 'away_team']
    existing_front = [c for c in front if c in df.columns]
    other = [c for c in df.columns if c not in front]
    return df[existing_front + other]

def get_valid_time(row, primary_col='kickoff_time', secondary_col='settlement_time'):
    for col in [primary_col, secondary_col]:
        if col in row and pd.notna(row[col]):
            try:
                ts = pd.to_datetime(row[col])
                if ts is not pd.NaT:
                    return ts
            except:
                pass
    return None

def normalize_kickoff(dt_str):
    if pd.isna(dt_str) or dt_str is None or str(dt_str).strip() == '':
        return None
    try:
        ts = pd.to_datetime(str(dt_str).strip(), errors='coerce')
        if ts is pd.NaT:
            return None
        return ts.strftime('%Y-%m-%d %H:%M:%S')
    except:
        return None

def parse_odds_csv(file_content: bytes) -> dict:
    df = pd.read_csv(BytesIO(file_content))
    odds_dict = {}
    score_col = None
    odds_col = None
    for col in df.columns:
        col_lower = col.lower()
        if 'score' in col_lower:
            score_col = col
        elif 'odds' in col_lower:
            odds_col = col
    if score_col is None or odds_col is None:
        if len(df.columns) >= 3:
            score_col = df.columns[1]
            odds_col = df.columns[2]
        else:
            return {}
    for _, row in df.iterrows():
        try:
            score_str = str(row[score_col]).strip()
            odds_val = float(row[odds_col])
            type_str = str(row.iloc[0]).strip().lower()
            if score_str.lower() == 'other':
                odds_dict["OTHER"] = odds_val
                continue
            if 'home' in type_str:
                odds_dict[score_str] = odds_val
            elif 'away' in type_str:
                a_goals, h_goals = map(int, score_str.split(':'))
                odds_dict[f"{h_goals}:{a_goals}"] = odds_val
            elif 'draw' in type_str:
                odds_dict[score_str] = odds_val
        except:
            pass
    return odds_dict

def get_cs_recommendations(top3_scores, odds_dict):
    """Rekomendasi Correct Score: MAKSIMAL 2 skor top model (R1, 2026-12-05).

    Dulu 3 skor selalu dipasang; backtest 26 match (2026-12-05) menunjukkan
    skor ke-3 hanya menyelamatkan 1 match (Bielefeld 0:0) tapi biaya
    stake-nya di semua match ~Rp643 ribu — 3 skor P/L -Rp88.620 (ROI -3,55%),
    2 skor P/L +Rp334.134 (ROI +18,06%), 1 skor +Rp691.895 (ROI +68,16%).
    Ery memilih 2 skor: frekuensi kena hampir sama dengan 3 skor (34,6% vs
    38,5%) tapi sudah untung. Top-1 model selalu jadi rekomendasi CS #1.
    """
    recs = []
    for h, a, prob in top3_scores:
        key = f"{h}:{a}"
        odds = odds_dict.get(key)
        if odds is None:
            odds = odds_dict.get("OTHER")
        if odds is not None:
            recs.append((h, a, odds))
    return recs[:2]

def convert_odds_to_wide(match_uid, file_content):
    df = pd.read_csv(BytesIO(file_content))
    row = {'match_uid': match_uid, 'uploaded_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    type_col = df.columns[0]
    score_col = df.columns[1]
    odds_col = df.columns[2]
    for _, r in df.iterrows():
        try:
            type_str = str(r[type_col]).strip().lower()
            score_str = str(r[score_col]).strip()
            odds_val = float(r[odds_col])
            if score_str.lower() == 'other':
                row['odds_other_all'] = odds_val
                continue
            if 'home' in type_str:
                col = f"odds_{score_str.replace(':', '_')}_home"
            elif 'away' in type_str:
                col = f"odds_{score_str.replace(':', '_')}_away"
            elif 'draw' in type_str:
                col = f"odds_{score_str.replace(':', '_')}_draw"
            else:
                continue
            row[col] = odds_val
        except:
            pass
    return row

def settle_basic(total_goals: int, line: float, bet_type: str) -> str:
    if bet_type == "OVER":
        if total_goals > line: return "WIN"
        elif total_goals == line: return "PUSH"
        else: return "LOSE"
    else:
        if total_goals < line: return "WIN"
        elif total_goals == line: return "PUSH"
        else: return "LOSE"

def split_quarter_line(ou_line: float) -> List[Tuple[float, float]]:
    # WAJIB pakai math.floor (bukan int() dan bukan `ou_line % 1`):
    # untuk garis NEGATIF (AH saat tim tandang memberi voor), `% 1` di
    # Python memberi sisa positif dan int() memotong ke nol — sehingga
    # split(-0.25) dulu salah jadi [(0.5, 0.5), (1.0, 0.5)].
    # math.floor(-0.25) = -1 -> remainder 0.75 -> [(-0.5, 0.5), (0.0, 0.5)].
    # Untuk garis positif (OU, selalu >= 0) hasilnya identik dengan kode lama.
    base = math.floor(ou_line)
    remainder = round(ou_line - base, 2)
    if remainder == 0.0 or remainder == 0.5:
        return [(ou_line, 1.0)]
    elif remainder == 0.25:
        return [(float(base), 0.5), (base + 0.5, 0.5)]
    elif remainder == 0.75:
        return [(base + 0.5, 0.5), (base + 1.0, 0.5)]
    else:
        return [(ou_line, 1.0)]


def _sanitize_for_json(obj):
    """Ubah nilai menjadi JSON-serializable secara rekursif.

    numpy (integer/floating/bool_/ndarray) -> tipe Python; NaN/Inf/pd.NA ->
    None; tuple -> list; dict/list -> rekursif. Dipakai untuk menyimpan
    summary prediksi lengkap ke kolom summary_json di Pending.
    """
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.ndarray,)):
        return [_sanitize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(obj, (int, float)):
        return obj
    return str(obj)


def reconstruct_summary_from_row(row) -> Optional[Dict[str, Any]]:
    """Bangun ulang summary prediksi lengkap dari baris Pending tersimpan.

    Dipakai untuk entri lama yang tidak punya summary_json (disimpan sebelum
    fitur kartu lengkap). Baris Pending sudah menyimpan hampir semua data
    (serialize_prediction + kolom OU/AH/BTTS/CS + top3_scores_json), jadi
    kartu bisa di-render tanpa upload ulang. Mengembalikan None bila data
    pokok (nama tim) tidak ada / tidak bisa dibaca.
    """
    try:
        if row is None:
            return None
        get = row.get if hasattr(row, 'get') else (lambda k, d=None: None)

        def _num(value, default=None):
            try:
                if value is None:
                    return default
                f = float(value)
                if f != f:  # NaN
                    return default
                return f
            except (TypeError, ValueError):
                return default

        def _str(value, default=''):
            if value is None:
                return default
            try:
                if isinstance(value, float) and value != value:
                    return default
            except (TypeError, ValueError):
                pass
            return str(value)

        home = _str(get('home_team'))
        away = _str(get('away_team'))
        if not home or not away:
            return None

        # OU pred + line. prediction_ou di baris adalah int (1 = OVER,
        # 0 = UNDER), bukan string; fallback ke kolom 'prediction' ("OVER 2.75").
        ou_pred = ''
        _ou_raw = get('prediction_ou')
        if _ou_raw is not None:
            try:
                _ou_num = float(_ou_raw)
                if _ou_num == 1:
                    ou_pred = 'OVER'
                elif _ou_num == 0:
                    ou_pred = 'UNDER'
            except (TypeError, ValueError):
                ou_pred = _str(_ou_raw)
        ou_line = _num(get('current_ou'))
        pred_txt = _str(get('prediction'))
        if pred_txt:
            parts = pred_txt.split()
            if len(parts) >= 2:
                if not ou_pred or ou_pred not in ('OVER', 'UNDER'):
                    if parts[0] in ('OVER', 'UNDER'):
                        ou_pred = parts[0]
                if ou_line is None:
                    ou_line = _num(parts[1])
        if ou_line is None:
            ou_line = 2.5

        # Top-3 CS (dengan probabilitas model) dari top3_scores_json.
        top3 = []
        top3_raw = get('top3_scores_json')
        if top3_raw:
            try:
                import json
                parsed = json.loads(str(top3_raw))
                if isinstance(parsed, list):
                    for item in parsed:
                        if isinstance(item, (list, tuple)) and len(item) >= 3:
                            top3.append((int(item[0]), int(item[1]), float(item[2])))
            except (TypeError, ValueError):
                pass
        # Fallback: skor CS dari kolom cs_score_1/2/3 (+ cs_prob bila ada).
        if not top3:
            for i in (1, 2, 3):
                score = _str(get(f'cs_score_{i}'))
                if score and ':' in score:
                    h, a = score.split(':', 1)
                    try:
                        top3.append((int(h), int(a), _num(get(f'cs_prob_{i}'))))
                    except (TypeError, ValueError):
                        pass

        # Rekomendasi CS dari kolom cs_score + cs_odds.
        cs_recs = []
        for i in (1, 2, 3):
            score = _str(get(f'cs_score_{i}'))
            odds = _num(get(f'cs_odds_{i}'))
            if score and ':' in score and odds:
                h, a = score.split(':', 1)
                try:
                    cs_recs.append((int(h), int(a), odds))
                except (TypeError, ValueError):
                    pass

        # Movement 1X2 dari open vs current.
        movement = {}
        for side in ('home', 'draw', 'away'):
            open_v = _num(get(f'open_odds_1x2_{side}'))
            cur_v = _num(get(f'market_odds_1x2_{side}'))
            if open_v is not None and cur_v is not None:
                movement[side] = round(cur_v - open_v, 4)
            else:
                movement[side] = 0.0

        # BTTS: prob dari kolom prob_btts, atau dari fair odds.
        prob_btts = _num(get('prob_btts'))
        fair_yes = _num(get('fair_odds_btts_yes'))
        fair_no = _num(get('fair_odds_btts_no'))
        if prob_btts is None and fair_yes and fair_yes > 0:
            prob_btts = 1.0 / fair_yes
        if fair_yes is None and prob_btts and 0 < prob_btts < 1:
            fair_yes = 1.0 / prob_btts
        if fair_no is None and prob_btts and 0 < prob_btts < 1:
            fair_no = 1.0 / (1.0 - prob_btts)

        # btts_pred dari kolom prediction_btts (1 = YES, 0 = NO).
        _pb_pred = _num(get('prediction_btts'))
        if _pb_pred == 1:
            btts_pred = 'YES'
        elif _pb_pred == 0:
            btts_pred = 'NO'
        else:
            btts_pred = 'N/A'

        rec = _str(get('recommendation'))
        summary = {
            "home": home, "away": away,
            "league": _str(get('league_name'), 'Unknown'),
            "ou_pred": ou_pred, "ou_line": ou_line,
            "over_odds": _num(get('current_over_odds'), 0),
            "under_odds": _num(get('current_under_odds'), 0),
            "expected_goal": _num(get('expected_goal'), 0),
            # Confidence utama: R&D match baru (confidence_ou sudah
            # berisi R&D), legacy match lama apa adanya.
            "confidence_ou": _num(get('confidence_ou')),
            "confidence_ah": _num(get('confidence_ah')),
            "confidence_ou_rd": _num(get('confidence_ou_rd')),
            "confidence_ah_rd": _num(get('confidence_ah_rd')),
            "confidence_rd_version": _str(get('confidence_rd_version')) or None,
            "confidence_rd_source": _str(get('confidence_rd_source')) or None,
            "confidence_rd_snapshot_at": _str(
                get('confidence_rd_snapshot_at')) or None,
            "confidence_calibration_shadow": {
                f"cc_{m}_confidence_production": _num(
                    get(f"cc_{m}_confidence_production"))
                for m in ("ou", "ah")
            } | {
                f"cc_{m}_confidence_shadow": _num(
                    get(f"cc_{m}_confidence_shadow"))
                for m in ("ou", "ah")
            },
            "ev_over": _num(get('ev_over'), 0),
            "ev_under": _num(get('ev_under'), 0),
            "kelly_over": _num(get('kelly_over'), 0),
            "kelly_under": _num(get('kelly_under'), 0),
            "recommendation": rec,
            "rec_color": "a" if rec == "TARUHAN" else "d",
            "stake": _num(get('stake'), 0),
            "btts_pred": btts_pred,
            "confidence_btts": (
                None if _str(get('confidence_rd_version'))
                == 'confidence-rd-v1'
                else _num(get('confidence_btts'))),
            "prob_btts": prob_btts,
            "ht0_pred": "N/A", "insights": [],
            "top3_scores": top3,
            "cs_recommendations": cs_recs,
            # CS taruhan bila ada stake tersimpan; bila stake 0, skor CS
            # adalah info (data pembelajaran, tanpa taruhan).
            "cs_betting_enabled": any((_num(get(f'cs_stake_{i}')) or 0) > 0 for i in (1, 2, 3)),
            "movement": movement,
            "btts_movement": {
                "yes": _num(get('btts_movement_yes'), 0.0),
                "no": _num(get('btts_movement_no'), 0.0),
            },
            "ah_movement": {
                "line": _num(get('ah_movement_line'), 0.0),
                "home": _num(get('ah_movement_home'), 0.0),
                "away": _num(get('ah_movement_away'), 0.0),
            },
            "recommendation_btts": _str(get('recommendation_btts')) or None,
            "stake_btts": _num(get('stake_btts'), 0),
            "market_odds_btts_yes": _num(get('market_odds_btts_yes')),
            "market_odds_btts_no": _num(get('market_odds_btts_no')),
            "fair_odds_btts_yes": fair_yes,
            "fair_odds_btts_no": fair_no,
            "ev_btts_yes": _num(get('ev_btts_yes')),
            "ev_btts_no": _num(get('ev_btts_no')),
            "btts_filter_reason": _str(get('btts_filter_reason')),
            "btts_filtered": bool(get('btts_filtered')) if get('btts_filtered') is not None else False,
            "coherence_reason": _str(get('coherence_reason')),
            "coherence_warnings": [],
            "prediction_ah": _str(get('prediction_ah')) or None,
            "stake_ah": _num(get('stake_ah'), 0),
            "ah_line": _num(get('ah_line')),
            "ah_voor": _str(get('ah_voor')) or None,
            "ev_ah_home": _num(get('ev_ah_home')),
            "ev_ah_away": _num(get('ev_ah_away')),
            "ah_home_odds": _num(get('ah_home_odds')),
            "ah_away_odds": _num(get('ah_away_odds')),
        }
        return summary
    except Exception:
        return None


def summary_to_json(summary: Optional[Dict[str, Any]]) -> Optional[str]:
    """Serialisasi dict summary prediksi ke JSON untuk disimpan di Pending.

    Mengembalikan None bila summary kosong / gagal diserialisasi.
    """
    if not summary:
        return None
    try:
        import json
        return json.dumps(_sanitize_for_json(summary), ensure_ascii=False)
    except (TypeError, ValueError):
        return None


def summary_from_json(json_str) -> Optional[Dict[str, Any]]:
    """Deserialisasi summary prediksi dari kolom summary_json di Pending.

    Mengembalikan None bila kosong / tidak valid.
    """
    if json_str is None:
        return None
    try:
        import json
        if isinstance(json_str, float) and (math.isnan(json_str) or math.isinf(json_str)):
            return None
        text = str(json_str).strip()
        if not text:
            return None
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except (TypeError, ValueError):
        return None


def compute_clv(bet_odds: float, close_odds: float):
    """Closing Line Value (CLV) per 1 unit: bet_odds/close_odds - 1.

    Mengukur apakah odds yang diambil mengalahkan garis penutupan (closing
    line). CLV positif = odds taruhan lebih baik dari close (value didapat);
    CLV negatif = odds taruhan lebih buruk dari close. CLV adalah metrik
    proses terbaik yang teruji — menilai skill tanpa menunggu hasil settlement.
    Odds harus desimal (>1). Mengembalikan None bila input tidak valid
    (mis. closing odds tidak diisi).
    """
    try:
        bet_odds = float(bet_odds)
        close_odds = float(close_odds)
    except (TypeError, ValueError):
        return None
    if bet_odds <= 1.0 or close_odds <= 1.0:
        return None
    return bet_odds / close_odds - 1.0


def platt_calibrate(p: float, coef: float, intercept: float) -> float:
    """Kalibrasi Platt (regresi logistik 1 fitur): sigmoid(coef*p + intercept).
    Dipakai untuk memetakan probabilitas mentah model menjadi probabilitas
    terkalibrasi. Koefisien disimpan sebagai JSON (ou_calibrator.json)."""
    import math
    z = coef * float(p) + intercept
    # Stabil untuk z ekstrem.
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def ev_ou_from_total_probs(total_probs, ou_line: float, over_odds: float, under_odds: float,
                           calibrate_fn=None):
    """Hitung EV Over/Under (per 1 stake) dari distribusi total gol.

    Menangani garis bulat (push), setengah, dan quarter (split stake),
    konsisten dengan split_quarter_line yang dipakai SettlementEngine.
    Odds dianggap desimal (sama seperti settlement).
    total_probs: dict {total_gol: probabilitas}.
    calibrate_fn: bila diberikan, fungsi probabilitas mentah -> terkalibrasi
    (P1-2). Diterapkan pada P(Over) tiap garis split; P(Under) diturunkan
    sebagai 1 - P(Over)_cal - P(push) supaya Over+Under+Push tetap = 1,
    sehingga EV, Kelly, dan pred_ou konsisten memakai probabilitas yang sama.
    Tanpa calibrate_fn, perilaku sama seperti sebelumnya (distribusi mentah).
    Mengembalikan (ev_over, ev_under).
    """
    def ev_single(line, odds, is_over):
        p_over_raw = sum(p for k, p in total_probs.items() if k > line)
        p_push = total_probs.get(int(line), 0.0) if float(line).is_integer() else 0.0
        if calibrate_fn is not None:
            p_over = calibrate_fn(p_over_raw)
        else:
            p_over = p_over_raw
        if is_over:
            return p_over * odds + p_push - 1.0
        p_under = 1.0 - p_over - p_push
        return p_under * odds + p_push - 1.0

    ev_over = 0.0
    ev_under = 0.0
    for line, weight in split_quarter_line(ou_line):
        ev_over += weight * ev_single(line, over_odds, True)
        ev_under += weight * ev_single(line, under_odds, False)
    return ev_over, ev_under

# ============================================================
# FUNGSI HYBRID TOP 3 SCORE
# ============================================================

def calculate_fair_probs(odds_dict):
    if not odds_dict:
        return {}
    implied = {}
    other_odds = None
    for key, odds in odds_dict.items():
        if key == "OTHER":
            other_odds = odds
            continue
        if odds and odds > 1.0:
            implied[key] = 1.0 / odds
    if other_odds and other_odds > 1.0:
        implied["OTHER"] = 1.0 / other_odds
    total_implied = sum(implied.values())
    if total_implied <= 0:
        return {}
    fair_probs = {k: v / total_implied for k, v in implied.items()}
    return fair_probs

# get_hybrid_top3 DIHAPUS (2026-12-04): ranking hybrid model x pasar
# membuang skor top-1 model (Bali 1:1, 6,2%) karena odds bandar mendominasi
# perkalian. Rekomendasi CS kini memakai top-3 model langsung (top3_scores).
# calculate_fair_probs dipertahankan — masih dipakai coherence filter.

# ============================================================
# FUNGSI 1X2
# ============================================================

def parse_odds_1x2_csv(file_content: bytes) -> dict:
    df = pd.read_csv(BytesIO(file_content))
    home_col = draw_col = away_col = None
    for col in df.columns:
        col_lower = col.lower().strip()
        if col_lower in ['home', '1']:
            home_col = col
        elif col_lower in ['draw', 'x', '0']:
            draw_col = col
        elif col_lower in ['away', '2']:
            away_col = col
    if home_col is None or draw_col is None or away_col is None:
        if len(df.columns) >= 3:
            home_col = df.columns[0]
            draw_col = df.columns[1]
            away_col = df.columns[2]
        else:
            return {}
    row = df.iloc[0]
    try:
        return {
            'home': float(row[home_col]),
            'draw': float(row[draw_col]),
            'away': float(row[away_col])
        }
    except:
        return {}


def ah_line_split_negative_flag(val) -> str:
    """Flag format garis split negatif yang dulu salah parse (2026-12-14).

    Format bandar '-0.5/1' berarti -0.5 dan -1 (tanda minus berlaku
    untuk kedua sub-garis), bukan -0.5 dan +1. Parser lama merata-rata
    naif menjadi +0,25. Flag ini menandai match terdampak pada data
    baru; match lama/profit tersimpan tidak diubah.
    """
    text = str(val or '').strip()
    if '/' not in text:
        return ''
    first, _, second = text.partition('/')
    first = first.strip()
    second = second.strip()
    if first.startswith('-') and second and second[0] not in '+-':
        return 'ah_line_split_negative_corrected'
    return ''


def _parse_ah_line(val: str) -> float:
    """Convert AH line from string like '0.5/1' to decimal.

    Garis split negatif: '-0.5/1' = (-0.5 + -1)/2 = -0.75 dan
    '-1/1.5' = -1.25; tanda di depan berlaku untuk kedua sub-garis
    bila sub-garis kedua tidak bertanda sendiri. '-0/-0.5' = -0.25.
    Format positif tidak berubah: '0.5/1' = 0.75.
    """
    val = str(val or '').strip()
    if '/' in val:
        parts = val.split('/')
        try:
            a = float(parts[0])
            b = float(parts[1])
            second = parts[1].strip()
            if parts[0].strip().startswith('-') and second[:1] not in ('+', '-'):
                b = -abs(b)
            return (a + b) / 2.0
        except Exception:
            return 0.0
    else:
        try:
            return float(val)
        except Exception:
            return 0.0


def _convert_hk_odds(odds: List[float]) -> List[float]:
    """Convert Hong Kong odds to decimal (+1) if all < 2.0, else keep."""
    if all(o < 2.0 for o in odds):
        return [o + 1.0 for o in odds]
    return odds


def parse_teams_from_filename(filename: str):
    """Pecah nama file menjadi (home_team, away_team).

    Menangani berbagai penamaan file yang umum dipakai Ery, termasuk yang
    sebelumnya membuat aplikasi crash:
      'Atl_tico_Nacional_vs_Millonarios.csv' -> ('Atl tico Nacional', 'Millonarios')
      'Real Madrid vs Barcelona.csv'         -> ('Real Madrid', 'Barcelona')
      'Real Madrid - Barcelona.csv'          -> ('Real Madrid', 'Barcelona')
      'Liverpool v Chelsea.csv'              -> ('Liverpool', 'Chelsea')
    Mengembalikan (None, None) bila tidak ada pemisah yang dikenali, supaya
    pemanggil bisa menampilkan pesan yang jelas alih-alih crash ValueError.
    """
    import os
    import re

    stem = os.path.splitext(os.path.basename(str(filename or "")))[0].strip()
    # Awalan 'CS_' adalah konvensi file odds gabungan, bukan nama tim.
    if stem.upper().startswith("CS_") or stem.upper().startswith("CS-"):
        stem = stem[3:]
    # Normalisasi: underscore -> spasi, rapatkan spasi ganda.
    normalized = re.sub(r"\s+", " ", stem.replace("_", " ")).strip()
    # Pemisah, dicoba dari yang paling spesifik. 'vs' case-insensitive.
    for sep in (r"\s+vs\s+", r"\s+v\s+", r"\s+-\s+"):
        parts = re.split(sep, normalized, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            return parts[0].strip(), parts[1].strip()
    return None, None


def resolve_match_teams(df, filename: str):
    """Sumber nama tim untuk satu match, urutan prioritas:
    1) kolom home_team / away_team di CSV (bila ada),
    2) nama file via parse_teams_from_filename.
    Mengembalikan (home, away); melempar ValueError dengan pesan yang jelas
    bila keduanya tidak tersedia.
    """
    if "home_team" in df.columns and "away_team" in df.columns:
        home = str(df["home_team"].iloc[0]).strip()
        away = str(df["away_team"].iloc[0]).strip()
        if home and away and home.lower() != "nan" and away.lower() != "nan":
            return home, away
    home, away = parse_teams_from_filename(filename)
    if home is None or away is None:
        raise ValueError(
            "Nama tim tidak dapat ditentukan. Beri nama file 'Home vs Away.csv' "
            "(contoh: 'Real Madrid vs Barcelona.csv') atau tambahkan kolom "
            "home_team dan away_team di dalam CSV."
        )
    return home, away


def parse_combined_odds_csv(file_content: bytes) -> Dict[str, Any]:
    """Robust parser untuk format gabungan 1X2 + Correct Score + Asian Handicap + BTTS."""
    import csv

    result = {
        '1x2': None,
        'cs': None,
        'open_1x2': None,
        'ah': None,
        'btts': None,
        'errors': [],
        'warnings': [],
        'format': None,
    }

    if not file_content:
        result['errors'].append('File kosong.')
        return result

    try:
        text = file_content.decode('utf-8-sig')
    except UnicodeDecodeError:
        try:
            text = file_content.decode('utf-8')
        except Exception as e:
            result['errors'].append(f'Encoding CSV tidak dapat dibaca: {e}')
            return result

    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines:
        result['errors'].append('CSV tidak memiliki baris data.')
        return result

    def norm(x):
        return str(x).strip().lower().replace('\ufeff', '')

    # -------------------------
    # 1X2 block
    # -------------------------
    for i, line in enumerate(lines):
        try:
            row = next(csv.reader([line]))
        except Exception:
            continue
        headers = [norm(x) for x in row]
        if {'open_1x2_home', 'open_1x2_draw', 'open_1x2_away',
            'current_1x2_home', 'current_1x2_draw', 'current_1x2_away'}.issubset(set(headers)):
            if i + 1 < len(lines):
                try:
                    vals = next(csv.reader([lines[i + 1]]))
                    mapping = {headers[j]: vals[j].strip() for j in range(min(len(headers), len(vals)))}
                    result['open_1x2'] = {
                        'home': float(mapping['open_1x2_home']),
                        'draw': float(mapping['open_1x2_draw']),
                        'away': float(mapping['open_1x2_away']),
                    }
                    result['1x2'] = {
                        'home': float(mapping['current_1x2_home']),
                        'draw': float(mapping['current_1x2_draw']),
                        'away': float(mapping['current_1x2_away']),
                    }
                    result['format'] = 'combined_open_current_1x2'
                except Exception as e:
                    result['errors'].append(f'1X2 open/current tidak valid: {e}')
            else:
                result['errors'].append('Baris data 1X2 tidak ditemukan.')
            break

    # Legacy simple 1X2
    if result['1x2'] is None:
        for i, line in enumerate(lines):
            try:
                row = next(csv.reader([line]))
            except Exception:
                continue
            headers = [norm(x) for x in row]
            if {'home', 'draw', 'away'}.issubset(set(headers)) or {'1', 'x', '2'}.issubset(set(headers)):
                if i + 1 < len(lines):
                    try:
                        vals = next(csv.reader([lines[i + 1]]))
                        mapping = {headers[j]: vals[j].strip() for j in range(min(len(headers), len(vals)))}
                        hk, dk, ak = ('home', 'draw', 'away') if 'home' in headers else ('1', 'x', '2')
                        result['1x2'] = {
                            'home': float(mapping[hk]), 'draw': float(mapping[dk]), 'away': float(mapping[ak])
                        }
                        result['format'] = result['format'] or 'simple_1x2'
                    except Exception as e:
                        result['errors'].append(f'1X2 sederhana tidak valid: {e}')
                break

    # -------------------------
    # Correct Score block
    # -------------------------
    cs_start = None
    for i, line in enumerate(lines):
        try:
            row = [norm(x) for x in next(csv.reader([line]))]
        except Exception:
            continue
        if len(row) >= 3 and 'type' in row and 'score' in row and 'odds' in row:
            cs_start = i
            break

    if cs_start is not None:
        try:
            reader = csv.reader(lines[cs_start:])
            header = [norm(x) for x in next(reader)]
            idx_type = header.index('type')
            idx_score = header.index('score')
            idx_odds = header.index('odds')
            cs = {}
            for row in reader:
                # Baris kosong atau tidak cukup kolom dilewati
                if len(row) < 3:
                    continue
                # Hentikan jika bertemu header blok berikutnya (jumlah kolom bukan 3 atau mengandung kata kunci AH/BTTS)
                if len(row) != 3 or any(kw in norm(row[0]) for kw in ['ah_line', 'ah_home', 'btts_yes', 'btts_no']):
                    break
                score = str(row[idx_score]).strip().upper()
                bet_type = str(row[idx_type]).strip().lower()
                if not score:
                    continue
                try:
                    odd = float(str(row[idx_odds]).strip())
                except (TypeError, ValueError):
                    continue
                if odd <= 1.0:
                    continue
                if norm(score) == 'other':
                    key = 'OTHER'
                else:
                    parts = score.replace(' ', '').split(':')
                    if len(parts) == 2 and bet_type == 'away':
                        key = f"{parts[1]}:{parts[0]}"
                    else:
                        key = score.replace(' ', '')
                cs[key] = odd
            if cs:
                result['cs'] = cs
                result['format'] = result['format'] or 'correct_score'
            else:
                result['errors'].append('Bagian Correct Score ditemukan tetapi tidak ada odds valid.')
        except Exception as e:
            result['errors'].append(f'Correct Score tidak valid: {e}')

    # -------------------------
    # Asian Handicap block (setelah CS)
    # -------------------------
    ah_start = None
    for i in range(cs_start + 1 if cs_start else 0, len(lines)):
        try:
            row = [norm(x) for x in next(csv.reader([lines[i]]))]
        except Exception:
            continue
        if any('ah_line' in x or 'ah_home' in x or 'ah_away' in x for x in row):
            ah_start = i
            break

    if ah_start is not None:
        try:
            reader = csv.reader(lines[ah_start:])
            header = [norm(x) for x in next(reader)]
            def find_col(*names):
                for name in names:
                    if name in header:
                        return header.index(name)
                return None
            open_line_idx = find_col('open_ah_line')
            open_home_idx = find_col('open_ah_home')
            open_away_idx = find_col('open_ah_away')
            cur_line_idx = find_col('current_ah_line')
            cur_home_idx = find_col('current_ah_home')
            cur_away_idx = find_col('current_ah_away')
            if None in (open_line_idx, open_home_idx, open_away_idx, cur_line_idx, cur_home_idx, cur_away_idx):
                result['errors'].append('Kolom Asian Handicap tidak lengkap.')
            else:
                data_row = next(reader)
                open_line = _parse_ah_line(data_row[open_line_idx])
                cur_line = _parse_ah_line(data_row[cur_line_idx])
                raw_odds = [
                    float(data_row[open_home_idx]),
                    float(data_row[open_away_idx]),
                    float(data_row[cur_home_idx]),
                    float(data_row[cur_away_idx])
                ]
                odds_dec = _convert_hk_odds(raw_odds)
                _line_flag = (
                    ah_line_split_negative_flag(data_row[open_line_idx])
                    or ah_line_split_negative_flag(data_row[cur_line_idx]))
                result['ah'] = {
                    'open_line': open_line,
                    'open_home': odds_dec[0],
                    'open_away': odds_dec[1],
                    'current_line': cur_line,
                    'current_home': odds_dec[2],
                    'current_away': odds_dec[3],
                    # Mentah + flag audit parser split negatif; hanya
                    # data baru, match lama tidak diubah.
                    'open_line_raw': str(data_row[open_line_idx]).strip(),
                    'current_line_raw': str(data_row[cur_line_idx]).strip(),
                    'line_parse_flag': _line_flag,
                }
        except Exception as e:
            result['errors'].append(f'Asian Handicap tidak valid: {e}')

    # -------------------------
    # BTTS block (setelah AH atau setelah CS)
    # -------------------------
    btts_start = None
    search_start = (ah_start + 1) if ah_start else (cs_start + 1 if cs_start else 0)
    for i in range(search_start, len(lines)):
        try:
            row = [norm(x) for x in next(csv.reader([lines[i]]))]
        except Exception:
            continue
        if 'open_btts_yes' in row or 'current_btts_yes' in row:
            btts_start = i
            break

    if btts_start is not None:
        try:
            reader = csv.reader(lines[btts_start:])
            header = [norm(x) for x in next(reader)]
            def find_col(name):
                if name in header: return header.index(name)
                return None
            open_yes_idx = find_col('open_btts_yes')
            open_no_idx = find_col('open_btts_no')
            cur_yes_idx = find_col('current_btts_yes')
            cur_no_idx = find_col('current_btts_no')
            if None in (open_yes_idx, open_no_idx, cur_yes_idx, cur_no_idx):
                result['errors'].append('Kolom BTTS tidak lengkap.')
            else:
                data_row = next(reader)
                result['btts'] = {
                    'open_yes': float(data_row[open_yes_idx]),
                    'open_no': float(data_row[open_no_idx]),
                    'current_yes': float(data_row[cur_yes_idx]),
                    'current_no': float(data_row[cur_no_idx])
                }
        except Exception as e:
            result['errors'].append(f'BTTS tidak valid: {e}')

    if result['1x2'] is None:
        result['errors'].append('Odds 1X2 tidak ditemukan.')
    if result['cs'] is None:
        result['errors'].append('Odds Correct Score tidak ditemukan.')

    if result['1x2'] is not None and result['cs'] is not None:
        result['warnings'].append(f"Berhasil membaca 1X2 + {len(result['cs'])} Correct Score odds.")

    return result
