"""Shadow faktor kandang 1,240 split lambda CS/AH.

Preregistrasi R&D 2026-12-16 (cs-home-factor-1240), persetujuan Ery
memasang shadow. Definisi beku persis uji: lambda kandang/tandang
sekarang diturunkan dari distribusi score_probs model, total lambda
dipertahankan, odds share kandang dikali 1,240, grid Dixon-Coles
rho -0,10 ukuran 0-10. Baseline pembanding grid DC rekonstruksi
dari lambda sekarang. Hanya pencatatan Paper Rp0; keputusan, stake,
threshold, dan gate produksi tidak berubah. Target n>=1300 complete
prospektif settle; metrik utama selisih logloss CS shadow-baseline
(negatif = shadow lebih baik), sekunder selisih Brier CS/AH.
"""
from __future__ import annotations

import ast
import json
import math
from datetime import datetime, timedelta, timezone

TARGET_N = 1300
HOME_FACTOR = 1.240
RHO = -0.10
GRID = 11
_WIB = timezone(timedelta(hours=7))
HF_VERSION = "home-factor-1240-shadow-v1-20261216"
HF_RULE = "lambda_total_fixed_home_share_odds_x1240_dc_rho-010"

HOME_FACTOR_COLUMNS = [
    "hf_version", "hf_rule", "hf_snapshot_at_utc", "hf_kickoff_utc",
    "hf_status", "hf_status_reason", "hf_home_factor",
    "hf_lambda_home_baseline", "hf_lambda_away_baseline",
    "hf_lambda_total", "hf_lambda_home", "hf_lambda_away",
    "hf_top1", "hf_top1_p", "hf_top2", "hf_top2_p", "hf_top3",
    "hf_top3_p", "hf_baseline_top1", "hf_baseline_top1_p",
    "hf_ah_line", "hf_p_ah_home", "hf_p_ah_home_baseline",
    "hf_ou_line", "hf_p_over", "hf_p_over_baseline",
    "hf_stake_hypothetical",
]


def _num(v):
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _text(v):
    if v is None:
        return None
    text = str(v).strip()
    return text if text and text.lower() not in ("nan", "none", "nat") \
        else None


def _parse_time(v, naive=_WIB):
    if isinstance(v, datetime):
        parsed = v
    else:
        text = _text(v)
        if text is None:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            parsed = None
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
                        "%Y-%m-%d"):
                try:
                    parsed = datetime.strptime(text, fmt)
                    break
                except ValueError:
                    continue
            if parsed is None:
                return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=naive)
    return parsed.astimezone(timezone.utc)


def _iso(parsed):
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ") if parsed else None


def _score_probs(value):
    """Parse score_probs list tuple / JSON / literal string."""
    if value is None:
        return None
    if isinstance(value, str):
        text = _text(value)
        if text is None:
            return None
        try:
            value = json.loads(text)
        except ValueError:
            try:
                value = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return None
    try:
        out = [(int(h), int(a), float(p)) for h, a, p in value
               if float(p) > 0]
    except (TypeError, ValueError):
        return None
    return out or None


def _lambdas_from_probs(probs):
    total = sum(p for _, _, p in probs)
    if total <= 0:
        return None, None
    lam_home = sum(h * p for h, _, p in probs) / total
    lam_away = sum(a * p for _, a, p in probs) / total
    return lam_home, lam_away


def _dc_grid(lam_home, lam_away, rho=RHO):
    def pmf(k, lam):
        return math.exp(-lam) * lam ** k / math.factorial(k)
    grid = [[pmf(h, lam_home) * pmf(a, lam_away)
             for a in range(GRID)] for h in range(GRID)]
    grid[0][0] *= 1 - lam_home * lam_away * rho
    grid[0][1] *= 1 + lam_home * rho
    grid[1][0] *= 1 + lam_away * rho
    grid[1][1] *= 1 - rho
    grid = [[max(c, 0.0) for c in row] for row in grid]
    mass = sum(sum(row) for row in grid)
    if mass <= 0:
        return None
    return [[c / mass for c in row] for row in grid]


def _frac(value, line):
    def one(bound):
        return 1.0 if value > bound else 0.5 if value == bound else 0.0
    frac = abs(line) % 1
    if abs(frac - 0.25) < 1e-9 or abs(frac - 0.75) < 1e-9:
        return (one(line - 0.25) + one(line + 0.25)) / 2
    return one(line)


def _grid_frac(grid, line, kind):
    if grid is None or line is None:
        return None
    return sum(grid[h][a] * _frac(h - a if kind == "ah" else h + a,
                                   line)
               for h in range(GRID) for a in range(GRID))


def _top(grid, n=3):
    cells = sorted(((grid[h][a], h, a) for h in range(GRID)
                    for a in range(GRID)), reverse=True)
    return [(f"{h}-{a}", p) for p, h, a in cells[:n]]


def compute_home_factor_shadow(summary, row=None, kickoff_time=None,
                               now=None):
    summary, row = summary or {}, row or {}
    merged = {**summary, **row}
    now_utc = _parse_time(now, timezone.utc) if now is not None \
        else datetime.now(timezone.utc)
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    kickoff_utc = _parse_time(
        kickoff_time or merged.get("kickoff_time")
        or merged.get("kickoff_utc"))
    probs = _score_probs(summary.get("score_probs")
                         or merged.get("score_probs"))
    lam_h0 = lam_a0 = None
    if probs:
        lam_h0, lam_a0 = _lambdas_from_probs(probs)
    total = lam_h0 + lam_a0 if None not in (lam_h0, lam_a0) else None
    lam_h = lam_a = None
    if total and lam_h0 is not None and lam_a0 is not None:
        share = HOME_FACTOR * lam_h0 / (HOME_FACTOR * lam_h0 + lam_a0)
        lam_h, lam_a = total * share, total * (1 - share)
    grid = _dc_grid(lam_h, lam_a) if None not in (lam_h, lam_a) \
        else None
    grid_base = _dc_grid(lam_h0, lam_a0) \
        if None not in (lam_h0, lam_a0) else None
    ah_line = _num(merged.get("current_ah_line"))
    if ah_line is None:
        ah_line = _num(merged.get("ah_line"))
    ou_line = _num(merged.get("current_ou"))
    if ou_line is None:
        ou_line = _num(merged.get("ou_line"))
    stamps = {}
    for name, keys in (
            ("odds", ("odds_snapshot_at", "odds_snapshot_at_utc")),
            ("stats", ("stats_snapshot_at", "stats_snapshot_at_utc")),
            ("mentalitas", ("mentalitas_snapshot_at",
                            "mentalitas_snapshot_at_utc")),
            ("besoccer", ("besoccer_snapshot_at_utc",
                          "besoccer_snapshot_at"))):
        stamps[name] = next(
            (_parse_time(merged.get(k), timezone.utc) for k in keys
             if _parse_time(merged.get(k), timezone.utc)), None)
    missing = [name for name, value in (
        ("kickoff", kickoff_utc), ("score_probs", probs),
        ("lambda", total)) if value is None]
    for name, stamp in stamps.items():
        if stamp is None:
            missing.append(f"{name}_snapshot_at")
        elif kickoff_utc and stamp >= kickoff_utc:
            missing.append(f"{name}_after_kickoff")
    if kickoff_utc is not None and now_utc >= kickoff_utc:
        status = "after_kickoff"
        reason = "snapshot_at_or_after_kickoff"
        if missing:
            reason += ";missing:" + ",".join(missing)
    elif missing:
        status, reason = "incomplete", "missing:" + ",".join(missing)
    else:
        status, reason = "complete", None
    top = _top(grid) if grid else []
    top_base = _top(grid_base, 1) if grid_base else []
    out = {column: None for column in HOME_FACTOR_COLUMNS}
    out.update({
        "hf_version": HF_VERSION, "hf_rule": HF_RULE,
        "hf_snapshot_at_utc": _iso(now_utc),
        "hf_kickoff_utc": _iso(kickoff_utc),
        "hf_status": status, "hf_status_reason": reason,
        "hf_home_factor": HOME_FACTOR,
        "hf_lambda_home_baseline": lam_h0,
        "hf_lambda_away_baseline": lam_a0,
        "hf_lambda_total": total,
        "hf_lambda_home": lam_h, "hf_lambda_away": lam_a,
        "hf_ah_line": ah_line,
        "hf_p_ah_home": _grid_frac(grid, ah_line, "ah"),
        "hf_p_ah_home_baseline": _grid_frac(grid_base, ah_line, "ah"),
        "hf_ou_line": ou_line,
        "hf_p_over": _grid_frac(grid, ou_line, "ou"),
        "hf_p_over_baseline": _grid_frac(grid_base, ou_line, "ou"),
        "hf_stake_hypothetical": 0.0,
    })
    for i, (score, p) in enumerate(top, start=1):
        out[f"hf_top{i}"] = score
        out[f"hf_top{i}_p"] = p
    if top_base:
        out["hf_baseline_top1"], out["hf_baseline_top1_p"] = top_base[0]
    return out


def _cs_metrics(grid, home, away):
    if grid is None or home >= GRID or away >= GRID:
        return None, None
    p_actual = grid[home][away]
    logloss = -math.log(max(p_actual, 1e-12))
    brier = sum((grid[h][a] - (1.0 if (h, a) == (home, away)
                                else 0.0)) ** 2
                for h in range(GRID) for a in range(GRID))
    return logloss, brier


def evaluate_home_factor_shadow(history_df, pending_df=None,
                                dataset_df=None):
    records = {}
    for df, kind in ((pending_df, "pending"), (dataset_df, "settled"),
                     (history_df, "settled")):
        if df is None or getattr(df, "empty", True) \
                or "hf_version" not in getattr(df, "columns", []):
            continue
        for _, raw in df.iterrows():
            row = raw.to_dict()
            if _text(row.get("hf_version")) != HF_VERSION:
                continue
            uid = _text(row.get("match_uid")) or "|".join(str(
                row.get(k)) for k in ("home_team", "away_team",
                                      "hf_kickoff_utc"))
            old = records.get(uid, {})
            records[uid] = {"row": row, "pending_source":
                            old.get("pending_source", False)
                            or kind == "pending"}
    counts = {"complete": 0, "incomplete": 0, "after_kickoff": 0}
    pending, settled = [], []
    for record in records.values():
        row = record["row"]
        status = _text(row.get("hf_status")) or "incomplete"
        if status in counts:
            counts[status] += 1
        if status != "complete":
            continue
        entry = {
            "match": f"{row.get('home_team')} vs {row.get('away_team')}",
            "kickoff_utc": _text(row.get("hf_kickoff_utc")),
            "top1": _text(row.get("hf_top1")),
            "top3": [_text(row.get(f"hf_top{i}")) for i in (1, 2, 3)],
            "ah_line": _num(row.get("hf_ah_line")),
            "p_ah_home": _num(row.get("hf_p_ah_home")),
            "p_ah_home_baseline": _num(
                row.get("hf_p_ah_home_baseline")),
        }
        home, away = _num(row.get("home_goals")), \
            _num(row.get("away_goals"))
        lam_h, lam_a = _num(row.get("hf_lambda_home")), \
            _num(row.get("hf_lambda_away"))
        lam_h0 = _num(row.get("hf_lambda_home_baseline"))
        lam_a0 = _num(row.get("hf_lambda_away_baseline"))
        if home is not None and away is not None \
                and None not in (lam_h, lam_a, lam_h0, lam_a0):
            home, away = int(home), int(away)
            grid = _dc_grid(lam_h, lam_a)
            grid_base = _dc_grid(lam_h0, lam_a0)
            ll, brier = _cs_metrics(grid, home, away)
            ll0, brier0 = _cs_metrics(grid_base, home, away)
            entry.update({
                "ft": f"{home}-{away}", "logloss": ll,
                "logloss_baseline": ll0, "brier_cs": brier,
                "brier_cs_baseline": brier0,
                "hit1": entry["top1"] == f"{home}-{away}",
                "hit_top3": f"{home}-{away}" in entry["top3"],
            })
            if entry["ah_line"] is not None \
                    and entry["p_ah_home"] is not None \
                    and entry["p_ah_home_baseline"] is not None:
                y_ah = _frac(home - away, entry["ah_line"])
                entry["brier_ah"] = (entry["p_ah_home"] - y_ah) ** 2
                entry["brier_ah_baseline"] = (
                    entry["p_ah_home_baseline"] - y_ah) ** 2
            settled.append(entry)
        elif record["pending_source"]:
            pending.append(dict(entry, ft=None))
    settled.sort(key=lambda e: (e.get("kickoff_utc") or "", e["match"]))
    pending.sort(key=lambda e: (e.get("kickoff_utc") or "", e["match"]))

    def mean(key, rows=settled):
        vals = [e[key] for e in rows if e.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    def diff(key, base):
        rows = [e for e in settled if e.get(key) is not None
                and e.get(base) is not None]
        if not rows:
            return None, 0
        return (sum(e[key] - e[base] for e in rows) / len(rows),
                len(rows))

    ll_diff, _ = diff("logloss", "logloss_baseline")
    brier_diff, _ = diff("brier_cs", "brier_cs_baseline")
    ah_diff, ah_n = diff("brier_ah", "brier_ah_baseline")
    n = len(settled)
    return {
        "version": HF_VERSION, "rule": HF_RULE,
        "total_snapshot_n": len(records),
        "complete_n": counts["complete"],
        "incomplete_n": counts["incomplete"],
        "after_kickoff_n": counts["after_kickoff"],
        "pending_n": len(pending), "settled_n": n,
        "target_n": TARGET_N, "sample_progress": f"{n}/{TARGET_N}",
        "sample_gate_met": n >= TARGET_N,
        "logloss": mean("logloss"),
        "logloss_baseline": mean("logloss_baseline"),
        "logloss_diff_shadow_minus_baseline": ll_diff,
        "brier_cs": mean("brier_cs"),
        "brier_cs_baseline": mean("brier_cs_baseline"),
        "brier_cs_diff": brier_diff,
        "brier_ah": mean("brier_ah"),
        "brier_ah_baseline": mean("brier_ah_baseline"),
        "brier_ah_diff": ah_diff, "brier_ah_n": ah_n,
        "top1_11_share": (sum(e["top1"] == "1-1" for e in settled) / n
                          if n else None),
        "hit1": mean("hit1"), "hit_top3": mean("hit_top3"),
        "gates": {
            "n>=1300_complete_settle": n >= TARGET_N,
            "logloss_beats_baseline": bool(
                ll_diff is not None and ll_diff < 0),
            "brier_ah_beats_baseline": bool(
                ah_diff is not None and ah_diff < 0),
        },
        "settled": settled, "pending": pending,
    }
