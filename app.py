# ============================================================
# FOOTBALL AI V2 – PRODUCTION (DUAL STORAGE)
# ============================================================
import streamlit as st
import pandas as pd
import numpy as np
import ast
import inspect
import json
import os
from datetime import datetime, timedelta, timezone
from xgboost import XGBRegressor, XGBClassifier
from scipy.stats import poisson
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, brier_score_loss, log_loss,
    mean_absolute_error, mean_squared_error
)
from typing import Optional, List, Dict, Tuple, Any
from dataclasses import dataclass, field
from pathlib import Path
import plotly.express as px
import html as _html
import io
import zipfile

# --- Modular imports ---
# Streamlit dapat me-redeploy file satu per satu sementara sesi lain
# mengimpor. Pada log 2026-12-14, watcher/import machinery menghapus
# modul lokal dari sys.modules di tengah import sehingga Python
# melempar KeyError (bukan ImportError) untuk config/utils/services/ui.
# Karena itu SEMUA import lokal ditangkap dengan ``except Exception``.
# Modul opsional (shadow/evaluator/display) menjadi None/stub; modul
# inti yang gagal membuat aplikasi masuk mode aman di main(): tidak
# ada upload, Save Pending, atau settlement yang ditulis dengan kode
# setengah ter-deploy. Kode ini sengaja TIDAK menghapus/purge
# sys.modules.
_LOCAL_IMPORT_ERRORS = {}
_CRITICAL_LOCAL_IMPORTS = set()


def _record_local_import_error(module, exc, critical=False):
    _LOCAL_IMPORT_ERRORS[module] = f"{type(exc).__name__}: {exc}"
    if critical:
        _CRITICAL_LOCAL_IMPORTS.add(module)


def _unavailable_local(name):
    def _raise(*args, **kwargs):
        raise RuntimeError(
            f"Modul lokal {name} belum tersedia pada deploy ini; "
            "muat ulang setelah redeploy selesai.")
    _raise.__name__ = str(name).replace('.', '_')
    return _raise


class _UnavailableLocal:
    """Placeholder kelas/modul inti; pemakaian nyata gagal eksplisit."""

    def __init__(self, name):
        self._name = name

    def __call__(self, *args, **kwargs):
        raise RuntimeError(
            f"Modul lokal {self._name} belum tersedia pada deploy ini; "
            "muat ulang setelah redeploy selesai.")

    def __getattr__(self, item):
        return _unavailable_local(f"{self._name}.{item}")


def _render_local_unavailable(*args, **kwargs):
    st.warning(
        "Fitur tampilan ini sementara tidak tersedia selama redeploy. "
        "Upload, Pending, dan settlement tidak diubah oleh fitur ini.")


def _critical_local_import_errors():
    return {
        module: _LOCAL_IMPORT_ERRORS[module]
        for module in sorted(_CRITICAL_LOCAL_IMPORTS)
        if module in _LOCAL_IMPORT_ERRORS
    }

try:
    from config import APP_TITLE, APP_VERSION, EXPECTED_FEATURES, load_league_round_config, CS_BETTING_ENABLED, BTTS_BETTING_ENABLED
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('config', _exc, critical=True)
    APP_TITLE = 'Football AI V2'
    APP_VERSION = 'redeploy'
    EXPECTED_FEATURES = []
    load_league_round_config = lambda: {}
    CS_BETTING_ENABLED = False
    BTTS_BETTING_ENABLED = False
try:
    from utils import (
        safe_html, calc_kelly, kelly_from_ev, reorder_columns, get_valid_time, normalize_kickoff,
        parse_odds_csv, get_cs_recommendations, calculate_fair_probs,
        ev_ou_from_total_probs, resolve_match_teams, platt_calibrate,
        summary_to_json, summary_from_json, reconstruct_summary_from_row, round_stake,
    )
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('utils', _exc, critical=True)
    safe_html = lambda value: _html.escape(str(value))
    calc_kelly = _unavailable_local('utils.calc_kelly')
    kelly_from_ev = _unavailable_local('utils.kelly_from_ev')
    reorder_columns = lambda df, *args, **kwargs: df
    get_valid_time = _unavailable_local('utils.get_valid_time')
    normalize_kickoff = _unavailable_local('utils.normalize_kickoff')
    parse_odds_csv = _unavailable_local('utils.parse_odds_csv')
    get_cs_recommendations = _unavailable_local('utils.get_cs_recommendations')
    calculate_fair_probs = _unavailable_local('utils.calculate_fair_probs')
    ev_ou_from_total_probs = _unavailable_local('utils.ev_ou_from_total_probs')
    resolve_match_teams = _unavailable_local('utils.resolve_match_teams')
    platt_calibrate = lambda p, *args, **kwargs: float(p)
    summary_to_json = lambda summary: json.dumps(summary, default=str)
    summary_from_json = lambda value: json.loads(value) if isinstance(value, str) else {}
    reconstruct_summary_from_row = _unavailable_local('utils.reconstruct_summary_from_row')
    round_stake = lambda value: value
# Entrypoint menang utils lama: safe_html selalu koersi float/None/NaN.
_safe_html_imported = safe_html
def safe_html(value):
    import math as _m
    if value is None or (isinstance(value,float) and _m.isnan(value)):
        value = ''
    return _html.escape(str(value))
try:
    from services.settlement import SettlementEngine
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.settlement', _exc, critical=True)
    SettlementEngine = _UnavailableLocal('services.settlement.SettlementEngine')
try:
    from services.feature_eng import add_features
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.feature_eng', _exc, critical=True)
    add_features = _unavailable_local('services.feature_eng.add_features')
try:
    from services.model_evaluator import evaluate_model
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.model_evaluator', _exc, critical=False)
    evaluate_model = None
try:
    from services.profit_calculator import ProfitCalculator
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.profit_calculator', _exc, critical=True)
    ProfitCalculator = _UnavailableLocal('services.profit_calculator.ProfitCalculator')
try:
    from services.match_pnl import apply_1x2_odds_floor, ONE_X_TWO_MIN_ODDS
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.match_pnl', _exc, critical=True)
    apply_1x2_odds_floor = _unavailable_local('services.match_pnl.apply_1x2_odds_floor')
    ONE_X_TWO_MIN_ODDS = 1.0
try:
    from services.btts_filter import evaluate_btts_filter, normalize_btts_record, BTTS_FILTER_VERSION
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.btts_filter', _exc, critical=True)
    evaluate_btts_filter = _unavailable_local('services.btts_filter.evaluate_btts_filter')
    normalize_btts_record = _unavailable_local('services.btts_filter.normalize_btts_record')
    BTTS_FILTER_VERSION = 'unavailable'
try:
    from services.nobet_accuracy import x12_nobet, ah_nobet, ou_nobet, btts_nobet, x12_top_pick, ah_top_pick, btts_top_pick, count_verdicts
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.nobet_accuracy', _exc, critical=True)
    x12_nobet = _unavailable_local('services.nobet_accuracy.x12_nobet')
    ah_nobet = _unavailable_local('services.nobet_accuracy.ah_nobet')
    ou_nobet = _unavailable_local('services.nobet_accuracy.ou_nobet')
    btts_nobet = _unavailable_local('services.nobet_accuracy.btts_nobet')
    x12_top_pick = _unavailable_local('services.nobet_accuracy.x12_top_pick')
    ah_top_pick = _unavailable_local('services.nobet_accuracy.ah_top_pick')
    btts_top_pick = _unavailable_local('services.nobet_accuracy.btts_top_pick')
    count_verdicts = _unavailable_local('services.nobet_accuracy.count_verdicts')
try:
    from services.resource_registry import Resource, ResourceRegistry, OPTIONAL_RESOURCES
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.resource_registry', _exc, critical=True)
    Resource = _UnavailableLocal('services.resource_registry.Resource')
    ResourceRegistry = _UnavailableLocal('services.resource_registry.ResourceRegistry')
    OPTIONAL_RESOURCES = []
try:
    from services.storage import (
        StorageProvider,
        LocalStorageProvider,
        GitHubStorageProvider,
        DatabaseManager
    )
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.storage', _exc, critical=True)
    StorageProvider = _UnavailableLocal('services.storage.StorageProvider')
    LocalStorageProvider = _UnavailableLocal('services.storage.LocalStorageProvider')
    GitHubStorageProvider = _UnavailableLocal('services.storage.GitHubStorageProvider')
    DatabaseManager = _UnavailableLocal('services.storage.DatabaseManager')
try:
    from ui.components import render_prediction_card
except Exception as _exc:  # redeploy sebagian: kartu display tidak boleh mematikan app
    _record_local_import_error('ui.components', _exc)
    def render_prediction_card(summary):
        st.caption("Kartu prediksi sementara tidak tersedia; "
                   "upload, Pending, dan settlement tetap dapat dipakai.")
try:
    from ui.league_editor import render_league_editor
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('ui.league_editor', _exc, critical=False)
    render_league_editor = _render_local_unavailable
try:
    from services.live_bet import calculate_live_recommendation
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.live_bet', _exc, critical=False)
    calculate_live_recommendation = _unavailable_local('services.live_bet.calculate_live_recommendation')
try:
    from services.odds_handler import process_combined_odds
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.odds_handler', _exc, critical=True)
    process_combined_odds = _unavailable_local('services.odds_handler.process_combined_odds')
try:
    from services.decision_engine import evaluate_ou_decision, compute_1x2_hybrid_and_ev
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.decision_engine', _exc, critical=True)
    evaluate_ou_decision = _unavailable_local('services.decision_engine.evaluate_ou_decision')
    compute_1x2_hybrid_and_ev = _unavailable_local('services.decision_engine.compute_1x2_hybrid_and_ev')
try:
    from services.league_profile import (
        get_league_profile,
        attach_league_profile,
        update_league_profile,
        add_new_league,
    )
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.league_profile', _exc, critical=True)
    get_league_profile = _unavailable_local('services.league_profile.get_league_profile')
    attach_league_profile = _unavailable_local('services.league_profile.attach_league_profile')
    update_league_profile = _unavailable_local('services.league_profile.update_league_profile')
    add_new_league = _unavailable_local('services.league_profile.add_new_league')
# Auto-refresh statistik liga dari makeyourstats saat upload match.
try:
    from services.league_stats_fetcher import refresh_league_profile, refresh_all_league_profiles, league_display_name, round_source_label
except Exception as _exc:  # redeploy sebagian: modul lama belum punya fungsi baru
    _record_local_import_error('services.league_stats_fetcher', _exc)
    try:
        from services.league_stats_fetcher import refresh_league_profile
    except Exception as _exc:
        _record_local_import_error('services.league_stats_fetcher', _exc)
        refresh_league_profile = None
    refresh_all_league_profiles = None

    def league_display_name(code, fallback=None, sources=None):
        return (fallback or f"liga {code}").strip()

    def round_source_label(source):
        return str(source or "").strip() or "sumber tidak tercatat"
try:
    from services.pending_service import PendingService
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.pending_service', _exc, critical=True)
    PendingService = _UnavailableLocal('services.pending_service.PendingService')
try:
    from services.bulk_settlement import (
        build_bulk_template, plan_bulk_settlement)
except Exception as _exc:  # redeploy sebagian: bulk belum tersedia
    _record_local_import_error('services.bulk_settlement', _exc)
    build_bulk_template = None
    plan_bulk_settlement = None
try:
    from services.score_correction import (
        correct_settled_score, closing_defaults, format_correction_success)
except Exception as _exc:  # redeploy sebagian: fitur koreksi belum tersedia
    _record_local_import_error('services.score_correction', _exc)
    correct_settled_score = None
    closing_defaults = None
    format_correction_success = None
try:
    from services.league_alias import (
        canonical_league_code, canonical_league_name,
        dedupe_league_profile, league_code_mask, league_row_key,
        preferred_league_row)
except Exception as _exc:  # redeploy sebagian: alias belum tersedia
    _record_local_import_error('services.league_alias', _exc)
    canonical_league_code = lambda value, default=None: (
        default if value is None else value)
    canonical_league_name = lambda code=None, name=None: name
    dedupe_league_profile = lambda df: df
    league_code_mask = lambda df, code: df['league_code'] == code
    league_row_key = lambda row: str(row.get('league_name') or '')
    preferred_league_row = lambda df, code: (None, None)
try:
    from services.threshold_service import ThresholdService
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.threshold_service', _exc, critical=True)
    ThresholdService = _UnavailableLocal('services.threshold_service.ThresholdService')
try:
    from services.coherence_filter import evaluate_coherence
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.coherence_filter', _exc, critical=True)
    evaluate_coherence = _unavailable_local('services.coherence_filter.evaluate_coherence')
try:
    from services.ah_decision import decide_ah, settle_ah, display_ah_line
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.ah_decision', _exc, critical=True)
    decide_ah = _unavailable_local('services.ah_decision.decide_ah')
    settle_ah = _unavailable_local('services.ah_decision.settle_ah')
    display_ah_line = _unavailable_local('services.ah_decision.display_ah_line')
try:
    from services.segment_confidence import (
        add_result,
        format_wpl,
        ou_outcome_score,
        renormalize_selected_probabilities,
        segment_rate,
        shadow_confidence,
        status_outcome_score,
        weighted_score_probabilities,
    )
except Exception as _exc:  # redeploy sebagian
    _record_local_import_error('services.segment_confidence', _exc)
    add_result = None
    format_wpl = None
    ou_outcome_score = None
    renormalize_selected_probabilities = None
    segment_rate = None
    shadow_confidence = None
    status_outcome_score = None
    weighted_score_probabilities = None
try:
    from services.shadow_predictor import compute_shadow_prediction
except Exception as _exc:  # KeyError redeploy sebagian, dll.
    _record_local_import_error('services.shadow_predictor', _exc, critical=False)
    compute_shadow_prediction = _unavailable_local('services.shadow_predictor.compute_shadow_prediction')
try:
    from services.provenance import (
        CLOSING_COLUMNS,
        PROVENANCE_COLUMNS,
        build_ou_closing_provenance,
        build_prediction_provenance,
    )
except Exception as _exc:  # redeploy sebagian
    _record_local_import_error('services.provenance', _exc)
    CLOSING_COLUMNS = []
    PROVENANCE_COLUMNS = []
    build_ou_closing_provenance = None
    build_prediction_provenance = None
try:
    from services.provenance import validate_stats_provenance
except Exception as _exc:  # modul lama saat redeploy sebagian
    _record_local_import_error(
        'services.provenance.validate_stats_provenance', _exc)
    validate_stats_provenance = None
try:
    from services.market_anchor_shadow import (
        MARKET_ANCHOR_COLUMNS,
        compute_market_anchor_shadow,
        evaluate_market_anchor_shadow,
    )
except Exception as _exc:  # redeploy sebagian: shadow market_anchor belum tersedia
    _record_local_import_error('services.market_anchor_shadow', _exc)
    MARKET_ANCHOR_COLUMNS = []
    compute_market_anchor_shadow = None
    evaluate_market_anchor_shadow = None
try:
    from services.confidence_calibration_shadow import (
        CONFIDENCE_CALIBRATION_COLUMNS,
        compute_confidence_calibration_shadow,
        evaluate_confidence_calibration_shadow,
    )
except Exception as _exc:  # redeploy sebagian: kalibrasi confidence belum tersedia
    _record_local_import_error('services.confidence_calibration_shadow', _exc)
    CONFIDENCE_CALIBRATION_COLUMNS = []
    compute_confidence_calibration_shadow = None
    evaluate_confidence_calibration_shadow = None
try:
    from services.confidence_rd import (
        CONFIDENCE_FILTER_OPTIONS,
        CONFIDENCE_RD_COLUMNS,
        apply_confidence_rd_to_row,
        apply_confidence_rd_to_summary,
        bin_proof,
        confidence_badge_color,
        confidence_display_range,
        confidence_display_text,
        confidence_filter_mask,
        confidence_label,
        is_confidence_rd,
        main_confidence,
    )
except Exception as _exc:  # redeploy sebagian: confidence R&D belum tersedia
    _record_local_import_error('services.confidence_rd', _exc)
    CONFIDENCE_FILTER_OPTIONS = ["ALL"]
    CONFIDENCE_RD_COLUMNS = [
        "confidence_rd_version", "confidence_rd_source",
        "confidence_rd_snapshot_at", "confidence_ou_rd",
        "confidence_ah_rd", "confidence_ah"]
    apply_confidence_rd_to_row = None
    apply_confidence_rd_to_summary = None
    bin_proof = None
    confidence_badge_color = None
    confidence_display_range = lambda value: None
    confidence_display_text = lambda row, market: None
    confidence_filter_mask = None
    confidence_label = None
    is_confidence_rd = lambda row: False
    main_confidence = lambda row, market: None
try:
    from services.opposite_ah_shadow import (
        OPPOSITE_AH_COLUMNS,
        compute_opposite_ah_shadow,
        evaluate_opposite_ah_shadow,
        format_opposite_ah_text,
    )
except Exception as _exc:  # redeploy sebagian: opposite AH shadow belum tersedia
    _record_local_import_error('services.opposite_ah_shadow', _exc)
    OPPOSITE_AH_COLUMNS = []
    compute_opposite_ah_shadow = None
    evaluate_opposite_ah_shadow = None
    format_opposite_ah_text = None
try:
    from services.shadow_governance import (
        GOVERNANCE_COLUMNS, SCHEMA_MIGRATION_DESIGN, SHADOW_REGISTRY,
        TOTAL_HYPOTHESES, apply_paper_ah_to_summary,
        apply_paper_ou_to_summary, clv_adjusted,
        compute_shrunk_decision_shadow, evaluate_paper_ah,
        evaluate_paper_ou, evaluate_shrunk_decision_shadow,
        is_paper_ah, is_paper_ou, utc_fields,
    )
except Exception as _exc:  # redeploy sebagian: tata kelola belum tersedia
    _record_local_import_error('services.shadow_governance', _exc)
    GOVERNANCE_COLUMNS = []
    SCHEMA_MIGRATION_DESIGN = {}
    SHADOW_REGISTRY = []
    TOTAL_HYPOTHESES = 0
    apply_paper_ah_to_summary = None
    apply_paper_ou_to_summary = None
    clv_adjusted = None
    compute_shrunk_decision_shadow = None
    evaluate_paper_ah = None
    evaluate_paper_ou = None
    evaluate_shrunk_decision_shadow = None
    is_paper_ah = lambda row: False
    is_paper_ou = lambda row: False
    utc_fields = None
try:
    from services.shadow_governance import (
        paper_ah_hypothetical_stake, paper_ou_hypothetical_stake,
    )
except Exception:  # modul lama saat redeploy sebagian: fallback lama
    paper_ah_hypothetical_stake = lambda row: 0.0
    paper_ou_hypothetical_stake = lambda row: 0.0


# --- Validator/hipotesis primer: helper lokal entrypoint (2026-12-17) ---
# Produksi sesudah push validator masih menampilkan registri 47,
# anchor80 "eksploratori", dan p primer/excluded None: app.py baru
# jalan dengan services.shadow_governance +
# services.xgb_shrink_anchor_shadow lama tertahan partial redeploy
# (registri lama belum memuat home1240_biv_c05 dan belum punya
# role/multiplicity; evaluator lama belum mengembalikan
# primary_p_one_sided/excluded_provenance_n sehingga .get -> None).
# Helper di app.py ini menang atas modul lama: registri dinormalisasi
# lengkap 48 + peran primer, dan p primer/excluded dihitung ulang
# dari baris tersimpan. Keputusan/threshold/stake Paper Rp0 dan
# gerbang n>=1300 + ROI + CLV tidak berubah.
_PRIMARY_SHADOW_LOCAL = "xgb_shrink_anchor80"
_REGISTRY_FALLBACK_LOCAL = [
    # (shadow, freeze_date, primary_metric, secondary_gates,
    #  min_sample, hypotheses)
    ("market_anchor", "2026-12-09",
     "paired_fractional_brier_diff_vs_market",
     "ROI flat + CLV disesuaikan garis", "400 OU / 700 AH settle", 5),
    ("confidence_rd", "2026-12-12",
     "paired_fractional_brier_diff_vs_market",
     "ROI flat + CLV disesuaikan garis", "400 OU / 700 AH settle", 2),
    ("opposite_ah", "2026-12-13",
     "paired_fractional_brier_diff_vs_market",
     "ROI flat + CLV disesuaikan garis", "700 AH settle", 2),
    ("pure_fair_odds_a_b", "2026-12-13",
     "paired_fractional_brier_diff_vs_market",
     "ROI flat + CLV disesuaikan garis", "400 OU / 700 AH settle", 8),
    ("ou_ev_threshold_forward", "2026-12-13",
     "paired_fractional_brier_diff_vs_market",
     "ROI flat + CLV disesuaikan garis", "400 OU settle", 10),
    ("conf_segment_forward", "2026-12-13",
     "paired_fractional_brier_diff_vs_market",
     "ROI flat + CLV disesuaikan garis", "400 OU / 700 AH settle", 6),
    ("ou_parlay_3_4_5", "2026-12-14",
     "paired_fractional_brier_diff_vs_market",
     "ROI flat + CLV disesuaikan garis",
     "200 parlay per ukuran settle", 3),
    ("shrunk_decision_80_20", "2026-12-14",
     "paired_fractional_brier_diff_vs_market",
     "ROI flat + CLV disesuaikan garis", "400 OU / 700 AH settle", 2),
    ("ou_line_up_v1", "2026-12-14",
     "paired_fractional_brier_diff_vs_market",
     "ROI flat + CLV disesuaikan garis",
     "200 kandidat settle lintas >=4 pekan", 1),
    ("ah_v3_residual_paper", "2026-12-14",
     "paired_fractional_brier_diff_vs_market",
     "ROI flat + CLV disesuaikan garis", "700 paper AH settle", 1),
    ("other_3_5_under", "2026-12-15",
     "ROI flat UNDER stratum Other 3-<5 CI90 cluster liga",
     "Brier model vs pasar + CLV disesuaikan garis",
     "200 kandidat settle (lihat pertama 100)", 1),
    ("xgb_shrink_anchor80", "2026-12-15",
     "paired_fractional_brier_diff_vs_market",
     "ROI flat + CLV disesuaikan garis; panel e-process pemantauan primer e>=20 alpha 0,05 batch frac_quarter_v2 (bukan gerbang promosi)",
     "1300 complete prospektif OU settle", 1),
    ("anchor_reverse_line_weight", "2026-12-16",
     "paired_fractional_brier_diff_vs_market",
     "ROI flat + CLV disesuaikan garis",
     "1300 complete prospektif OU settle", 1),
    ("dc_xg_anchor80", "2026-12-16",
     "paired_fractional_brier_diff_vs_market",
     "ROI flat + CLV disesuaikan garis",
     "1300 complete prospektif OU settle", 1),
    ("line_shopping_best_price", "2026-12-16",
     "gain harga terbaik vs Bet365 + CLV harga terbaik",
     "coverage complete snapshot pra-kickoff",
     "1300 complete prospektif snapshot", 1),
    ("home_factor_1240", "2026-12-16",
     "selisih logloss CS shadow-baseline berpasangan",
     "selisih Brier CS + Brier AH vs baseline",
     "1300 complete prospektif settle", 1),
    ("shin_1x2_fair", "2026-12-17",
     "selisih Brier 1X2 Shin-proporsional berpasangan",
     "selisih logloss 1X2 Shin-proporsional",
     "1300 complete prospektif settle", 1),
    ("home1240_biv_c05", "2026-12-17",
     "selisih logloss CS shadow-baseline berpasangan",
     "selisih Brier CS + Brier AH + Brier OU vs baseline",
     "1300 complete prospektif settle", 1),
    ("ou_ht_sharp_fair", "2026-12-20",
     "Brier fair sharp OU HT garis utama + Over 0,5 HT",
     "coverage complete snapshot pra-kickoff",
     "1300 complete prospektif settle", 1),
    ("btts_sharp_model", "2026-12-20",
     "selisih Brier BTTS model-fair sharp berpasangan",
     "ROI flat hipotetis EV>2% + CLV closing sharp",
     "1300 complete prospektif settle", 1),
]


def _normalize_shadow_registry_local(registry):
    """Registri lengkap 50 + peran primer, menang modul lama."""
    rows, seen = [], set()
    for raw in (registry or []):
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("shadow") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        rows.append(dict(raw))
    for (name, freeze, metric, gates, sample, hyp) in \
            _REGISTRY_FALLBACK_LOCAL:
        if name not in seen:
            rows.append({
                "shadow": name, "freeze_date": freeze,
                "primary_metric": metric, "secondary_gates": gates,
                "min_sample": sample, "hypotheses": hyp})
            seen.add(name)
    # Urutan kanonis fallback; shadow asing (bila ada) di belakang.
    order = {r[0]: i for i, r in enumerate(_REGISTRY_FALLBACK_LOCAL)}
    rows.sort(key=lambda r: order.get(r["shadow"], len(order)))
    total = 0
    for row in rows:
        try:
            total += int(row.get("hypotheses") or 0)
        except (TypeError, ValueError):
            pass
    for row in rows:
        row["holm_alpha_family"] = 0.05 / total if total else None
        if row["shadow"] == _PRIMARY_SHADOW_LOCAL:
            row.update({
                "role": "primer", "alpha": 0.05,
                "test": "satu sisi Brier OU blend-pasar < 0",
                "multiplicity": "primer alpha 0,05 satu sisi"})
        else:
            row.update({
                "role": "eksploratori", "alpha": None,
                "test": "eksploratori",
                "multiplicity": "FDR Benjamini-Hochberg q=0,05"})
    return rows, total


SHADOW_REGISTRY, TOTAL_HYPOTHESES = _normalize_shadow_registry_local(
    SHADOW_REGISTRY)


def _anchor80_primary_provenance_local(*frames):
    """p primer satu sisi + excluded provenance dari baris xsa_*.

    Menang evaluator lama yang belum mengembalikan kedua kunci itu.
    Definisi sama evaluator baru: snapshot complete, kickoff >
    trained_through meta XGB beku (2026-12-14T20:15:00Z) dan
    snapshot < kickoff; p dari selisih Brier berpasangan settle.
    Selalu angka: excluded int, p float (n<2 -> 1,0 konservatif,
    sd=0 -> 0/0,5/1 menurut tanda rata-rata), tidak pernah None.
    """
    import math as _math
    import statistics as _statistics
    trained = datetime(2026, 12, 14, 20, 15, tzinfo=timezone.utc)
    wib = timezone(timedelta(hours=7))

    def _txt(v):
        if v is None:
            return None
        t = str(v).strip()
        return t if t and t.lower() not in ("nan", "none", "nat") \
            else None

    def _num(v):
        try:
            out = float(v)
        except (TypeError, ValueError):
            return None
        return out if _math.isfinite(out) else None

    def _time(v):
        t = _txt(v)
        if t is None:
            return None
        try:
            parsed = datetime.fromisoformat(t.replace("Z", "+00:00"))
        except ValueError:
            parsed = None
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
                        "%Y-%m-%d"):
                try:
                    parsed = datetime.strptime(t, fmt)
                    break
                except ValueError:
                    continue
            if parsed is None:
                return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=wib)
        return parsed.astimezone(timezone.utc)

    def _frac(total, line):
        def one(bound):
            return 1.0 if total > bound else \
                0.5 if total == bound else 0.0
        frac = line - _math.floor(line)
        if abs(frac - 0.25) < 1e-9 or abs(frac - 0.75) < 1e-9:
            return (one(line - 0.25) + one(line + 0.25)) / 2
        return one(line)

    records = {}
    for frame in frames:
        if frame is None or getattr(frame, "empty", True) \
                or "xsa_version" not in getattr(frame, "columns", []):
            continue
        try:
            iterator = frame.iterrows()
        except Exception:
            continue
        for _idx, raw in iterator:
            try:
                row = raw.to_dict()
            except Exception:
                continue
            if _txt(row.get("xsa_version")) != \
                    "xgb-shrink-anchor80-shadow-v1-20261215":
                continue
            uid = _txt(row.get("match_uid")) or "|".join(
                str(row.get(k)) for k in
                ("home_team", "away_team", "xsa_kickoff_utc"))
            records[uid] = row
    excluded, diffs = 0, []
    for row in records.values():
        if _txt(row.get("xsa_status")) != "complete":
            continue
        kick = _time(row.get("xsa_kickoff_utc")
                     or row.get("kickoff_time"))
        snap = _time(row.get("xsa_snapshot_at_utc")
                     or row.get("prediction_time_utc")
                     or row.get("prediction_time"))
        if _txt(row.get("model_provenance_status")) == "invalid" \
                or kick is None or snap is None \
                or not (kick > trained and snap < kick):
            excluded += 1
            continue
        home, away = _num(row.get("home_goals")), \
            _num(row.get("away_goals"))
        line = _num(row.get("xsa_line"))
        p_blend = _num(row.get("xsa_p_blend_over"))
        p_market = _num(row.get("xsa_p_market_over"))
        if None in (home, away, line, p_blend, p_market):
            continue
        y = _frac(int(home) + int(away), line)
        diffs.append((p_blend - y) ** 2 - (p_market - y) ** 2)
    if len(diffs) < 2:
        p_value = 1.0
    else:
        mean = sum(diffs) / len(diffs)
        sd = _statistics.stdev(diffs)
        if sd <= 0:
            p_value = 0.0 if mean < 0 else 0.5 if mean == 0 else 1.0
        else:
            se = sd / _math.sqrt(len(diffs))
            p_value = 0.5 * (1 + _math.erf(
                mean / se / _math.sqrt(2)))
    return {"valid_settled_n": int(len(diffs)),
            "primary_alpha": 0.05,
            "primary_p_one_sided": float(p_value),
            "excluded_provenance_n": int(excluded),
            "trained_through_utc": "2026-12-14T20:15:00Z"}


# --- Paper OU/AH tampilan: helper lokal entrypoint (2026-12-17) ---
# Fix 259dbde tidak tampil di History karena modul shadow_governance
# lama tertahan partial redeploy: helper baru tidak ada sehingga
# fallback 0 membuat TARUHAN tampil "Paper OU NO BET / Stake: -",
# dan is_paper_* lama menolak pandas Series serta flag 1.0.
# Helper di app.py ini tidak bergantung versi modul; keputusan,
# threshold, stake nyata Rp0, dan data tersimpan tidak berubah.
def _paper_flag(row, key):
    if not hasattr(row, "get"):
        return False
    value = row.get(key)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value == value and value != 0)
    return str(value or "").strip().lower() in (
        "true", "1", "1.0", "yes", "ya")


def _paper_num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def _paper_ou_side(row):
    if not hasattr(row, "get"):
        return None
    rec = str(row.get("recommendation") or "").strip().upper()
    if rec in ("TARUHAN OVER", "OVER"):
        return "OVER"
    if rec in ("TARUHAN UNDER", "UNDER"):
        return "UNDER"
    return None


def _is_paper_ou_local(row):
    return _paper_flag(row, "ou_paper_mode")


def _is_paper_ah_local(row):
    return _paper_flag(row, "ah_paper_mode")


def _paper_ou_hypo_local(row):
    if not hasattr(row, "get"):
        return 0.0
    stake = _paper_num(row.get("ou_paper_stake_hypothetical")) or 0.0
    if stake > 0:
        return stake
    # Baris lama rusak: TARUHAN tersimpan hipotetis 0 -> flat 100rb.
    return 100000.0 if _paper_ou_side(row) else 0.0


def _paper_ah_hypo_local(row):
    if not hasattr(row, "get"):
        return 0.0
    stake = _paper_num(row.get("ah_paper_stake_hypothetical")) or 0.0
    if stake > 0:
        return stake
    pred = str(row.get("prediction_ah") or "").strip().upper()
    would_be = _paper_num(row.get("ah_stake_would_be")) or 0.0
    return 100000.0 if pred in ("HOME", "AWAY") and would_be > 0 else 0.0


def _paper_ou_profit_local(row, stake):
    """Profit paper OU flat, garis kuarter exact; None bila tak cukup."""
    side = _paper_ou_side(row)
    home = _paper_num(row.get("home_goals"))
    away = _paper_num(row.get("away_goals"))
    line = _paper_num(row.get("ou_model_line"))
    if line is None:
        line = _paper_num(row.get("current_ou"))
    odds = _paper_num(row.get("ou_selected_odds"))
    if odds is None and side:
        odds = _paper_num(row.get(
            "current_over_odds" if side == "OVER"
            else "current_under_odds"))
    if side is None or None in (home, away, line, odds) or odds <= 1:
        return None
    total = home + away
    frac = round((line % 1) * 4) / 4
    if frac in (0.25, 0.75):
        lines = [(line - 0.25, 0.5), (line + 0.25, 0.5)]
    else:
        lines = [(line, 1.0)]
    profit = 0.0
    for sub_line, weight in lines:
        won = total > sub_line if side == "OVER" else total < sub_line
        if total == sub_line:
            continue
        profit += (stake * weight * (odds - 1) if won
                   else -stake * weight)
    return profit


def _baseline_uids_local():
    """UID baseline 109 backtest; terpisah dari Paper dataset seragam."""
    try:
        with open(Path(__file__).resolve().parent / "baseline_109.json",
                  encoding="utf-8") as fh:
            return {str(u) for u in json.load(fh).get("match_uids", [])}
    except Exception:
        return set()


def _evaluate_paper_ou_local(history_df, pending_df=None):
    """Ringkasan ROI Paper OU History, bebas versi modul evaluator.

    Baseline 109 backtest dikecualikan: sejak konversi 22 Des 2026
    baris baseline di history berlabel Paper retroaktif, tetapi
    baseline ditampilkan terpisah dan tidak masuk Paper seragam.
    """
    _base_uids = _baseline_uids_local()
    seen = {}
    for df in (pending_df, history_df):
        if df is None:
            continue
        try:
            records = df.to_dict("records")
        except Exception:
            continue
        for row in records:
            if _is_paper_ou_local(row):
                key = str(row.get("match_uid") or id(row))
                if key in _base_uids:
                    continue
                seen[key] = row
    pending = settled = bets = 0
    profit = modal = 0.0
    for row in seen.values():
        if (_paper_num(row.get("home_goals")) is None
                or _paper_num(row.get("away_goals")) is None):
            pending += 1
            continue
        settled += 1
        stake = _paper_ou_hypo_local(row)
        if stake <= 0 or _paper_ou_side(row) is None:
            continue
        paper_profit = _paper_ou_profit_local(row, stake)
        if paper_profit is None:
            continue
        bets += 1
        modal += stake
        profit += paper_profit
    return {
        "pending_n": pending, "settled_n": settled,
        "paper_bets": bets, "modal_hypothetical": modal,
        "profit_paper": profit,
        "roi_paper": profit / modal if modal else None,
        "profit_real": 0.0,
    }


# Entrypoint menang atas modul lama untuk semua permukaan tampilan.
is_paper_ou = _is_paper_ou_local
is_paper_ah = _is_paper_ah_local
paper_ou_hypothetical_stake = _paper_ou_hypo_local
paper_ah_hypothetical_stake = _paper_ah_hypo_local
try:
    from services.ah_v3_shadow import (
        AH_V3_COLUMNS,
        compute_ah_v3_shadow,
        evaluate_ah_v3_shadow,
    )
except Exception as _exc:  # redeploy sebagian: AH V3 shadow belum tersedia
    _record_local_import_error('services.ah_v3_shadow', _exc)
    AH_V3_COLUMNS = []
    compute_ah_v3_shadow = None
    evaluate_ah_v3_shadow = None
try:
    from services.pure_fair_odds_shadow import (
        PURE_FAIR_ODDS_COLUMNS,
        compute_pure_fair_odds_shadow,
        evaluate_pure_fair_odds_shadow,
    )
except Exception as _exc:  # redeploy sebagian: fair odds murni belum tersedia
    _record_local_import_error('services.pure_fair_odds_shadow', _exc)
    PURE_FAIR_ODDS_COLUMNS = []
    compute_pure_fair_odds_shadow = None
    evaluate_pure_fair_odds_shadow = None
try:
    from services.ou_ev_threshold_forward import (
        OU_EV_FORWARD_COLUMNS,
        compute_ou_ev_threshold_forward,
        evaluate_ou_ev_threshold_forward,
    )
except Exception as _exc:  # redeploy sebagian: forward test EV OU belum tersedia
    _record_local_import_error('services.ou_ev_threshold_forward', _exc)
    OU_EV_FORWARD_COLUMNS = []
    compute_ou_ev_threshold_forward = None
    evaluate_ou_ev_threshold_forward = None
try:
    from services.ou_line_up_shadow import (
        OU_LINE_UP_COLUMNS,
        compute_ou_line_up_shadow,
        evaluate_ou_line_up_shadow,
    )
except Exception as _exc:  # redeploy sebagian/modul rusak: shadow belum tersedia
    _record_local_import_error('services.ou_line_up_shadow', _exc)
    OU_LINE_UP_COLUMNS = []
    compute_ou_line_up_shadow = None
    evaluate_ou_line_up_shadow = None
try:
    from services.other_shadow import (
        OTHER_SHADOW_COLUMNS,
        compute_other_shadow,
        evaluate_other_shadow,
    )
except Exception as _exc:  # redeploy sebagian/modul rusak: shadow belum tersedia
    _record_local_import_error('services.other_shadow', _exc)
    OTHER_SHADOW_COLUMNS = []
    compute_other_shadow = None
    evaluate_other_shadow = None
try:
    from services.xgb_shrink_anchor_shadow import (
        XGB_SHRINK_ANCHOR_COLUMNS,
        compute_xgb_shrink_anchor_shadow,
        evaluate_xgb_shrink_anchor_shadow,
    )
except Exception as _exc:  # redeploy sebagian/modul rusak: shadow belum tersedia
    _record_local_import_error('services.xgb_shrink_anchor_shadow', _exc)
    XGB_SHRINK_ANCHOR_COLUMNS = []
    compute_xgb_shrink_anchor_shadow = None
    evaluate_xgb_shrink_anchor_shadow = None
try:
    from services.eprocess_panel import (
        EPROCESS_COLUMNS,
        compute_eprocess_snapshot,
        evaluate_eprocess_panel,
    )
except Exception as _exc:  # redeploy sebagian/modul rusak: panel belum tersedia
    _record_local_import_error('services.eprocess_panel', _exc)
    EPROCESS_COLUMNS = []
    compute_eprocess_snapshot = None
    evaluate_eprocess_panel = None
try:
    from services.anchor_variants_shadow import (
        ANCHOR_VARIANTS_COLUMNS,
        compute_anchor_variants_shadow,
        evaluate_anchor_reverse_shadow,
        evaluate_dc_anchor_shadow,
        evaluate_line_shopping,
    )
except Exception as _exc:  # redeploy sebagian/modul rusak: shadow belum tersedia
    _record_local_import_error('services.anchor_variants_shadow', _exc)
    ANCHOR_VARIANTS_COLUMNS = []
    compute_anchor_variants_shadow = None
    evaluate_anchor_reverse_shadow = None
    evaluate_dc_anchor_shadow = None
    evaluate_line_shopping = None
try:
    from services.home_factor_shadow import (
        HOME_FACTOR_COLUMNS,
        compute_home_factor_shadow,
        evaluate_home_factor_shadow,
    )
except Exception as _exc:  # redeploy sebagian/modul rusak: shadow belum tersedia
    _record_local_import_error('services.home_factor_shadow', _exc)
    HOME_FACTOR_COLUMNS = []
    compute_home_factor_shadow = None
    evaluate_home_factor_shadow = None
try:
    from services.shin_1x2_shadow import (
        SHIN_1X2_COLUMNS,
        compute_shin_1x2_shadow,
        evaluate_shin_1x2_shadow,
    )
except Exception as _exc:  # redeploy sebagian/modul rusak: shadow belum tersedia
    _record_local_import_error('services.shin_1x2_shadow', _exc)
    SHIN_1X2_COLUMNS = []
    compute_shin_1x2_shadow = None
    evaluate_shin_1x2_shadow = None
try:
    from services.ht_btts_shadow import (
        HT_BTTS_COLUMNS,
        compute_ht_btts_shadow,
        evaluate_ht_btts_shadow,
    )
except Exception as _exc:  # redeploy sebagian/modul rusak: shadow belum tersedia
    _record_local_import_error('services.ht_btts_shadow', _exc)
    HT_BTTS_COLUMNS = []
    compute_ht_btts_shadow = None
    evaluate_ht_btts_shadow = None
try:
    from services.bivariate_poisson_shadow import (
        BIVARIATE_POISSON_COLUMNS,
        compute_bivariate_poisson_shadow,
        evaluate_bivariate_poisson_shadow,
    )
except Exception as _exc:  # redeploy sebagian/modul rusak: shadow belum tersedia
    _record_local_import_error(
        'services.bivariate_poisson_shadow', _exc)
    BIVARIATE_POISSON_COLUMNS = []
    compute_bivariate_poisson_shadow = None
    evaluate_bivariate_poisson_shadow = None
try:
    from services.model_provenance import (
        MODEL_PROVENANCE_COLUMNS, build_model_meta,
        load_model_provenance, retrain_blocked,
        stamp_prediction_provenance, write_model_meta,
    )
except Exception as _exc:  # redeploy sebagian: validator belum tersedia
    _record_local_import_error('services.model_provenance', _exc)
    MODEL_PROVENANCE_COLUMNS = [
        "model_sha256", "model_trained_through_utc", "model_n_train",
        "model_provenance_status", "model_provenance_version"]
    build_model_meta = None
    load_model_provenance = None
    retrain_blocked = lambda provenance: False
    stamp_prediction_provenance = None
    write_model_meta = None
try:
    from services.model_provenance import (
        build_model_meta_from_bytes, validate_model_meta,
    )
except Exception:  # modul lama partial redeploy: jalur lokal lama
    build_model_meta_from_bytes = None
    validate_model_meta = None
try:
    from services.conf_segment_forward import (
        evaluate_conf_segment_forward,
    )
except Exception as _exc:  # redeploy sebagian/modul rusak: evaluator belum tersedia
    _record_local_import_error('services.conf_segment_forward', _exc)
    evaluate_conf_segment_forward = None
try:
    from services.ou_parlay_shadow import (
        OU_PARLAY_COLUMNS,
        compute_ou_parlay_shadow,
        evaluate_ou_parlay_shadow,
    )
except Exception as _exc:  # redeploy sebagian/modul rusak: shadow belum tersedia
    _record_local_import_error('services.ou_parlay_shadow', _exc)
    OU_PARLAY_COLUMNS = []
    compute_ou_parlay_shadow = None
    evaluate_ou_parlay_shadow = None
try:
    from services.snapshot_horizon import render_snapshot_horizon
except Exception as _exc:  # redeploy sebagian: snapshot horizon belum tersedia
    _record_local_import_error('services.snapshot_horizon', _exc)
    render_snapshot_horizon = None
try:
    from services.excel_table import (
        EXCEL_TABLE_COLUMNS,
        build_excel_table_with_metadata,
        style_excel_table,
    )
except Exception as _exc:  # redeploy sebagian: tabel Excel belum tersedia
    _record_local_import_error('services.excel_table', _exc)
    EXCEL_TABLE_COLUMNS = []
    build_excel_table_with_metadata = None
    style_excel_table = None
try:
    from services.shadow_display import postponed_label, shadow_line
except Exception as _exc:  # redeploy sebagian: baris shadow tidak tampil
    _record_local_import_error('services.shadow_display', _exc)

    def postponed_label(row):
        return None
    def shadow_line(row):
        return None
try:
    from services.outcome_colors import (
        OUTCOME_LEGEND,
        outcome_bg,
        style_outcome_table,
    )
except Exception as _exc:  # redeploy sebagian: warna hasil fallback lokal
    _record_local_import_error('services.outcome_colors', _exc)
    OUTCOME_LEGEND = (
        "Warna hasil (termasuk shadow/Paper stake Rp0): "
        "🟩 FULL WIN/BENAR · 🟢 HALF WIN · 🟨 PUSH · "
        "🟧 HALF LOSE · 🟥 FULL LOSE/SALAH · "
        "belum settle/unknown abu-abu.")

    def outcome_bg(value, default='#334155'):
        _t = str(value or '').strip().upper()
        for _label, _bg in (
                ('HALF WIN', '#65a30d'), ('HALF LOSE', '#f97316'),
                ('FULL WIN', '#16a34a'), ('BENAR', '#16a34a'),
                ('FULL LOSE', '#ef4444'), ('SALAH', '#ef4444'),
                ('PUSH', '#eab308')):
            if _label in _t:
                return _bg
        if _t in ('WIN',):
            return '#16a34a'
        if _t in ('LOSE',):
            return '#ef4444'
        return default

    def style_outcome_table(frame):
        return frame

try:
    from services.loading_optimizations import (
        dataframe_fingerprint,
        excel_default_date_range,
        filter_excel_table,
        paginate,
        session_cached,
    )
except Exception as _exc:  # redeploy sebagian: tanpa optimasi, perilaku lama
    _record_local_import_error('services.loading_optimizations', _exc)
    dataframe_fingerprint = None
    excel_default_date_range = None
    filter_excel_table = None
    paginate = None
    session_cached = None


def _cached_by_data(key, fingerprint_parts, factory):
    """Cache hasil hitung berat di sesi; fingerprint berubah = hitung ulang."""
    if session_cached is None or dataframe_fingerprint is None:
        return factory()
    fingerprint = tuple(
        dataframe_fingerprint(df, columns)
        for df, columns in fingerprint_parts)
    return session_cached(st.session_state, key, fingerprint, factory)


def evaluate_ou_decision_compat(func, prob_over, ev_over, ev_under,
                                ev_th_over, ev_th_under,
                                ou_line=None, over_odds=None,
                                under_odds=None):
    """Panggil evaluate_ou_decision tahan redeploy sebagian Streamlit.

    Commit 7ddcb8e menambah kwarg ou_line/over_odds/under_odds ke
    services.decision_engine. Bila app.py baru ter-deploy sebelum modul
    itu (atau modul lama masih ter-cache), panggilan baru melempar
    TypeError: got an unexpected keyword argument 'ou_line' dan upload
    gagal sebelum kartu prediksi. Di sini signature diperiksa dulu;
    fungsi lama dipanggil dengan argumen lama persis (keputusan/stake
    tidak berubah), lalu field evaluasi NO BET dilengkapi dari input
    yang sama. TypeError tak terduga dari kwarg juga ditangkap sebagai
    pengaman kedua.
    """
    kwargs = {
        'ev_th_over': ev_th_over,
        'ev_th_under': ev_th_under,
        'ou_line': ou_line,
        'over_odds': over_odds,
        'under_odds': under_odds,
    }
    try:
        params = inspect.signature(func).parameters
        supports_new = (
            'ou_line' in params
            or any(p.kind == inspect.Parameter.VAR_KEYWORD
                   for p in params.values()))
    except (TypeError, ValueError):
        supports_new = True
    if supports_new:
        try:
            return func(prob_over, ev_over, ev_under, **kwargs)
        except TypeError as exc:
            if 'unexpected keyword argument' not in str(exc):
                raise
    result = dict(func(
        prob_over, ev_over, ev_under,
        ev_th_over=ev_th_over, ev_th_under=ev_th_under))

    def _num(value):
        try:
            x = float(value)
        except (TypeError, ValueError):
            return None
        return x if x == x else None

    p_over = _num(prob_over)
    ev_o = _num(ev_over)
    ev_u = _num(ev_under)
    line = _num(ou_line)
    o_odds = _num(over_odds)
    u_odds = _num(under_odds)
    direction = str(result.get('ou_pred') or '').strip().upper()
    if direction not in ('OVER', 'UNDER'):
        direction = 'OVER' if (p_over is not None and p_over >= 0.5) else 'UNDER'
    prob_under = 1.0 - p_over if p_over is not None else None
    incomplete = (
        p_over is None or ev_o is None or ev_u is None
        or line is None or o_odds is None or u_odds is None
        or o_odds <= 1.0 or u_odds <= 1.0)
    stake = _num(result.get('stake')) or 0.0
    result.setdefault('ou_model_direction', direction)
    result.setdefault('ou_model_line', line)
    result.setdefault('ou_over_odds', o_odds)
    result.setdefault('ou_under_odds', u_odds)
    result.setdefault(
        'ou_selected_odds', o_odds if direction == 'OVER' else u_odds)
    result.setdefault('ou_ev_over', ev_o)
    result.setdefault('ou_ev_under', ev_u)
    result.setdefault(
        'ou_selected_ev', ev_o if direction == 'OVER' else ev_u)
    result.setdefault('ou_prob_over', p_over)
    result.setdefault('ou_prob_under', prob_under)
    result.setdefault(
        'ou_prob_selected', p_over if direction == 'OVER' else prob_under)
    result.setdefault(
        'ou_no_bet_reason',
        None if stake > 0 else (
            'incomplete_data' if incomplete else 'ev_threshold'))
    result.setdefault('ou_ev_threshold_over', ev_th_over)
    result.setdefault('ou_ev_threshold_under', ev_th_under)
    return result

# ============================================================
# CONFIGURATION (local overrides)
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
# P0-7: EV_THRESHOLD_FILE dihapus — konstanta ini tidak dipakai di mana pun
# (threshold dibaca lewat ThresholdService dari storage). Menyimpannya di sini
# hanya mengundang salinan kedua yang bisa berbeda dari file online.

LEAGUE_ROUND_CONFIG = load_league_round_config()

# ============================================================
# CUSTOM CSS
# ============================================================
def load_css():
    with open(BASE_DIR / "assets" / "style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ============================================================
# CONTRACTS
# ============================================================
class PendingContract:
    CORE_COLUMNS = [
        "match_uid","home_team","away_team","league_name","kickoff_time",
        "prediction","grade","confidence","prediction_id","prediction_time",
        "prediction_status","prediction_version","prediction_source","prediction_notes",
        "home_ht_goals","away_ht_goals","home_goals","away_goals",
        "actual_over","actual_btts","settlement_time",
        "recommendation","stake",
        # P1-3 (CLV): closing odds diisi saat settlement; clv = bet/close - 1
        "close_over_odds","close_under_odds","clv",
        # Coherence: alasan veto (mis. 1X2 bertentangan dengan top-3 CS)
        # agar Pending Manager bisa menampilkan keterangan, bukan hanya NO BET.
        "coherence_reason",
        # Asian Handicap — pasar sisi pengganti 1X2.
        "prediction_ah","stake_ah","ah_line","ah_voor",
        "ev_ah_home","ev_ah_away","ah_home_odds","ah_away_odds",
        # Evaluasi AH NO BET (2026-12-12): sisi model terbaik + garis
        # tampil/internal + odds/EV/probabilitas tetap disimpan walau
        # prediction_ah=NO BET dan stake_ah=0. Baris lama kosong.
        "ah_model_side","ah_display_line","ah_selected_odds",
        "ah_selected_ev","ah_p_home_cover","ah_p_away_cover",
        "ah_p_cover","ah_p_push","ah_p_lose","ah_no_bet_reason",
        "ah_ev_threshold",
        # Evaluasi OU NO BET: arah/garis/odds/EV/probabilitas/alasan.
        "ou_model_direction","ou_model_line","ou_over_odds",
        "ou_under_odds","ou_selected_odds","ou_ev_over","ou_ev_under",
        "ou_selected_ev","ou_prob_over","ou_prob_under",
        "ou_prob_selected","ou_no_bet_reason","ou_ev_threshold_over",
        "ou_ev_threshold_under",
        # Kartu prediksi lengkap (JSON summary) — agar Pending Manager bisa
        # menampilkan kartu yang sama seperti saat upload (tombol Lihat Kartu).
        "summary_json",
        "cs_score_1", "cs_odds_1", "cs_stake_1", "cs_prob_1",
        "cs_score_2", "cs_odds_2", "cs_stake_2", "cs_prob_2",
        "cs_score_3", "cs_odds_3", "cs_stake_3", "cs_prob_3",
        "cs_profit",
        # Snapshot shadow segmen saat match disimpan (W/P/L, conf segmen,
        # probabilitas CS berbobot) — untuk evaluasi prospektif.
        "segment_snapshot_version", "segment_snapshot_at",
        "segment_snapshot_source",
        "ah_segment_key", "ah_segment_w", "ah_segment_p", "ah_segment_l",
        "ah_segment_rate", "ah_segment_model_prob", "ah_conf_segment",
        "ou_segment_key", "ou_segment_w", "ou_segment_p", "ou_segment_l",
        "ou_segment_rate", "ou_segment_model_prob", "ou_conf_segment",
        "cs_segment_ah_rate", "cs_segment_ou_rate", "cs_segment_factor",
        "cs_prob_weighted_1", "cs_prob_weighted_2", "cs_prob_weighted_3",
        "prob_1x2_model_home", "prob_1x2_model_draw", "prob_1x2_model_away",
        "prob_1x2_league_home", "prob_1x2_league_draw", "prob_1x2_league_away",
        "prob_1x2_hybrid_home", "prob_1x2_hybrid_draw", "prob_1x2_hybrid_away",
        "fair_odds_1x2_home", "fair_odds_1x2_draw", "fair_odds_1x2_away",
        "market_odds_1x2_home", "market_odds_1x2_draw", "market_odds_1x2_away",
        "open_odds_1x2_home", "open_odds_1x2_draw", "open_odds_1x2_away",
        "ev_1x2_home", "ev_1x2_draw", "ev_1x2_away",
        "prediction_1x2", "stake_1x2",
        # BTTS
        "recommendation_btts", "stake_btts",
        "market_odds_btts_yes", "market_odds_btts_no",
        "fair_odds_btts_yes", "fair_odds_btts_no",
        "ev_btts_yes", "ev_btts_no",
        "recommendation_btts_raw", "stake_btts_raw",
        "btts_filter_version", "btts_filter_reason", "btts_filtered",
        # BTTS odds (open/current)
        "open_btts_yes", "open_btts_no", "current_btts_yes", "current_btts_no",
        # AH odds
        "open_ah_line", "open_ah_home", "open_ah_away",
        "current_ah_line", "current_ah_home", "current_ah_away",
        # Movements
        "btts_movement_yes", "btts_movement_no",
        "ah_movement_line", "ah_movement_home", "ah_movement_away",
        # PPG features
        "home_ppg_all",
        "away_ppg_all",
        "home_ppg_last5",
        "away_ppg_last5",
        # Shadow prediction (parallel mode)
        "shadow_prob_over",
        "shadow_prob_under",
        "shadow_prob_home",
        "shadow_prob_draw",
        "shadow_prob_away",
        "shadow_prob_btts",
        "shadow_goal_diff_distribution",
        "shadow_goal_diff_exact",
        "shadow_prob_1x2_home",
        "shadow_prob_1x2_draw",
        "shadow_prob_1x2_away",
        "shadow_prob_btts_yes",
        "shadow_prob_btts_no",
        "fusion_weights",
        "fusion_version",
    ] + CONFIDENCE_RD_COLUMNS + MARKET_ANCHOR_COLUMNS \
        + CONFIDENCE_CALIBRATION_COLUMNS \
        + OPPOSITE_AH_COLUMNS + PURE_FAIR_ODDS_COLUMNS \
        + OU_EV_FORWARD_COLUMNS + OU_PARLAY_COLUMNS + OU_LINE_UP_COLUMNS \
        + GOVERNANCE_COLUMNS + AH_V3_COLUMNS \
        + PROVENANCE_COLUMNS + CLOSING_COLUMNS
    @classmethod
    def normalize(cls, df):
        for c in cls.CORE_COLUMNS:
            if c not in df.columns: df[c] = None
        return df

class ScoreValidator:
    @staticmethod
    def validate(row, ht_home, ht_away, ft_home, ft_away):
        errors = []
        if not row.get('match_uid'): errors.append("Match UID kosong")
        if not row.get('prediction'): errors.append("Prediction kosong")
        if ht_home is None or ht_away is None: errors.append("HT Score kosong")
        if ft_home is None or ft_away is None: errors.append("FT Score kosong")
        if (ht_home or 0)+(ht_away or 0) > (ft_home or 0)+(ft_away or 0): errors.append("HT > FT")
        return len(errors)==0, errors

# ============================================================
# COLUMN PRIORITY (untuk kerapian CSV)
# ============================================================
PENDING_PRIORITY_COLUMNS = [
    "match_uid", "home_team", "away_team", "kickoff_time", "league_name",
    "prediction", "recommendation", "prediction_status", "stake",
]

def prioritize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Pindahkan kolom prioritas ke depan CSV."""
    existing = [c for c in PENDING_PRIORITY_COLUMNS if c in df.columns]
    others = [c for c in df.columns if c not in PENDING_PRIORITY_COLUMNS]
    return df[existing + others]

# ============================================================
# PREDICTION ENGINE
# ============================================================
@dataclass
class PredictionResult:
    expected_goal: float
    prob_over: float
    prob_under: float
    prob_over_raw: float
    ev_over: float
    ev_under: float
    kelly_over: float
    kelly_under: float
    prob_btts: Optional[float]
    prob_ht0: Optional[float]
    confidence_ou: float
    confidence_btts: Optional[float]
    confidence_ht0: Optional[float]
    prediction_ou: int
    prediction_btts: int
    prediction_ht0: int
    top3_scores: Optional[List[Tuple[int, int, float]]] = None
    score_probs: Optional[List[Tuple[int, int, float]]] = None
    prob_1x2_model: Optional[Dict[str, float]] = None
    prob_1x2_league: Optional[Dict[str, float]] = None
    prob_1x2_hybrid: Optional[Dict[str, float]] = None
    ev_1x2_home: Optional[float] = None
    ev_1x2_draw: Optional[float] = None
    ev_1x2_away: Optional[float] = None
    prediction_1x2: Optional[str] = None
    stake_1x2: float = 0.0

class Predictor:
    def __init__(self, bundle: dict, league_profile: pd.DataFrame = None):
        self.model_ou = bundle.get('model') or bundle.get('model_ou')
        self.model_btts = bundle.get('model_btts')
        self.btts_calibrator = bundle.get('btts_calibrator')
        self.feature_cols = bundle['feature_cols']
        # P1-2: kalibrator OU. Prioritas: file ou_calibrator.json (koefisien
        # Platt, bisa di-commit sebagai teks) -> objek calibrator di bundle
        # (cara lama, sklearn) -> None (prob mentah). File JSON lebih disukai
        # karena model.pkl biner tidak bisa di-push lewat konektor GitHub.
        self.calibrator = bundle.get('calibrator')
        self._platt_coef = None
        self._platt_intercept = None
        try:
            import json as _json
            _cal_path = BASE_DIR / "ou_calibrator.json"
            if _cal_path.exists():
                _cal = _json.loads(_cal_path.read_text())
                if _cal.get('method') == 'platt':
                    self._platt_coef = float(_cal['coef'])
                    self._platt_intercept = float(_cal['intercept'])
        except Exception:
            self._platt_coef = None
            self._platt_intercept = None
        self.league_profile = league_profile
        self.btts_available = self.model_btts is not None
        self.model_provenance = bundle.get('model_provenance') or {}

    def _calibrate_prob(self, p: float) -> float:
        """Terapkan kalibrator OU ke probabilitas mentah (P1-2)."""
        if self._platt_coef is not None:
            return platt_calibrate(p, self._platt_coef, self._platt_intercept)
        if self.calibrator is not None:
            try:
                return float(np.clip(self.calibrator.predict([[p]])[0], 0, 1))
            except Exception:
                return float(p)
        return float(p)

    def _calibrate_fn(self):
        """Fungsi kalibrasi untuk EV (None bila tidak ada kalibrator)."""
        if self._platt_coef is None and self.calibrator is None:
            return None
        return self._calibrate_prob

    def _get_btts_threshold(self, league_code):
        if self.league_profile is not None and 'btts_threshold' in self.league_profile.columns:
            _idx, row = preferred_league_row(self.league_profile, league_code)
            if row is not None:
                return row['btts_threshold']
        return 0.22

    def predict(self, features_df: pd.DataFrame) -> PredictionResult:
        X = features_df[self.feature_cols].fillna(0)
        lam = max(0.0, self.model_ou.predict(X)[0])
        ou_line = float(features_df['current_ou'].iloc[0])
        over_odds = float(features_df['current_over_odds'].iloc[0])
        under_odds = float(features_df['current_under_odds'].iloc[0])

        try:
            home_xg = float(features_df.get('home_xg', pd.Series([lam/2])).iloc[0])
            away_xg = float(features_df.get('away_xg', pd.Series([lam/2])).iloc[0])
        except:
            home_xg = lam / 2
            away_xg = lam / 2

        total_xg_input = home_xg + away_xg
        if total_xg_input > 0:
            lam_home = lam * (home_xg / total_xg_input)
            lam_away = lam * (away_xg / total_xg_input)
        else:
            lam_home = lam / 2
            lam_away = lam / 2

        rho = -0.1
        max_goals = 7

        prob_over_win = 0.0
        prob_under_win = 0.0
        prob_push = 0.0
        scores = []

        for h in range(0, max_goals+1):
            for a in range(0, max_goals+1):
                prob = poisson.pmf(h, lam_home) * poisson.pmf(a, lam_away)

                if h == 0 and a == 0:
                    prob *= (1 - lam_home * lam_away * rho)
                elif h == 1 and a == 0:
                    prob *= (1 + lam_away * rho)
                elif h == 0 and a == 1:
                    prob *= (1 + lam_home * rho)
                elif h == 1 and a == 1:
                    prob *= (1 - rho)

                scores.append((h, a, prob))

                total_goals = h + a
                if total_goals > ou_line:
                    prob_over_win += prob
                elif total_goals < ou_line:
                    prob_under_win += prob
                else:
                    prob_push += prob

        all_score_probs = [(int(h), int(a), float(p)) for h, a, p in scores]

        # --- 1X2 model probabilities ---
        home_prob_model = sum(p for h, a, p in all_score_probs if h > a)
        draw_prob_model = sum(p for h, a, p in all_score_probs if h == a)
        away_prob_model = sum(p for h, a, p in all_score_probs if h < a)
        total_model = home_prob_model + draw_prob_model + away_prob_model
        if total_model > 0:
            prob_1x2_model = {
                'home': home_prob_model / total_model,
                'draw': draw_prob_model / total_model,
                'away': away_prob_model / total_model
            }
        else:
            prob_1x2_model = {'home': 0.40, 'draw': 0.30, 'away': 0.30}

        # --- 1X2 league probabilities ---
        try:
            home_win_pct = float(features_df.get('home_win_pct', pd.Series([0.40])).iloc[0])
            away_win_pct = float(features_df.get('away_win_pct', pd.Series([0.30])).iloc[0])
            draw_pct = float(features_df.get('draw_pct', pd.Series([0.30])).iloc[0])
        except:
            home_win_pct, away_win_pct, draw_pct = 0.40, 0.30, 0.30
        prob_1x2_league = {'home': home_win_pct, 'draw': draw_pct, 'away': away_win_pct}

        # --- 1X2 hybrid (model * league) ---
        hybrid_home = prob_1x2_model['home'] * prob_1x2_league['home']
        hybrid_draw = prob_1x2_model['draw'] * prob_1x2_league['draw']
        hybrid_away = prob_1x2_model['away'] * prob_1x2_league['away']
        total_hybrid = hybrid_home + hybrid_draw + hybrid_away
        if total_hybrid > 0:
            prob_1x2_hybrid = {
                'home': hybrid_home / total_hybrid,
                'draw': hybrid_draw / total_hybrid,
                'away': hybrid_away / total_hybrid
            }
        else:
            prob_1x2_hybrid = {'home': 0.40, 'draw': 0.30, 'away': 0.30}

        prob_btts = None
        if self.btts_available:
            if self.btts_calibrator:
                prob_btts = self.btts_calibrator.predict_proba(X)[0, 1]
            else:
                prob_btts = self.model_btts.predict_proba(X)[0, 1]
            conf_btts = max(prob_btts, 1 - prob_btts)
            league_code = features_df['league_code'].iloc[0]
            btts_threshold = self._get_btts_threshold(league_code)
            pred_btts = int(prob_btts >= btts_threshold)
        else:
            prob_btts = None
            conf_btts = None
            pred_btts = -1

        # Top-3 CS dari distribusi skor mentah (score_probs) apa adanya.
        # Pembobotan BTTS lama (p * prob_btts / p * (1-prob_btts) tanpa
        # renormalisasi) dihapus 2026-12-16: probabilitas top-3 bukan lagi
        # probabilitas (jumlah distribusi menyusut), skor BTTS terangkat
        # ~1,5x relatif terhadap non-BTTS sehingga 1-1/2-1/1-2 makin
        # mendominasi, dan EV CS kartu Pending ter-understate. Distribusi
        # skor sudah mengandung BTTS tersirat; prob_btts tetap dipakai
        # untuk pasar BTTS saja.
        top3 = sorted(scores, key=lambda x: x[2], reverse=True)[:3]

        prob_raw = prob_over_win
        # P1-2: probabilitas terkalibrasi (Platt dari ou_calibrator.json, atau
        # objek calibrator di bundle). prob_over_raw tetap disimpan terpisah.
        prob_over = self._calibrate_prob(prob_raw)

        total_probs = {}
        for _h, _a, _p in all_score_probs:
            _t = _h + _a
            total_probs[_t] = total_probs.get(_t, 0.0) + _p
        # P1-2: EV dihitung dari probabilitas TERKALIBRASI yang sama (diterapkan
        # pada P(Over) tiap garis split), supaya EV, Kelly, dan pred_ou konsisten
        # dan tidak saling bertentangan. Tanpa kalibrator, sama seperti sebelumnya.
        ev_over, ev_under = ev_ou_from_total_probs(
            total_probs, ou_line, over_odds, under_odds,
            calibrate_fn=self._calibrate_fn(),
        )

        k_over = kelly_from_ev(ev_over, over_odds)
        k_under = kelly_from_ev(ev_under, under_odds)

        pred_ou = int(prob_over >= 0.5)

        return PredictionResult(
            expected_goal=lam,
            prob_over=prob_over,
            prob_under=1 - prob_over,
            prob_over_raw=prob_raw,
            ev_over=ev_over, ev_under=ev_under,
            kelly_over=k_over, kelly_under=k_under,
            prob_btts=prob_btts, prob_ht0=None,
            confidence_ou=max(prob_over, 1 - prob_over),
            confidence_btts=conf_btts, confidence_ht0=None,
            prediction_ou=pred_ou,
            prediction_btts=pred_btts, prediction_ht0=-1,
            top3_scores=[(int(h), int(a), float(p)) for h, a, p in top3],
            score_probs=all_score_probs,
            prob_1x2_model=prob_1x2_model,
            prob_1x2_league=prob_1x2_league,
            prob_1x2_hybrid=prob_1x2_hybrid
        )

# ============================================================
# SESSION MANAGER (AppState terpusat)
# ============================================================
@dataclass
class UploadState:
    uploaded: bool = False
    filename: str = ""
    rows: int = 0
    columns: int = 0
    upload_time: str = ""
    uploaded_data: Optional[pd.DataFrame] = None

@dataclass
class PredictionState:
    processed: bool = False
    status: str = "NOT_PROCESSED"
    prediction_count: int = 0
    prediction_dataframe: Optional[pd.DataFrame] = None
    prediction_result: Optional[dict] = None

@dataclass
class AppState:
    upload: UploadState = field(default_factory=UploadState)
    prediction: PredictionState = field(default_factory=PredictionState)
    live_results: Dict[str, dict] = field(default_factory=dict)
    analysis_needed: bool = False
    debug_trace: List[str] = field(default_factory=list)
    league_profile_cache: Optional[pd.DataFrame] = None
    # Status auto-refresh statistik liga terakhir (dari makeyourstats) —
    # ditampilkan di UI setelah prediksi, bertahan melewati st.rerun.
    league_refresh_status: Optional[dict] = None
    league_refresh_at: Optional[str] = None
    uploaded_file: Optional[object] = None
    uploaded_df: Optional[pd.DataFrame] = None
    uploaded_odds: Optional[dict] = None
    uploaded_odds_1x2: Optional[dict] = None
    uploaded_open_1x2: Optional[dict] = None
    market_odds_btts: Optional[dict] = None
    btts_odds: Optional[dict] = None
    ah_odds: Optional[dict] = None

class SessionManager:
    STATE_KEY = "app_state"
    def __init__(self):
        if self.STATE_KEY not in st.session_state:
            st.session_state[self.STATE_KEY] = AppState()
    @property
    def state(self) -> AppState:
        return st.session_state[self.STATE_KEY]
    def get_upload_state(self): return self.state.upload
    def set_upload_state(self, s): self.state.upload = s
    def get_prediction_state(self): return self.state.prediction
    def set_prediction_state(self, s): self.state.prediction = s
    def get_live_result(self, match_uid): return self.state.live_results.get(match_uid)
    def set_live_result(self, match_uid, result): self.state.live_results[match_uid] = result
    @property
    def analysis_needed(self): return self.state.analysis_needed
    @analysis_needed.setter
    def analysis_needed(self, val): self.state.analysis_needed = val
    @property
    def uploaded_file(self): return self.state.uploaded_file
    @uploaded_file.setter
    def uploaded_file(self, file): self.state.uploaded_file = file
    @property
    def uploaded_df(self): return self.state.uploaded_df
    @uploaded_df.setter
    def uploaded_df(self, df): self.state.uploaded_df = df
    @property
    def uploaded_odds(self) -> Optional[dict]:
        return self.state.uploaded_odds
    @uploaded_odds.setter
    def uploaded_odds(self, odds: Optional[dict]):
        self.state.uploaded_odds = odds
    @property
    def uploaded_odds_1x2(self) -> Optional[dict]:
        return self.state.uploaded_odds_1x2
    @uploaded_odds_1x2.setter
    def uploaded_odds_1x2(self, odds: Optional[dict]):
        self.state.uploaded_odds_1x2 = odds
    @property
    def uploaded_open_1x2(self) -> Optional[dict]:
        return self.state.uploaded_open_1x2
    @uploaded_open_1x2.setter
    def uploaded_open_1x2(self, odds: Optional[dict]):
        self.state.uploaded_open_1x2 = odds
    @property
    def market_odds_btts(self) -> Optional[dict]:
        return self.state.market_odds_btts
    @market_odds_btts.setter
    def market_odds_btts(self, odds: Optional[dict]):
        self.state.market_odds_btts = odds
    @property
    def btts_odds(self) -> Optional[dict]:
        return self.state.btts_odds
    @btts_odds.setter
    def btts_odds(self, odds: Optional[dict]):
        self.state.btts_odds = odds
    @property
    def ah_odds(self) -> Optional[dict]:
        return self.state.ah_odds
    @ah_odds.setter
    def ah_odds(self, odds: Optional[dict]):
        self.state.ah_odds = odds
    def add_debug(self, msg):
        self.state.debug_trace.append(msg)
        if len(self.state.debug_trace) > 500:
            self.state.debug_trace = self.state.debug_trace[-500:]
    def get_debug_trace(self): return self.state.debug_trace
    def invalidate_league_profile_cache(self):
        self.state.league_profile_cache = None
    def reset_upload_and_prediction(self):
        self.set_upload_state(UploadState())
        self.set_prediction_state(PredictionState())
        self.analysis_needed = False
        self.uploaded_file = None
        self.uploaded_df = None
        self.uploaded_odds = None
        self.uploaded_odds_1x2 = None
        self.uploaded_open_1x2 = None
        self.market_odds_btts = None
        self.btts_odds = None
        self.ah_odds = None

# ============================================================
# PAGES
# ============================================================
def serialize_prediction(result: Any) -> dict:
    """Serialize a PredictionResult or its dict payload without reconstructing the dataclass."""
    def get(name, default=None):
        if isinstance(result, dict):
            return result.get(name, default)
        return getattr(result, name, default)

    top3 = get('top3_scores')
    return {
        'expected_goal': get('expected_goal'),
        'prob_over': get('prob_over'),
        'prob_under': get('prob_under'),
        'prob_over_raw': get('prob_over_raw'),
        'ev_over': get('ev_over'),
        'ev_under': get('ev_under'),
        'kelly_over': get('kelly_over'),
        'kelly_under': get('kelly_under'),
        'prob_btts': get('prob_btts'),
        'prob_ht0': get('prob_ht0'),
        'confidence_ou': get('confidence_ou'),
        'confidence_btts': get('confidence_btts'),
        'confidence_ht0': get('confidence_ht0'),
        'prediction_ou': get('prediction_ou'),
        'prediction_btts': get('prediction_btts'),
        'prediction_ht0': get('prediction_ht0'),
        'top3_scores_json': json.dumps(top3) if top3 else None,
        'score_probs': get('score_probs'),
        'prob_1x2_model': get('prob_1x2_model'),
        'prob_1x2_league': get('prob_1x2_league'),
        'prob_1x2_hybrid': get('prob_1x2_hybrid'),
        'ev_1x2_home': get('ev_1x2_home'),
        'ev_1x2_draw': get('ev_1x2_draw'),
        'ev_1x2_away': get('ev_1x2_away'),
        'prediction_1x2': get('prediction_1x2'),
        'stake_1x2': get('stake_1x2', 0.0),
    }


def _stats_provenance_errors(df):
    """Gate provenance stats CSV unggahan (persetujuan Ery 2026-12-15).

    stats_source wajib 'makeyourstats' dan stats_snapshot_at wajib
    timestamp UTC ISO; kosong/tertukar ditolak sebelum upload dan
    sebelum Save Pending. Validator belum termuat (redeploy sebagian)
    juga ditolak, bukan diloloskan.
    """
    if validate_stats_provenance is None:
        return ["Validator provenance stats belum termuat pada deploy "
                "ini; muat ulang setelah redeploy selesai."]
    if df is None or getattr(df, "empty", True):
        return ["CSV stats kosong: provenance stats tidak terbukti."]
    errors = []
    for _idx, _row in df.iterrows():
        for _err in validate_stats_provenance(_row.to_dict()):
            errors.append(f"Baris {_idx}: {_err}")
    return errors


def render_upload_section(session: SessionManager):
    with st.expander("📤 Upload File CSV", expanded=True):
        f = st.file_uploader("Pilih CSV", type=["csv"])
        if f:
            df = pd.read_csv(f)
            if 'kickoff_time' in df.columns:
                df['kickoff_time'] = df['kickoff_time'].apply(normalize_kickoff)
            required = ['home_xg', 'away_xg', 'current_over_odds', 'current_under_odds', 'current_ou']
            missing = [c for c in required if c not in df.columns]
            if missing:
                st.error(f"Kolom wajib tidak ditemukan: {', '.join(missing)}. File tidak valid.")
                return
            _prov_errors = _stats_provenance_errors(df)
            if _prov_errors:
                st.error(
                    "Provenance stats ditolak, file tidak di-upload: "
                    + " ".join(_prov_errors))
                return
            session.uploaded_file = f
            session.uploaded_df = df
            session.set_prediction_state(PredictionState())
            session.analysis_needed = True
            st.rerun()


def run_analysis(session: SessionManager, storage: StorageProvider, predictor: Predictor):
    # Reset input manual odds BTTS: tiap match baru mulai dari kosong, supaya
    # odds manual match sebelumnya tidak terbawa ke match ini.
    try:
        st.session_state.pop("_manual_btts_yes", None)
        st.session_state.pop("_manual_btts_no", None)
        st.session_state.pop("_manual_btts_odds", None)
    except Exception:
        pass
    df = session.uploaded_df.copy()
    # P0-6: nama tim dari kolom CSV bila ada, fallback ke nama file yang
    # dinormalisasi. Jangan parse nama file mentah di sini — file contoh Ery
    # 'Atl_tico_Nacional_vs_Millonarios.csv' membuat split(' vs ') crash.
    home, away = resolve_match_teams(df, session.uploaded_file.name)
    # Auto-refresh statistik liga dari makeyourstats (sebelum attach) —
    # supaya prediksi memakai baseline musim berjalan, bukan snapshot lama.
    # Gagal-aman: bila fetch gagal / liga belum terpetakan, prediksi tetap
    # jalan dengan profil tersimpan dan statusnya ditampilkan di UI.
    league_code = None
    if 'league_code' in df.columns and len(df) > 0:
        try:
            league_code = int(df['league_code'].iloc[0])
        except (TypeError, ValueError):
            league_code = None
    try:
        session.state.league_refresh_status = (
            refresh_league_profile(storage, league_code, session)
            if refresh_league_profile is not None
            else "refresh statistik liga tidak tersedia (redeploy sebagian)")
    except Exception as _refresh_exc:
        session.state.league_refresh_status = (
            f"refresh statistik liga gagal: {_refresh_exc}")
    session.state.league_refresh_at = datetime.now(timezone.utc).isoformat()
    df = attach_league_profile(storage, df, session)
    df = add_features(df)
    result = predictor.predict(df)
    session.set_prediction_state(PredictionState(processed=True, prediction_dataframe=df, prediction_result=result.__dict__))

    if 'match_uid' not in df.columns:
        kickoff = df['kickoff_time'].iloc[0] if 'kickoff_time' in df.columns else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        df['match_uid'] = f"{home}|{away}|{kickoff}"
    if 'home_team' not in df.columns:
        df['home_team'] = home
    if 'away_team' not in df.columns:
        df['away_team'] = away

    df_clean = df.copy()
    if 'league_name' in df_clean.columns:
        df_clean = df_clean.drop(columns=['league_name'])
    df_clean = reorder_columns(df_clean)
    if 'kickoff_time' in df_clean.columns:
        df_clean['kickoff_time'] = df_clean['kickoff_time'].apply(normalize_kickoff)

    if storage.exists(ResourceRegistry.DATASET):
        existing = storage.load_dataframe(ResourceRegistry.DATASET)
        if not existing.empty and 'match_uid' in existing.columns and 'match_uid' in df_clean.columns:
            new_uid = df_clean['match_uid'].iloc[0]
            if new_uid not in existing['match_uid'].values:
                combined = pd.concat(
                    [f for f in (existing, df_clean) if not f.empty],
                    ignore_index=True)
                storage.save_dataframe(ResourceRegistry.DATASET, combined)
        else:
            combined = pd.concat(
                [f for f in (existing, df_clean) if not f.empty],
                ignore_index=True)
            storage.save_dataframe(ResourceRegistry.DATASET, combined)
    else:
        storage.save_dataframe(ResourceRegistry.DATASET, df_clean)


def get_match_prediction_summary(session: SessionManager, storage: StorageProvider, predictor=None):
    ps = session.get_prediction_state()
    if not ps.processed: return None
    r = ps.prediction_result
    df = ps.prediction_dataframe.iloc[0]
    # P0-6 (perbaikan regresi): home/away dari kolom df — diisi run_analysis
    # via resolve_match_teams (tahan terhadap nama file ber-underscore seperti
    # 'Atl_tico_Nacional_vs_Millonarios.csv'). JANGAN pakai split(' vs ')
    # mentah pada nama file di sini; dan JANGAN hapus baris ini — home/away
    # dipakai di dict summary di bawah (sebelumnya terhapus sebagai "dead
    # code" sehingga get_match_prediction_summary melempar NameError).
    _home = df.get('home_team', None)
    _away = df.get('away_team', None)
    home = str(_home).strip() if _home is not None and str(_home).strip().lower() != 'nan' and str(_home).strip() != '' else 'Unknown'
    away = str(_away).strip() if _away is not None and str(_away).strip().lower() != 'nan' and str(_away).strip() != '' else 'Unknown'
    ou_line = df['current_ou']
    over_odds = df['current_over_odds']
    under_odds = df['current_under_odds']

    prob_over = r['prob_over']
    ev_over = r['ev_over']
    ev_under = r['ev_under']

    ev_th_over, ev_th_under = ThresholdService.get_thresholds(storage)

    # --- OU decision via decision engine ---
    ou_decision = evaluate_ou_decision_compat(
        evaluate_ou_decision,
        prob_over, ev_over, ev_under,
        ev_th_over=ev_th_over, ev_th_under=ev_th_under,
        ou_line=ou_line, over_odds=over_odds, under_odds=under_odds
    )
    ou_pred = ou_decision['ou_pred']
    rec = ou_decision['recommendation']
    rec_color = ou_decision['rec_color']
    stake = ou_decision['stake']

    cs_recs = None
    odds_dict = session.uploaded_odds

    if odds_dict:
        # Rekomendasi CS memakai top-3 SKOR MODEL mentah (top3_scores
        # dari distribusi score_probs) — BUKAN hybrid model x pasar.
        # Hybrid mengalikan prob model dengan prob pasar (de-vigged), dan
        # karena variasi odds bandar jauh lebih besar daripada variasi prob
        # model, odds bandar mendominasi ranking sehingga skor top-1 model
        # bisa terbuang. Contoh Bali vs PSM: model 1:1 (6,2%) terbuang,
        # diganti 1:0 yang bukan top-3 model — padahal FT 1-1. Top-1 model
        # harus selalu jadi rekomendasi CS #1.
        scores_for_recs = r.get('top3_scores')
        if scores_for_recs:
            cs_recs = get_cs_recommendations(scores_for_recs, odds_dict)
            # CS DIJEDA (2026-12-06, keputusan Ery): top-2 skor model tetap
            # disimpan sebagai data pembelajaran (tanpa stake) — cs_recs
            # TIDAK dikosongkan; flag cs_betting_enabled membedakan taruhan
            # vs info di tampilan & Save Pending.

    prob_1x2_model = r.get('prob_1x2_model', {})
    prob_1x2_league = r.get('prob_1x2_league', {})
    prob_1x2_hybrid = r.get('prob_1x2_hybrid', {})

    # --- 1X2 decision via decision engine ---
    odds_1x2_dict = session.uploaded_odds_1x2
    open_odds_dict = session.uploaded_open_1x2

    if odds_1x2_dict:
        decision_1x2 = compute_1x2_hybrid_and_ev(
            prob_1x2_model, prob_1x2_league, odds_1x2_dict,
            ev_threshold=ev_th_over,
            target_net_profit=100000.0
        )
        prob_1x2_hybrid_final = decision_1x2["prob_1x2_hybrid_final"]
        fair_odds_1x2 = decision_1x2["fair_odds_1x2"]
        ev_1x2_home = decision_1x2["ev_home"]
        ev_1x2_draw = decision_1x2["ev_draw"]
        ev_1x2_away = decision_1x2["ev_away"]
        prediction_1x2 = decision_1x2["prediction_1x2"]
        stake_1x2 = decision_1x2["stake_1x2"]
    else:
        prob_1x2_hybrid_final = prob_1x2_hybrid
        fair_odds_1x2 = None
        ev_1x2_home = ev_1x2_draw = ev_1x2_away = None
        prediction_1x2 = None
        stake_1x2 = 0.0

    movement = {}
    if open_odds_dict and odds_1x2_dict:
        for outcome in ['home', 'draw', 'away']:
            open_odd = open_odds_dict.get(outcome)
            current_odd = odds_1x2_dict.get(outcome)
            if open_odd and current_odd:
                movement[outcome] = round(current_odd - open_odd, 2)
            else:
                movement[outcome] = 0.0
    else:
        movement = {'home': 0.0, 'draw': 0.0, 'away': 0.0}

    # BTTS movement
    btts_movement = {}
    if session.btts_odds:
        for side in ['yes', 'no']:
            open_odd = session.btts_odds.get(f'open_{side}')
            current_odd = session.btts_odds.get(f'current_{side}')
            if open_odd and current_odd:
                btts_movement[side] = round(current_odd - open_odd, 4)
            else:
                btts_movement[side] = 0.0
    else:
        btts_movement = {'yes': 0.0, 'no': 0.0}

    # AH movement
    ah_movement = {}
    if session.ah_odds:
        ah_movement['line'] = round(session.ah_odds['current_line'] - session.ah_odds['open_line'], 4)
        ah_movement['home'] = round(session.ah_odds['current_home'] - session.ah_odds['open_home'], 4)
        ah_movement['away'] = round(session.ah_odds['current_away'] - session.ah_odds['open_away'], 4)
    else:
        ah_movement = {'line': 0.0, 'home': 0.0, 'away': 0.0}

    # BTTS decision
    prob_btts = r.get('prob_btts')
    if prob_btts is not None and 0 < prob_btts < 1:
        fair_odds_btts_yes = 1.0 / prob_btts
        fair_odds_btts_no = 1.0 / (1.0 - prob_btts)
        if session.btts_odds:
            market_odds_btts_yes = session.btts_odds.get('current_yes')
            market_odds_btts_no = session.btts_odds.get('current_no')
        else:
            market_odds_btts_yes = None
            market_odds_btts_no = None
        if market_odds_btts_yes and market_odds_btts_yes > 1:
            ev_btts_yes = prob_btts * market_odds_btts_yes - 1
        else:
            ev_btts_yes = None
        if market_odds_btts_no and market_odds_btts_no > 1:
            ev_btts_no = (1.0 - prob_btts) * market_odds_btts_no - 1
        else:
            ev_btts_no = None
        if market_odds_btts_yes and market_odds_btts_no:
            btts_decision = evaluate_btts_filter(
                prob_btts,
                market_odds_btts_yes,
                market_odds_btts_no,
                ev_btts_yes,
                ev_btts_no,
            )
            recommendation_btts = btts_decision['recommendation']
            btts_filter_reason = btts_decision['reason']
            btts_filtered = bool(btts_decision['filtered'])
            # BTTS DIJEDA (2026-12-06, keputusan Ery): prob & EV tetap
            # dihitung dan ditampilkan, tapi tidak ada taruhan BTTS.
            if not BTTS_BETTING_ENABLED:
                recommendation_btts = "NO BET"
            if recommendation_btts in {'YES', 'NO'}:
                odds_for_stake = market_odds_btts_yes if recommendation_btts == 'YES' else market_odds_btts_no
                if odds_for_stake and odds_for_stake > 1:
                    stake_btts = round_stake(100000.0 / (odds_for_stake - 1))
                else:
                    stake_btts = 0.0
            else:
                stake_btts = 0.0
        else:
            recommendation_btts = None
            stake_btts = 0.0
            btts_filter_reason = None
            btts_filtered = False
    else:
        prob_btts = None
        fair_odds_btts_yes = None
        fair_odds_btts_no = None
        market_odds_btts_yes = None
        market_odds_btts_no = None
        ev_btts_yes = None
        ev_btts_no = None
        recommendation_btts = None
        stake_btts = 0.0
        btts_filter_reason = None
        btts_filtered = False

    r['ev_1x2_home'] = ev_1x2_home
    r['ev_1x2_draw'] = ev_1x2_draw
    r['ev_1x2_away'] = ev_1x2_away
    r['prediction_1x2'] = prediction_1x2
    r['stake_1x2'] = stake_1x2

    # --- Market Coherence Filter (v2: veto PER-PASAR, bukan all-or-nothing) ---
    coherence_reason = "Data skor tidak tersedia untuk coherence check."
    coherence_warnings: list = []
    score_probs = r.get('score_probs')
    if score_probs:
        league_profile_for_coherence = {
            'league_avg_goals': df.get('league_avg_goals', 2.5),
            'league_over25_pct': df.get('league_over25_pct', 0.5),
            'league_btts_pct': df.get('league_btts_pct', 0.5),
            'league_under35_pct': df.get('league_under35_pct', 0.7),
            'home_win_pct': df.get('home_win_pct', 0.40),
            'away_win_pct': df.get('away_win_pct', 0.30),
            'draw_pct': df.get('draw_pct', 0.30),
        }

        odds_dict_cs = session.uploaded_odds
        fair_probs_cs = calculate_fair_probs(odds_dict_cs) if odds_dict_cs else None

        if odds_1x2_dict:
            implied_1x2 = {k: 1.0 / v for k, v in odds_1x2_dict.items() if v and v > 1.0}
            total_implied = sum(implied_1x2.values())
            fair_1x2 = {k: v / total_implied for k, v in implied_1x2.items()} if total_implied > 0 else None
        else:
            fair_1x2 = None

        vetoed, reason, warnings = evaluate_coherence(
            ou_pred=ou_pred,
            ou_line=ou_line,
            recommendation_btts=recommendation_btts,
            prediction_1x2=prediction_1x2,
            prob_over_model=prob_over,
            score_probs=score_probs,
            fair_probs_cs=fair_probs_cs,
            fair_1x2=fair_1x2,
            league_profile=league_profile_for_coherence,
            over_odds=over_odds,
            under_odds=under_odds,
            top3_scores=r.get('top3_scores'),
        )

        # Veto per-pasar (v2): hanya pasar yang bertentangan yang dibatalkan.
        # Pasar lain tetap jalan dengan rekomendasi EV-nya.
        if "ou" in vetoed:
            rec = "NO BET"
            rec_color = "d"
            stake = 0.0
            ou_decision["ou_no_bet_reason"] = "coherence_veto"
        if "1x2" in vetoed:
            prediction_1x2 = "NO BET"
            stake_1x2 = 0.0
        if "btts" in vetoed:
            recommendation_btts = "NO BET"
            stake_btts = 0.0
        coherence_reason = reason
        coherence_warnings = warnings

    # --- Shadow Prediction (Parallel Mode) ---
    shadow_result = None
    try:
        league_profile_for_shadow = {
            'league_avg_goals': df.get('league_avg_goals', 2.5),
            'home_win_pct': df.get('home_win_pct', 0.40),
            'away_win_pct': df.get('away_win_pct', 0.30),
            'draw_pct': df.get('draw_pct', 0.30),
            'league_over25_pct': df.get('league_over25_pct', 0.5),
            'home_avg_goals': df.get('home_avg_goals', 1.20),
            'away_avg_goals': df.get('away_avg_goals', 0.90),
            'prev_round_avg_goals': df.get('prev_round_avg_goals', 2.5),
            'last_round_avg_goals': df.get('last_round_avg_goals', 2.5),
            'score_combination_distribution': df.get('score_combination_distribution', '{}'),
        }
        shadow_result = compute_shadow_prediction(
            r, df, odds_1x2_dict, odds_dict,
            league_profile_for_shadow, storage
        )
    except Exception as e:
        shadow_result = {'error': str(e)}

    # --- Asian Handicap (AH) sebagai pasar sisi pengganti 1X2 ---
    # 1X2 sulit karena draw paling susah diprediksi model (3 dari 6
    # kekalahan 1X2 pada evaluasi Des 2026 berakhir seri). AH adalah pasar
    # 2 arah: draw tidak otomatis kalah (line 0 = push, ±0,25 = setengah).
    # Voor ditentukan dari odds 1X2 (tim odds terkecil memberi voor) — lihat
    # services/ah_decision.py. 1X2 tidak lagi dipasang sebagai taruhan;
    # probabilitas dan EV 1X2 tetap tersimpan sebagai info.
    ah_decision = decide_ah(
        score_probs=r.get('score_probs'),
        ah_odds=session.ah_odds,
        odds_1x2=odds_1x2_dict,
        ev_threshold=ev_th_over,
        target_net_profit=100000.0,
    )
    prediction_ah = ah_decision["prediction_ah"]
    stake_ah = ah_decision["stake_ah"]
    prediction_1x2 = "NO BET"
    stake_1x2 = 0.0
    r['prediction_1x2'] = prediction_1x2
    r['stake_1x2'] = stake_1x2

    # --- Shadow market_anchor (2026-12-09) ---
    # Probabilitas berjangkar pasar + blend tetap 80% pasar/20% model
    # disimpan untuk evaluasi prospektif. Shadow saja: tidak mengubah
    # rekomendasi OU/AH, stake, atau keputusan produksi apa pun.
    market_anchor_result = None
    if compute_market_anchor_shadow is not None:
        try:
            market_anchor_result = compute_market_anchor_shadow(
                df, ou_line, over_odds, under_odds,
                odds_1x2=odds_1x2_dict,
                ah_decision=ah_decision,
                score_probs=r.get('score_probs'),
            )
        except Exception as e:
            market_anchor_result = {'error': str(e)}

    summary = {
        "home": home, "away": away, "league": safe_html(str(df.get('league_name','Unknown'))),
        "ou_pred": ou_pred, "ou_line": ou_line, "over_odds": over_odds, "under_odds": under_odds,
        "expected_goal": r['expected_goal'], "confidence_ou": r['confidence_ou'],
        "ev_over": ev_over, "ev_under": ev_under,
        "kelly_over": r['kelly_over'], "kelly_under": r['kelly_under'],
        "recommendation": rec, "rec_color": rec_color, "stake": stake,
        # Evaluasi OU NO BET: arah/garis/odds/EV/probabilitas/alasan.
        "ou_model_direction": ou_decision.get("ou_model_direction"),
        "ou_model_line": ou_decision.get("ou_model_line"),
        "ou_over_odds": ou_decision.get("ou_over_odds"),
        "ou_under_odds": ou_decision.get("ou_under_odds"),
        "ou_selected_odds": ou_decision.get("ou_selected_odds"),
        "ou_ev_over": ou_decision.get("ou_ev_over"),
        "ou_ev_under": ou_decision.get("ou_ev_under"),
        "ou_selected_ev": ou_decision.get("ou_selected_ev"),
        "ou_prob_over": ou_decision.get("ou_prob_over"),
        "ou_prob_under": ou_decision.get("ou_prob_under"),
        "ou_prob_selected": ou_decision.get("ou_prob_selected"),
        "ou_no_bet_reason": ou_decision.get("ou_no_bet_reason"),
        "ou_ev_threshold_over": ou_decision.get("ou_ev_threshold_over"),
        "ou_ev_threshold_under": ou_decision.get("ou_ev_threshold_under"),
        "btts_pred": "YES" if r.get('prediction_btts', -1) == 1 else ("NO" if r.get('prediction_btts', -1) == 0 else "N/A"),
        "confidence_btts": r.get('confidence_btts'),
        "prob_btts": r.get('prob_btts'),
        "ht0_pred": "N/A", "insights": [],
        "top3_scores": r.get('top3_scores', []),
        "cs_recommendations": cs_recs,
        "cs_odds_dict": odds_dict,
        "cs_betting_enabled": CS_BETTING_ENABLED,
        "prob_1x2_model": prob_1x2_model,
        "prob_1x2_league": prob_1x2_league,
        "prob_1x2_hybrid": prob_1x2_hybrid,
        "prob_1x2_hybrid_final": prob_1x2_hybrid_final,
        "fair_odds_1x2": fair_odds_1x2,
        "market_odds_1x2": odds_1x2_dict,
        "open_odds_1x2": open_odds_dict,
        "ev_1x2_home": ev_1x2_home,
        "ev_1x2_draw": ev_1x2_draw,
        "ev_1x2_away": ev_1x2_away,
        "prediction_1x2": prediction_1x2,
        "stake_1x2": stake_1x2,
        # Asian Handicap — pasar sisi pengganti 1X2 (lihat decide_ah).
        "prediction_ah": prediction_ah,
        "stake_ah": stake_ah,
        "ev_ah_home": ah_decision["ev_home"],
        "ev_ah_away": ah_decision["ev_away"],
        "ah_line": ah_decision["ah_line"],
        "ah_voor": ah_decision["ah_voor"],
        "ah_home_odds": ah_decision["ah_home_odds"],
        "ah_away_odds": ah_decision["ah_away_odds"],
        "p_home_cover": ah_decision["p_home_cover"],
        "p_away_cover": ah_decision["p_away_cover"],
        "p_ah_push": ah_decision["p_push"],
        # Evaluasi AH NO BET: sisi model terbaik tetap dicatat.
        "ah_model_side": ah_decision.get("ah_model_side"),
        "ah_display_line": ah_decision.get("ah_display_line"),
        "ah_selected_odds": ah_decision.get("ah_selected_odds"),
        "ah_selected_ev": ah_decision.get("ah_selected_ev"),
        "ah_p_home_cover": ah_decision.get("p_home_cover"),
        "ah_p_away_cover": ah_decision.get("p_away_cover"),
        "ah_p_cover": ah_decision.get("ah_p_cover"),
        "ah_p_push": ah_decision.get("ah_p_push"),
        "ah_p_lose": ah_decision.get("ah_p_lose"),
        "ah_no_bet_reason": ah_decision.get("ah_no_bet_reason"),
        "ah_ev_threshold": ah_decision.get("ah_ev_threshold"),
        "movement": movement,
        "btts_movement": btts_movement,
        "ah_movement": ah_movement,
        # BTTS
        "recommendation_btts": recommendation_btts,
        "stake_btts": stake_btts,
        "market_odds_btts_yes": market_odds_btts_yes,
        "market_odds_btts_no": market_odds_btts_no,
        "fair_odds_btts_yes": fair_odds_btts_yes,
        "fair_odds_btts_no": fair_odds_btts_no,
        "ev_btts_yes": ev_btts_yes,
        "ev_btts_no": ev_btts_no,
        "btts_filter_version": BTTS_FILTER_VERSION,
        "btts_filter_reason": btts_filter_reason,
        "btts_filtered": btts_filtered,
        # Coherence
        "coherence_reason": coherence_reason,
        "coherence_warnings": coherence_warnings,
        # Shadow
        "shadow_prediction": shadow_result,
        "market_anchor_shadow": market_anchor_result,
    }
    # Provenance model produksi: hash + trained_through dicap ke
    # summary agar Save Pending menyimpannya per prediksi.
    _mp = getattr(predictor, "model_provenance", None) or {}
    summary["model_sha256"] = _mp.get("model_sha256")
    summary["model_trained_through_utc"] = _mp.get("trained_through_utc")
    summary["model_n_train"] = _mp.get("n_train")
    summary["model_provenance_status"] = _mp.get("status", "invalid")
    # Kalibrasi confidence shadow AH/OU terpisah. Dihitung dari
    # keputusan yang sudah final; tidak mengubah rekomendasi/stake.
    if compute_confidence_calibration_shadow is not None:
        try:
            summary["confidence_calibration_shadow"] = (
                compute_confidence_calibration_shadow(summary))
        except Exception as e:
            summary["confidence_calibration_shadow"] = {'error': str(e)}
    else:
        summary["confidence_calibration_shadow"] = None
    # Confidence R&D jadi confidence utama match baru (Ery 2026-12-14):
    # field confidence_ou/confidence_ah = blend pasar80+model20
    # disusutkan ke 50% fraksional push. Decision/stake/threshold
    # sudah final di atas dan tidak membaca field confidence, jadi
    # tidak berubah. Legacy hanya tersimpan internal di
    # cc_*_confidence_production untuk evaluator, tidak ditampilkan.
    if apply_confidence_rd_to_summary is not None:
        apply_confidence_rd_to_summary(summary)
    # Paper AH (tiga keputusan Ery 2026-12-14): AH dijeda taruhan
    # nyata; rekomendasi/sisi/garis/odds/EV/confidence R&D tetap
    # dicatat, stake nyata Rp0, stake hipotetis flat Rp100.000
    # terpisah. OU tidak berubah. Match lama tidak diubah.
    if apply_paper_ah_to_summary is not None:
        apply_paper_ah_to_summary(summary)
        _cc = summary.get("confidence_calibration_shadow")
        if isinstance(_cc, dict) and "error" not in _cc:
            _cc["cc_ah_stake"] = 0.0
            _cc["cc_ah_active"] = bool(
                summary.get("ah_paper_would_be_active"))
    # Opposite AH shadow prospektif (definisi dibekukan 2026-12-13).
    # Hanya dicatat; keputusan/stake/threshold AH produksi tidak berubah.
    if compute_opposite_ah_shadow is not None:
        try:
            _opp_summary = dict(summary)
            # Definisi opposite beku memakai stake would-be produksi;
            # paper tidak mengubah status/stake shadow opposite.
            _opp_summary["stake_ah"] = summary.get(
                "ah_stake_would_be", summary.get("stake_ah"))
            summary["opposite_ah_shadow"] = (
                compute_opposite_ah_shadow(_opp_summary))
        except Exception as e:
            summary["opposite_ah_shadow"] = {'error': str(e)}
    else:
        summary["opposite_ah_shadow"] = None
    # Forward test threshold EV OU: snapshot paralel >0/2/5/8/10%
    # untuk EV mentah dan EV shadow. Hanya dicatat; keputusan, stake,
    # dan threshold OU produksi tidak berubah.
    if compute_ou_ev_threshold_forward is not None:
        try:
            summary["ou_ev_threshold_forward"] = (
                compute_ou_ev_threshold_forward(
                    summary, kickoff_time=df.get("kickoff_time")))
        except Exception as e:
            summary["ou_ev_threshold_forward"] = {'error': str(e)}
    else:
        summary["ou_ev_threshold_forward"] = None
    # Fair odds murni A/B: lambda hanya fitur non-pasar dari baris CSV
    # mentah; odds/garis pasar terpisah benchmark/titik evaluasi.
    if compute_pure_fair_odds_shadow is not None:
        try:
            _raw = {}
            _uploaded = getattr(session, "uploaded_df", None)
            if _uploaded is not None and not _uploaded.empty:
                _raw = _uploaded.iloc[0].to_dict()
            _feature_row = {**df.to_dict(), **_raw}
            _feature_row.setdefault("kickoff_time", df.get("kickoff_time"))
            summary["pure_fair_odds_shadow"] = (
                compute_pure_fair_odds_shadow(
                    _feature_row, summary=summary,
                    market={
                        "cs_odds": odds_dict,
                        "source": _feature_row.get("odds_source"),
                        "snapshot_at": _feature_row.get("odds_snapshot_at"),
                    }))
        except Exception as e:
            summary["pure_fair_odds_shadow"] = {'error': str(e)}
    else:
        summary["pure_fair_odds_shadow"] = None
    # Shadow keputusan probabilitas menyusut 80/20+sigmoid0,75,
    # aturan beku EV shadow >2%, stake flat hipotetis. Bukan
    # rekomendasi; keputusan OU dan Paper AH tidak berubah.
    if compute_shrunk_decision_shadow is not None:
        try:
            summary["shrunk_decision_shadow"] = (
                compute_shrunk_decision_shadow(
                    summary, kickoff_time=df.get("kickoff_time")))
        except Exception as e:
            summary["shrunk_decision_shadow"] = {'error': str(e)}
    else:
        summary["shrunk_decision_shadow"] = None
    # OU Line-Up Shadow v1 (beku 2026-12-14): kandidat garis current
    # naik >=0,25 dari open, sisi model, flat hipotetis. Hanya
    # pencatatan; keputusan/threshold/stake OU produksi tidak berubah.
    if compute_ou_line_up_shadow is not None:
        try:
            _uploaded_lu = getattr(session, "uploaded_df", None)
            _raw_lu = {}
            if _uploaded_lu is not None and not _uploaded_lu.empty:
                _raw_lu = _uploaded_lu.iloc[0].to_dict()
            _row_lu = {**_raw_lu, **df.to_dict()}
            summary["ou_line_up_shadow"] = compute_ou_line_up_shadow(
                summary, row=_row_lu,
                kickoff_time=df.get("kickoff_time"))
        except Exception as e:
            summary["ou_line_up_shadow"] = {'error': str(e)}
    else:
        summary["ou_line_up_shadow"] = None
    # AH V3 residual Paper Shadow (preregistrasi Ery 2026-12-14):
    # lambda xGA-aware + home advantage eksplisit, blend 80% pasar +
    # 20% V3, EV blend >2%, paper flat Rp100.000 stake nyata Rp0.
    # Hanya pencatatan; Paper AH/rekomendasi tampil tidak berubah.
    if compute_ah_v3_shadow is not None:
        try:
            _raw_v3 = {}
            _uploaded_v3 = getattr(session, "uploaded_df", None)
            if _uploaded_v3 is not None and not _uploaded_v3.empty:
                _raw_v3 = _uploaded_v3.iloc[0].to_dict()
            _feature_row_v3 = {**df.to_dict(), **_raw_v3}
            _feature_row_v3.setdefault(
                "kickoff_time", df.get("kickoff_time"))
            summary["ah_v3_shadow"] = compute_ah_v3_shadow(
                _feature_row_v3, summary=summary,
                kickoff_time=df.get("kickoff_time"))
        except Exception as e:
            summary["ah_v3_shadow"] = {'error': str(e)}
    else:
        summary["ah_v3_shadow"] = None
    # Shadow Other 3-<5 + UNDER (preregistrasi Ery 2026-12-15):
    # hanya pencatatan stratum; keputusan/threshold/stake tidak berubah.
    if compute_other_shadow is not None:
        try:
            _uploaded_other = getattr(session, "uploaded_df", None)
            _raw_other = {}
            if _uploaded_other is not None and not _uploaded_other.empty:
                _raw_other = _uploaded_other.iloc[0].to_dict()
            summary["other_shadow"] = compute_other_shadow(
                summary, row={**_raw_other, **df.to_dict()},
                cs_odds=odds_dict, kickoff_time=df.get("kickoff_time"))
        except Exception as e:
            summary["other_shadow"] = {'error': str(e)}
    else:
        summary["other_shadow"] = None
    # Shadow XGB shrinkage + anchor 80/20 (Ery 2026-12-15): model
    # beku snapshot exact, blend 80% pasar + 20% model, EV>2% flat
    # hipotetis. Hanya pencatatan; keputusan/stake tidak berubah.
    if compute_xgb_shrink_anchor_shadow is not None:
        try:
            _uploaded_xsa = getattr(session, "uploaded_df", None)
            _raw_xsa = {}
            if _uploaded_xsa is not None and not _uploaded_xsa.empty:
                _raw_xsa = _uploaded_xsa.iloc[0].to_dict()
            summary["xgb_shrink_anchor_shadow"] = (
                compute_xgb_shrink_anchor_shadow(
                    summary, row={**_raw_xsa, **df.to_dict()},
                    kickoff_time=df.get("kickoff_time")))
        except Exception as e:
            summary["xgb_shrink_anchor_shadow"] = {'error': str(e)}
    else:
        summary["xgb_shrink_anchor_shadow"] = None
    # Shadow anchor terbalik + DC xG anchor80 + line shopping
    # (Ery 2026-12-16): pencatatan saja, Paper Rp0, keputusan dan
    # gate komplit tidak berubah; line shopping kosong = incomplete
    # shadow, bukan penolak upload.
    if compute_anchor_variants_shadow is not None:
        try:
            _uploaded_av = getattr(session, "uploaded_df", None)
            _raw_av = {}
            if _uploaded_av is not None and not _uploaded_av.empty:
                _raw_av = _uploaded_av.iloc[0].to_dict()
            summary["anchor_variants_shadow"] = (
                compute_anchor_variants_shadow(
                    summary, row={**_raw_av, **df.to_dict()},
                    kickoff_time=df.get("kickoff_time")))
        except Exception as e:
            summary["anchor_variants_shadow"] = {'error': str(e)}
    else:
        summary["anchor_variants_shadow"] = None
    # Shadow faktor kandang 1,240 split lambda CS/AH (Ery
    # 2026-12-16): pencatatan saja, Paper Rp0, keputusan/stake/
    # threshold/gate tidak berubah.
    if compute_home_factor_shadow is not None:
        try:
            _uploaded_hf = getattr(session, "uploaded_df", None)
            _raw_hf = {}
            if _uploaded_hf is not None and not _uploaded_hf.empty:
                _raw_hf = _uploaded_hf.iloc[0].to_dict()
            summary["home_factor_shadow"] = (
                compute_home_factor_shadow(
                    summary, row={**_raw_hf, **df.to_dict()},
                    kickoff_time=df.get("kickoff_time")))
        except Exception as e:
            summary["home_factor_shadow"] = {'error': str(e)}
    else:
        summary["home_factor_shadow"] = None
    # Shadow fair 1X2 Shin (Ery 2026-12-17): pencatatan saja,
    # Paper Rp0, keputusan/stake/threshold/gate tidak berubah.
    if compute_shin_1x2_shadow is not None:
        try:
            _uploaded_shin = getattr(session, "uploaded_df", None)
            _raw_shin = {}
            if _uploaded_shin is not None and not _uploaded_shin.empty:
                _raw_shin = _uploaded_shin.iloc[0].to_dict()
            summary["shin_1x2_shadow"] = (
                compute_shin_1x2_shadow(
                    summary, row={**_raw_shin, **df.to_dict()},
                    kickoff_time=df.get("kickoff_time")))
        except Exception as e:
            summary["shin_1x2_shadow"] = {'error': str(e)}
    else:
        summary["shin_1x2_shadow"] = None
    # Shadow OU HT + BTTS sharp OddsPapi (Ery 2026-12-20):
    # tambahan prediksi prospektif Paper Rp0; kolom op_* kosong =
    # incomplete shadow, bukan penolak upload/gate.
    if compute_ht_btts_shadow is not None:
        try:
            _uploaded_hb = getattr(session, "uploaded_df", None)
            _raw_hb = {}
            if _uploaded_hb is not None and not _uploaded_hb.empty:
                _raw_hb = _uploaded_hb.iloc[0].to_dict()
            summary["ht_btts_shadow"] = (
                compute_ht_btts_shadow(
                    summary, row={**_raw_hb, **df.to_dict()},
                    kickoff_time=df.get("kickoff_time")))
        except Exception as e:
            summary["ht_btts_shadow"] = {'error': str(e)}
    else:
        summary["ht_btts_shadow"] = None
    # Shadow bivariate Poisson c=0,05 + faktor kandang 1,240 (Ery
    # 2026-12-17): pencatatan saja, Paper Rp0, keputusan/stake/
    # threshold/gate tidak berubah.
    if compute_bivariate_poisson_shadow is not None:
        try:
            _uploaded_bp = getattr(session, "uploaded_df", None)
            _raw_bp = {}
            if _uploaded_bp is not None and not _uploaded_bp.empty:
                _raw_bp = _uploaded_bp.iloc[0].to_dict()
            summary["bivariate_poisson_shadow"] = (
                compute_bivariate_poisson_shadow(
                    summary, row={**_raw_bp, **df.to_dict()},
                    kickoff_time=df.get("kickoff_time")))
        except Exception as e:
            summary["bivariate_poisson_shadow"] = {'error': str(e)}
    else:
        summary["bivariate_poisson_shadow"] = None
    # Paper OU sementara (Ery 2026-12-15): stake nyata OU Rp0 seperti
    # Paper AH; rekomendasi/EV/probabilitas/closing tetap dicatat.
    # Diterapkan sesudah semua shadow agar definisi beku shadow yang
    # membaca stake would-be tidak berubah. Buka lagi hanya gerbang
    # anchor80 n>=1300 + Brier pasar + ROI flat + CLV bersih positif.
    if apply_paper_ou_to_summary is not None:
        apply_paper_ou_to_summary(summary)
    return summary


def render_shadow_prediction(summary: dict):
    """Tampilkan hasil prediksi dari sistem baru (Probability Fusion)."""
    shadow = summary.get('shadow_prediction', {})
    if not shadow or 'error' in shadow:
        st.info("Data prediksi baru belum tersedia. Unggah odds 1X2 & Correct Score untuk mengaktifkan.")
        return

    st.subheader("🆕 Prediksi Baru (Probability Fusion)")
    st.caption("Sistem eksperimental — tidak memengaruhi rekomendasi utama.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Over", f"{shadow.get('shadow_prob_over', 0):.1%}")
    with col2:
        st.metric("Under", f"{shadow.get('shadow_prob_under', 0):.1%}")
    with col3:
        st.metric("BTTS Yes", f"{shadow.get('shadow_prob_btts', 0):.1%}")

    st.markdown("**1X2**")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Home", f"{shadow.get('shadow_prob_home', 0):.1%}")
    with col2:
        st.metric("Draw", f"{shadow.get('shadow_prob_draw', 0):.1%}")
    with col3:
        st.metric("Away", f"{shadow.get('shadow_prob_away', 0):.1%}")

    goal_diff = shadow.get('shadow_goal_diff_distribution', {})
    if goal_diff:
        st.markdown("**Distribusi Selisih Gol**")
        cols = st.columns(7)
        labels = ["-3", "-2", "-1", "0", "+1", "+2", "+3"]
        for i, key in enumerate(labels):
            prob = goal_diff.get(key, 0) * 100
            cols[i].metric(key, f"{prob:.1f}%")
        st.caption("Selisih gol 0 = Draw. Nilai ini adalah fondasi untuk Handicap.")


SEGMENT_SNAPSHOT_VERSION = 1


def _safe_float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(result) else result


def format_cs_top_info(row):
    """Baris info top skor CS Pending, konsisten dengan kartu mentah.

    Probabilitas/EV utama = mentah model (cs_prob_*), sama dengan kartu
    prediksi. Probabilitas berbobot segmen AH/OU (cs_prob_weighted_*,
    snapshot renormalisasi) ditampilkan terpisah dan hanya bila benar
    tersedia — tidak lagi menggantikan EV utama diam-diam dan tidak
    dipalsukan dari probabilitas mentah bila snapshot kosong.
    Skor ketiga: dari slot cs_*_3 bila tersimpan, else top3_scores_json
    (baris lama: probabilitas saja, odds/EV tidak tersedia).
    """
    entries = []
    seen = set()
    for i in range(1, 4):
        score = row.get(f'cs_score_{i}')
        if score is None or (isinstance(score, float) and pd.isna(score)):
            continue
        score = str(score).strip()
        if not score or score.lower() == 'nan' or score in seen:
            continue
        seen.add(score)
        entries.append((score, _safe_float(row.get(f'cs_prob_{i}')),
                        _safe_float(row.get(f'cs_odds_{i}')),
                        _safe_float(row.get(f'cs_prob_weighted_{i}'))))
    if len(entries) < 3:
        try:
            top3 = json.loads(row.get('top3_scores_json') or '[]')
        except (TypeError, ValueError):
            top3 = []
        for item in top3 or []:
            if len(entries) >= 3:
                break
            try:
                score = f"{int(item[0])}:{int(item[1])}"
                prob = _safe_float(item[2]) if len(item) > 2 else None
            except (TypeError, ValueError, IndexError):
                continue
            if score not in seen:
                seen.add(score)
                entries.append((score, prob, None, None))
    if not entries:
        return None
    parts = []
    for score, prob, odds, weighted in entries:
        text = score
        if prob is not None:
            text += f" ({prob:.1%} mentah"
            if odds is not None and odds > 1:
                text += f", @{odds:.2f}, EV mentah {prob * odds - 1:+.1%}"
            if weighted is not None and abs(weighted - prob) > 0.0005:
                text += f"; bobot AH/OU {weighted:.1%}"
                if odds is not None and odds > 1:
                    text += f", EV bobot {weighted * odds - 1:+.1%}"
            text += ")"
        elif odds is not None and odds > 1:
            text += f" (@{odds:.2f})"
        parts.append(text)
    return (f"{len(entries)} Top skor model (info — CS dijeda): "
            + ", ".join(parts))


def compute_segment_wpl(history_df):
    """Rekor W/P/L history per segmen AH (sisi+garis) dan OU (arah+garis).

    HALF WIN/LOSE dihitung setengah (W0,5+P0,5 / P0,5+L0,5).
    """
    ah_wpl = {}
    ou_wpl = {}
    if history_df is None or history_df.empty or add_result is None:
        return ah_wpl, ou_wpl

    if 'prediction_ah' in history_df.columns:
        for _, hist_row in history_df.iterrows():
            side = str(hist_row.get('prediction_ah', '')).strip().upper()
            result = str(hist_row.get('result_ah', '')).strip().upper()
            stake = _safe_float(hist_row.get('stake_ah')) or 0.0
            ah_line = _safe_float(hist_row.get('ah_line'))
            if side not in ('HOME', 'AWAY') or stake <= 0 or ah_line is None:
                continue
            if result not in ('FULL WIN', 'HALF WIN', 'PUSH',
                              'HALF LOSE', 'FULL LOSE'):
                # result_ah tidak selalu tersimpan — hitung dari skor FT.
                try:
                    home_goals = int(hist_row.get('home_goals'))
                    away_goals = int(hist_row.get('away_goals'))
                    odds = float(hist_row.get(
                        'ah_home_odds' if side == 'HOME' else 'ah_away_odds'))
                    result = settle_ah(
                        home_goals, away_goals, ah_line, side, stake, odds
                    )[1].upper()
                except (TypeError, ValueError):
                    continue
            key = (side, round(display_ah_line(ah_line, side), 2))
            add_result(ah_wpl.setdefault(key, [0.0, 0.0, 0.0]), result)

    if 'prediction' in history_df.columns:
        profit_calculator = ProfitCalculator()
        for _, hist_row in history_df.iterrows():
            prediction = str(hist_row.get('prediction', '')).strip().upper()
            stake = _safe_float(hist_row.get('stake')) or 0.0
            ou_line = _safe_float(hist_row.get('current_ou'))
            direction = ('OVER' if prediction.startswith('OVER') else
                         'UNDER' if prediction.startswith('UNDER') else None)
            if direction is None or stake <= 0 or ou_line is None:
                continue
            try:
                status = str(
                    profit_calculator.calculate(hist_row.to_dict(), 100000)[1]
                ).upper()
            except Exception:
                continue
            key = (direction, round(ou_line, 2))
            add_result(ou_wpl.setdefault(key, [0.0, 0.0, 0.0]), status)
    return ah_wpl, ou_wpl


def _parse_score_probs(value):
    """Parse distribusi skor dari list/tuple atau representasi CSV-nya."""
    if value is None:
        return []
    parsed = value
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() == 'nan':
            return []
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return []
    scores = []
    try:
        for item in parsed:
            home, away, prob = item[:3]
            scores.append((int(home), int(away), float(prob)))
    except (TypeError, ValueError):
        return []
    return scores


def render_market_anchor_shadow(summary: dict):
    """Tampilkan shadow market_anchor; tidak memengaruhi rekomendasi utama."""
    ma = summary.get('market_anchor_shadow') or {}
    if not ma or 'error' in ma:
        return
    st.subheader("⚓ Shadow Market Anchor")
    st.caption(
        "Pasar sebagai patokan, blend tetap 80% pasar + 20% model. "
        "Hanya dicatat untuk evaluasi setelah settle; rekomendasi dan "
        "stake produksi tidak berubah.")
    cols = st.columns(3)
    for col, label, prefix in (
            (cols[0], "Pasar murni", "ma_market"),
            (cols[1], "Blend xG 20%", "ma_xg20"),
            (cols[2], "Blend model 20%", "ma_prod20")):
        with col:
            st.markdown(f"**{label}**")
            p_over = ma.get(f"{prefix}_p_over")
            p_ah_home = ma.get(f"{prefix}_p_ah_home")
            st.metric("P(Over)", f"{p_over:.1%}" if p_over is not None else "-")
            st.metric(
                "P(AH Home cover)",
                f"{p_ah_home:.1%}" if p_ah_home is not None else "-")
    st.caption(
        f"Keputusan shadow xG20: {ma.get('ma_xg20_decision') or '-'} · "
        f"model20: {ma.get('ma_prod20_decision') or '-'}")


def build_segment_snapshot(row, ah_wpl, ou_wpl, score_probs=None,
                           ah_model_prob=None, source='save'):
    """Snapshot shadow segmen untuk satu match.

    Nilai dibekukan saat match disimpan (atau saat backfill pertama
    untuk Pending lama) supaya conf segmen dan probabilitas CS
    berbobot bisa dievaluasi prospektif setelah settlement. Snapshot
    tidak mengubah keputusan taruhan apa pun.
    """
    if segment_rate is None or shadow_confidence is None:
        return {}

    snapshot = {
        'segment_snapshot_version': SEGMENT_SNAPSHOT_VERSION,
        'segment_snapshot_at': datetime.now(timezone.utc).isoformat(),
        'segment_snapshot_source': source,
    }

    # --- Segmen AH: sisi + display line ---
    # AH NO BET tetap memakai sisi model terbaik agar snapshot exact
    # Save Pending dapat dievaluasi terpisah dari AH aktif. Ini hanya
    # snapshot shadow; prediction_ah/stake produksi tidak diubah.
    ah_side = str(row.get('prediction_ah', '')).strip().upper()
    if ah_side not in ('HOME', 'AWAY'):
        ah_side = str(row.get('ah_model_side', '')).strip().upper()
    ah_line = _safe_float(row.get('ah_line'))
    ah_rate = None
    if ah_side in ('HOME', 'AWAY') and ah_line is not None:
        display_line = round(display_ah_line(ah_line, ah_side), 2)
        counts = list(ah_wpl.get((ah_side, display_line), [0.0, 0.0, 0.0]))
        ah_rate = segment_rate(*counts)
        model_prob = _safe_float(ah_model_prob)
        if model_prob is None:
            model_prob = _safe_float(row.get(
                'p_home_cover' if ah_side == 'HOME' else 'p_away_cover'))
        if model_prob is None:
            ev = _safe_float(row.get(
                'ev_ah_home' if ah_side == 'HOME' else 'ev_ah_away'))
            odds = _safe_float(row.get(
                'ah_home_odds' if ah_side == 'HOME' else 'ah_away_odds'))
            if ev is not None and odds is not None and odds > 1:
                model_prob = min(max((ev + 1) / odds, 0.01), 0.99)
        snapshot.update({
            'ah_segment_key': f"{ah_side} {display_line:+.2f}",
            'ah_segment_w': counts[0],
            'ah_segment_p': counts[1],
            'ah_segment_l': counts[2],
            'ah_segment_rate': ah_rate,
            'ah_segment_model_prob': model_prob,
            'ah_conf_segment': (
                shadow_confidence(model_prob, *counts)
                if model_prob is not None else None),
        })

    # --- Segmen OU: arah + garis ---
    prediction = str(row.get('prediction', '')).strip().upper()
    ou_direction = ('OVER' if prediction.startswith('OVER') else
                    'UNDER' if prediction.startswith('UNDER') else None)
    if ou_direction is None:
        _model_direction = str(
            row.get('ou_model_direction', '')).strip().upper()
        ou_direction = (
            _model_direction if _model_direction in ('OVER', 'UNDER')
            else None)
    ou_line = _safe_float(row.get('current_ou'))
    if ou_line is None:
        ou_line = _safe_float(row.get('ou_model_line'))
    ou_rate = None
    if ou_direction is not None and ou_line is not None:
        counts = list(ou_wpl.get(
            (ou_direction, round(ou_line, 2)), [0.0, 0.0, 0.0]))
        ou_rate = segment_rate(*counts)
        # Probabilitas model mentah untuk conf segmen (pembanding
        # terpisah): ou_prob_selected, BUKAN confidence_ou yang kini
        # berisi confidence R&D pada match baru.
        model_prob = _safe_float(row.get('ou_prob_selected'))
        if model_prob is None and not is_confidence_rd(row):
            model_prob = _safe_float(row.get('confidence_ou'))
        snapshot.update({
            'ou_segment_key': f"{ou_direction} {ou_line:.2f}",
            'ou_segment_w': counts[0],
            'ou_segment_p': counts[1],
            'ou_segment_l': counts[2],
            'ou_segment_rate': ou_rate,
            'ou_segment_model_prob': model_prob,
            'ou_conf_segment': (
                shadow_confidence(model_prob, *counts)
                if model_prob is not None else None),
        })

    # --- Correct Score berbobot segmen AH/OU, renormalisasi 100% ---
    rates = [rate for rate in (ah_rate, ou_rate) if rate is not None]
    base_factor = (
        min(max((sum(rates) / len(rates)) / 0.5, 0.5), 1.5)
        if rates else 1.0)
    snapshot.update({
        'cs_segment_ah_rate': ah_rate,
        'cs_segment_ou_rate': ou_rate,
        'cs_segment_factor': base_factor,
    })

    scores = _parse_score_probs(
        score_probs if score_probs is not None else row.get('score_probs'))
    weighted_by_score = {}
    if scores and weighted_score_probabilities is not None:
        ah_outcomes = []
        ou_outcomes = []
        ah_odds = _safe_float(row.get(
            'ah_home_odds' if ah_side == 'HOME' else 'ah_away_odds'))
        for home_goals, away_goals, _prob in scores:
            if ah_side in ('HOME', 'AWAY') and ah_line is not None:
                status = settle_ah(
                    home_goals, away_goals, ah_line, ah_side, 100.0,
                    ah_odds if ah_odds and ah_odds > 1 else 2.0)[1]
                ah_outcomes.append(
                    status_outcome_score(status)
                    if status_outcome_score else None)
            else:
                ah_outcomes.append(None)
            ou_outcomes.append(
                ou_outcome_score(home_goals + away_goals, ou_line, ou_direction)
                if ou_outcome_score and ou_line is not None else None)
        weighted = weighted_score_probabilities(
            scores, ah_rate=ah_rate, ah_outcome_scores=ah_outcomes,
            ou_rate=ou_rate, ou_outcome_scores=ou_outcomes)
        weighted_by_score = {(h, a): p for h, a, p in weighted}

    selected_probs = []
    selected_slots = []
    for i in range(1, 4):
        score_text = str(row.get(f'cs_score_{i}', '')).strip()
        weighted_prob = None
        if ':' in score_text:
            try:
                home_text, away_text = score_text.split(':', 1)
                weighted_prob = weighted_by_score.get(
                    (int(home_text), int(away_text)))
            except ValueError:
                weighted_prob = None
        if weighted_prob is not None:
            snapshot[f'cs_prob_weighted_{i}'] = weighted_prob
        else:
            prob = _safe_float(row.get(f'cs_prob_{i}'))
            if prob is not None:
                selected_slots.append(i)
                selected_probs.append(prob)
            snapshot[f'cs_prob_weighted_{i}'] = None
    if selected_probs and renormalize_selected_probabilities is not None:
        # Distribusi lengkap tidak tersedia: renormalisasi skor terpilih
        # terhadap sisa probabilitas skor lain.
        renormalized = renormalize_selected_probabilities(
            selected_probs, base_factor)
        for slot, prob in zip(selected_slots, renormalized):
            snapshot[f'cs_prob_weighted_{slot}'] = prob
    return snapshot


def render_bulk_settlement(session, storage, pending_df):
    """Bulk settlement satu CSV di atas kartu Pending.

    Template berisi match_uid semua Pending; operator mengisi skor
    HT/FT + closing match yang sudah selesai lalu mengunggah lagi.
    Pratinjau memvalidasi per match_uid sebelum simpan, dan
    penyimpanan menegakkan anti-duplikat ulang dari storage segar
    dengan satu kali simpan per file. Kegagalan fitur ini tidak
    boleh memblokir kartu Pending/Save Score satu-satu.
    """
    result = st.session_state.pop('bulk_settlement_result', None)
    if result:
        st.success(result)
    # Expander selalu dirender (sentinel keadaan default, termasuk
    # Pending kosong dan partial redeploy modul bulk); kegagalan
    # modul hanya menonaktifkan isi expander, bukan menyembunyikan
    # kontrolnya dan tidak memblokir kartu Pending/Save Score.
    with st.expander(
            "⚡ Bulk Settlement (satu CSV, banyak match)", expanded=False):
        if build_bulk_template is None or plan_bulk_settlement is None:
            st.warning(
                "Bulk settlement belum tersedia pada versi aplikasi "
                "ini; Save Score satu-satu tetap bisa dipakai.")
            return
        st.caption(
            "Unduh template, isi skor HT/FT dan closing odds match "
            "yang sudah selesai (baris kosong dilewati), lalu unggah "
            "kembali. Kunci pencocokan match_uid; match yang sudah "
            "ada di History tidak akan diduplikat. Closing kosong = "
            "tidak ada data, jangan isi dari odds upload.")
        try:
            template_csv = build_bulk_template(pending_df).to_csv(
                index=False).encode('utf-8')
        except Exception as exc:
            st.warning(f"Template bulk settlement gagal dibuat: {exc}")
            return
        st.download_button(
            "⬇️ Unduh template bulk settlement (CSV)",
            data=template_csv,
            file_name="bulk_settlement_template.csv",
            mime="text/csv",
            key="bulk_settlement_template_download")
        uploaded = st.file_uploader(
            "Unggah CSV bulk settlement terisi",
            type=["csv"], key="bulk_settlement_upload")
        if uploaded is None:
            return
        try:
            upload_df = pd.read_csv(
                uploaded, dtype=str, keep_default_na=False)
        except Exception as exc:
            st.error(f"CSV bulk settlement tidak terbaca: {exc}")
            return
        try:
            history_df = storage.load_dataframe(ResourceRegistry.HISTORY)
        except Exception:
            history_df = pd.DataFrame()
        plan = plan_bulk_settlement(upload_df, pending_df, history_df)
        counts = plan['counts']
        st.caption(
            "Pratinjau: " + ", ".join(
                f"{status} {count}"
                for status, count in sorted(counts.items()))
            + ". Hanya baris SIAP yang disimpan.")
        if not plan['preview'].empty:
            st.dataframe(plan['preview'], use_container_width=True)
        ready = len(plan['entries'])
        if ready and st.button(
                f"💾 Simpan bulk settlement ({ready} match)",
                key="bulk_settlement_save"):
            try:
                outcome = PendingService.process_bulk_settlement(
                    plan['entries'], storage, session)
            except Exception as exc:
                st.error(f"Bulk settlement gagal disimpan: {exc}")
                return
            st.session_state['bulk_settlement_result'] = (
                "Bulk settlement selesai: "
                f"{len(outcome.get('settled', []))} match masuk History, "
                f"{len(outcome.get('already_history', []))} sudah ada di "
                "History (dilewati), "
                f"{len(outcome.get('not_pending', []))} tidak di Pending, "
                f"{len(outcome.get('duplicate', []))} duplikat di file.")
            st.rerun()

def render_pending(session: SessionManager, storage: StorageProvider, predictor=None):
    st.subheader("📋 Pending Manager")
    st.caption(
        "Pending belum settle, jadi belum berwarna menang/kalah. "
        + OUTCOME_LEGEND)
    db = DatabaseManager(storage)
    df = db.load_pending()
    # Bulk dirender SEBELUM return Pending kosong: sentinel expander
    # wajib terlihat di keadaan default yang Ery temui (Pending
    # kosong). Pending kosong aman: template hanya header dan
    # pratinjau menolak baris yang tidak di Pending, jadi tidak ada
    # match yang bisa disimpan dari keadaan kosong.
    try:
        render_bulk_settlement(session, storage, df)
    except Exception as _bulk_exc:
        st.warning(
            "Bulk settlement tidak tampil; Save Score satu-satu "
            f"tetap bisa dipakai. ({_bulk_exc})")
    if df.empty: st.info("Belum ada data."); return

    # Rekor W/P/L history per segmen spesifik (AH sisi+garis,
    # OU arah+garis), hasil setengah dihitung setengah.
    try:
        _hist = storage.load_dataframe(ResourceRegistry.HISTORY)
    except Exception:
        _hist = pd.DataFrame()
    ah_wpl, ou_wpl = _cached_by_data(
        "segment_wpl",
        [(_hist, ["match_uid", "prediction_ah", "ah_display_line",
                  "prediction", "current_ou", "home_goals", "away_goals",
                  "result_ah", "result_ou", "settlement_time"])],
        lambda: compute_segment_wpl(_hist))

    # Snapshot shadow segmen: match baru menyimpannya saat Save Pending.
    # Pending lama yang belum punya snapshot dibekukan sekali di sini
    # (source=backfill) agar nilainya tidak berubah mengikuti history.
    _snapshot_changed = False
    for _idx in df.index:
        _version = _safe_float(df.at[_idx, 'segment_snapshot_version']) \
            if 'segment_snapshot_version' in df.columns else None
        if _version is not None and _version >= SEGMENT_SNAPSHOT_VERSION:
            continue
        _snapshot = build_segment_snapshot(
            df.loc[_idx].to_dict(), ah_wpl, ou_wpl, source='backfill')
        if not _snapshot:
            continue
        for _col, _value in _snapshot.items():
            df.at[_idx, _col] = _value
        _snapshot_changed = True
    if _snapshot_changed:
        try:
            db.save_pending(prioritize_columns(df))
        except Exception:
            st.warning(
                "Snapshot conf segmen belum berhasil disimpan; "
                "nilai yang tampil dihitung dari history saat ini.")

    filter_col = "btts_filter_version"
    legacy_mask = ~df.get(filter_col, pd.Series(index=df.index, dtype=object)).fillna("").astype(str).eq(BTTS_FILTER_VERSION)
    if legacy_mask.any():
        changed = False
        for idx in df.index[legacy_mask]:
            original = df.loc[idx].to_dict()
            normalized = normalize_btts_record(original)
            for col, value in normalized.items():
                if col not in df.columns or str(df.at[idx, col]) != str(value):
                    df.at[idx, col] = value
                    changed = True
        if changed:
            df = prioritize_columns(df)
            db.save_pending(df)

    with st.expander("Status", expanded=False):
        status = st.selectbox("Status", ["ALL","PENDING","SCORE_ENTERED","VALIDATED"])
    tab_l, tab_c = st.tabs(["League","Confidence"])
    # Filter liga kanonis: alias lama (90003 I Liga) dan kanonis
    # (229 Poland 1. Liga) satu pilihan, match lama tidak diubah.
    _league_labels = {}
    for _, _row in df.iterrows():
        _label = canonical_league_name(
            _row.get('league_code'), _row.get('league_name')) or \
            str(_row.get('league_name') or '').strip()
        if _label:
            _league_labels.setdefault(league_row_key(_row), _label)
    _league_options = ["ALL"] + sorted(set(_league_labels.values()))
    with tab_l: league = st.selectbox("League", _league_options)
    with tab_c:
        conf = st.radio(
            "Blend pasar–model (belum terbukti; match baru) / "
            "legacy (match lama) — filter riset, bukan ranking",
            CONFIDENCE_FILTER_OPTIONS, horizontal=True)
        st.caption(
            "Bin blend belum terbukti monoton (audit 21 Des 2026, "
            "n=334): 48–52% winrate 47,9%, 52–55% 54,6% tetapi CLV "
            "-8,24%, ≥55% n kecil historis terbalik. Warna netral; "
            "jangan pakai filter ini untuk ranking/shortlist.")
    if status!="ALL": df = df[df['prediction_status']==status]
    if league!="ALL":
        df = df[df.apply(
            lambda _r: (canonical_league_name(
                _r.get('league_code'), _r.get('league_name')) or
                str(_r.get('league_name') or '').strip()) == league,
            axis=1)]
    if conf != "ALL" and confidence_filter_mask is not None:
        df = df[confidence_filter_mask(df, conf)]

    # Render bertahap: kartu Pending dibangun penuh walau expander tertutup,
    # jadi 100+ kartu membuat tab lambat. Default 30 kartu per halaman.
    if paginate is not None and len(df) > 30:
        _pc1, _pc2 = st.columns(2)
        with _pc1:
            _page_size = st.selectbox(
                "Kartu per halaman", [30, 50, 100, 0],
                format_func=lambda v: "Semua" if v == 0 else str(v),
                key="pending_page_size")
        _pages = max(1, (len(df) + _page_size - 1) // _page_size) \
            if _page_size else 1
        with _pc2:
            _page = st.number_input(
                "Halaman", min_value=1, max_value=_pages, value=1, step=1,
                key="pending_page") if _pages > 1 else 1
        df, _page, _pages, _total = paginate(df, _page, _page_size)
        st.caption(
            f"Menampilkan {len(df)} dari {_total} Pending "
            f"(halaman {_page}/{_pages}).")

    for idx, row in df.iterrows():
        home_safe = safe_html(row['home_team'])
        away_safe = safe_html(row['away_team'])
        match_uid = row['match_uid']

        # Badge = confidence utama OU: R&D match baru, legacy match
        # lama (skala warna sadar era, R&D realistis ~48-55%).
        _rd_era = is_confidence_rd(row)
        conf_val = main_confidence(row, 'ou')
        if conf_val is not None and not pd.isna(conf_val):
            conf_pct = conf_val * 100
            bg = (confidence_badge_color(conf_val, _rd_era)
                  if confidence_badge_color else "#334155")
            text_color = "black" if bg == "#eab308" else "white"
            conf_badge = (confidence_display_range(conf_val) if _rd_era else f"{conf_pct:.0f}%") or "?"
        else:
            bg = "#334155"; text_color = "white"
            conf_badge = "?"

        cols = st.columns([0.15, 0.85])
        with cols[0]:
            st.markdown(
                f'<div style="background-color:{bg}; color:{text_color}; '
                f'padding:10px 5px; border-radius:12px; text-align:center; font-weight:800; '
                f'font-size:0.9rem;">{conf_badge}</div>',
                unsafe_allow_html=True
            )
        with cols[1]:
            ko_label = format_kickoff_wib(row.get('kickoff_time'))
            _postponed = None
            try:
                _postponed = postponed_label(row)
            except Exception:
                _postponed = None
            live_badge = ("" if _postponed else
                          " 🔴 LIVE" if is_likely_live(
                              row.get('kickoff_time')) else "")
            ko_text = f" • KO {ko_label}" if ko_label else ""
            _postponed_badge = " ⏸️ DITUNDA" if _postponed else ""
            with st.expander(
                    f"▶ {home_safe} vs {away_safe}{ko_text}"
                    f"{live_badge}{_postponed_badge}"):
                if _postponed:
                    st.warning(
                        _postponed + ". Baris dan prediksi pra-KO "
                        "dipertahankan; settlement menunggu jadwal "
                        "resmi. Paper Rp0.")
                lines = []
                pred_str = str(row.get('prediction', '')).strip()
                rec_str = str(row.get('recommendation', '')).strip()
                stake_val = row.get('stake')
                if is_paper_ou(row):
                    _hypo_ou = paper_ou_hypothetical_stake(row) or (
                        _safe_float(row.get(
                            'ou_paper_stake_hypothetical')) or 0.0)
                    _odds_ou = _safe_float(row.get('ou_selected_odds'))
                    if _odds_ou is None:
                        _odds_ou = _safe_float(row.get(
                            'current_over_odds'
                            if pred_str.upper().startswith('OVER')
                            else 'current_under_odds'))
                    lines.append(
                        f"Paper OU ({pred_str}"
                        + (f" @{_odds_ou:.2f}" if _odds_ou
                           and _odds_ou > 1 else "")
                        + " - stake nyata Rp0"
                        + (f", paper flat Rp{_hypo_ou:,.0f})"
                           if _hypo_ou > 0 else ", NO BET paper)"))
                elif pred_str and rec_str and rec_str != 'NO BET' and stake_val is not None and float(stake_val) > 0:
                    if pred_str.startswith('OVER'):
                        odds = row.get('current_over_odds')
                    else:
                        odds = row.get('current_under_odds')
                    _ou_wpl_txt = ""
                    _ou_counts = [
                        _safe_float(row.get('ou_segment_w')),
                        _safe_float(row.get('ou_segment_p')),
                        _safe_float(row.get('ou_segment_l')),
                    ]
                    _ou_conf = _safe_float(row.get('ou_conf_segment'))
                    if any(value is None for value in _ou_counts):
                        _dir = 'OVER' if pred_str.upper().startswith('OVER') else 'UNDER'
                        try:
                            _okey = (_dir, round(float(row.get('current_ou')), 2))
                        except (TypeError, ValueError):
                            _okey = None
                        _ou_counts = list(ou_wpl.get(_okey, [])) if _okey else []
                        _mc = _safe_float(row.get('ou_prob_selected'))
                        if _mc is None and not is_confidence_rd(row):
                            _mc = _safe_float(row.get('confidence_ou'))
                        _ou_conf = (
                            shadow_confidence(_mc, *_ou_counts)
                            if shadow_confidence and _mc is not None
                            and len(_ou_counts) == 3 else None)
                    if len(_ou_counts) == 3 and format_wpl:
                        _ou_wpl_txt = f"({format_wpl(*_ou_counts)})"
                        if _ou_conf is not None:
                            _ou_wpl_txt += f" conf segmen {_ou_conf:.0%}"
                    if odds is not None and not pd.isna(odds):
                        lines.append(f"{pred_str} ({rec_str} @{float(odds):.2f} - Rp{int(float(stake_val)):,}){_ou_wpl_txt}")
                    else:
                        lines.append(f"{pred_str} ({rec_str} - Rp{int(float(stake_val)):,}){_ou_wpl_txt}")
                elif pred_str:
                    lines.append(ou_no_bet_text(row))

                pred_1x2 = row.get('prediction_1x2')
                stake_1x2 = row.get('stake_1x2')
                if pred_1x2 and pred_1x2 != 'NO BET' and stake_1x2 is not None and float(stake_1x2) > 0:
                    outcome_key = pred_1x2.lower()
                    odds_1x2 = row.get(f'market_odds_1x2_{outcome_key}')
                    if odds_1x2 is not None and not pd.isna(odds_1x2) and float(odds_1x2) > 0:
                        lines.append(f"1X2 (TARUHAN {pred_1x2} @{float(odds_1x2):.2f} - Rp{int(float(stake_1x2)):,})")
                    else:
                        lines.append(f"1X2 (TARUHAN {pred_1x2} - Rp{int(float(stake_1x2)):,})")
                elif pred_1x2 == 'NO BET':
                    # 1X2 tetap disimpan sebagai data pembelajaran: tampilkan
                    # pilihan teratas model (prob hybrid) sebagai info.
                    _picks = []
                    for _k, _lbl in [('home', 'HOME'), ('draw', 'DRAW'), ('away', 'AWAY')]:
                        _v = row.get(f'prob_1x2_hybrid_{_k}')
                        if _v is not None and not pd.isna(_v):
                            _picks.append((_lbl, float(_v)))
                    if _picks:
                        _top = max(_picks, key=lambda t: t[1])
                        lines.append(f"1X2 (NO BET — model: {_top[0]} {_top[1]:.0%})")
                    else:
                        lines.append("1X2 (NO BET)")

                # Asian Handicap — pasar sisi pengganti 1X2.
                pred_ah = row.get('prediction_ah')
                stake_ah = row.get('stake_ah')
                if is_paper_ah(row):
                    _paper_line = _safe_float(row.get('ah_line'))
                    _paper_side = str(pred_ah or row.get(
                        'ah_model_side') or '').strip().upper()
                    _paper_odds = _safe_float(row.get('ah_selected_odds'))
                    _line_txt = (
                        f" {display_ah_line(_paper_line, _paper_side):+.2f}"
                        if _paper_line is not None
                        and _paper_side in ('HOME', 'AWAY') else "")
                    _odds_txt = (
                        f" @{_paper_odds:.2f}"
                        if _paper_odds and _paper_odds > 1 else "")
                    _hypo = paper_ah_hypothetical_stake(row)
                    lines.append(
                        f"Paper AH ({_paper_side or 'NO BET'}{_line_txt}"
                        f"{_odds_txt} - stake nyata Rp0"
                        + (f", paper flat Rp{_hypo:,.0f})" if _hypo > 0
                           else ", NO BET paper)"))
                elif pred_ah and pred_ah != 'NO BET' and stake_ah is not None and float(stake_ah) > 0:
                    ah_line = row.get('ah_line')
                    odds_col = 'ah_home_odds' if str(pred_ah).upper() == 'HOME' else 'ah_away_odds'
                    odds_ah = row.get(odds_col)
                    # Tampilkan line konvensi bandar (+ = tim menerima voor),
                    # bukan line internal (positif = home memberi voor).
                    # Mis. Broadmeadow menerima +1,25 tampil "+1,25", bukan "-1,25".
                    line_txt = f" {display_ah_line(ah_line, pred_ah):+.2f}" if ah_line is not None and not pd.isna(ah_line) else ""
                    _wpl_txt = ""
                    _ah_counts = [
                        _safe_float(row.get('ah_segment_w')),
                        _safe_float(row.get('ah_segment_p')),
                        _safe_float(row.get('ah_segment_l')),
                    ]
                    _ah_conf = _safe_float(row.get('ah_conf_segment'))
                    if any(value is None for value in _ah_counts):
                        _ah_counts = []
                        if ah_line is not None and not pd.isna(ah_line):
                            _dl = (str(pred_ah).upper(), round(display_ah_line(ah_line, pred_ah), 2))
                            _ah_counts = list(ah_wpl.get(_dl, []))
                            _ev = _safe_float(row.get('ev_ah_home' if str(pred_ah).upper() == 'HOME' else 'ev_ah_away'))
                            _odds = _safe_float(odds_ah)
                            if (shadow_confidence and _ev is not None
                                    and _odds is not None and _odds > 1
                                    and len(_ah_counts) == 3):
                                _mp = min(max((_ev + 1) / _odds, 0.01), 0.99)
                                _ah_conf = shadow_confidence(_mp, *_ah_counts)
                    if len(_ah_counts) == 3 and format_wpl:
                        _wpl_txt = f"({format_wpl(*_ah_counts)})"
                        if _ah_conf is not None:
                            _wpl_txt += f" conf segmen {_ah_conf:.0%}"
                    if odds_ah is not None and not pd.isna(odds_ah) and float(odds_ah) > 0:
                        lines.append(f"AH (TARUHAN {pred_ah}{line_txt} @{float(odds_ah):.2f} - Rp{int(float(stake_ah)):,}){_wpl_txt}")
                    else:
                        lines.append(f"AH (TARUHAN {pred_ah}{line_txt} - Rp{int(float(stake_ah)):,}){_wpl_txt}")
                elif pred_ah == 'NO BET' or (
                        not pred_ah
                        and str(row.get('ah_no_bet_reason') or '')
                        == 'incomplete_data'):
                    lines.append(ah_no_bet_text(row))

                rec_btts = row.get('recommendation_btts')
                stake_btts = row.get('stake_btts')
                if rec_btts and rec_btts != 'NO BET' and stake_btts is not None and float(stake_btts) > 0:
                    odds_col = 'market_odds_btts_yes' if rec_btts == 'YES' else 'market_odds_btts_no'
                    odds_btts = row.get(odds_col)
                    if odds_btts is not None and not pd.isna(odds_btts) and float(odds_btts) > 0:
                        lines.append(f"BTTS (TARUHAN {rec_btts} @{float(odds_btts):.2f} - Rp{int(float(stake_btts)):,})")
                    else:
                        lines.append(f"BTTS (TARUHAN {rec_btts} - Rp{int(float(stake_btts)):,})")
                elif rec_btts == 'NO BET':
                    # BTTS tetap disimpan sebagai data: tampilkan persentase
                    # model Yes/No sebagai info.
                    _pb = row.get('prob_btts')
                    if _pb is not None and not pd.isna(_pb):
                        _pb = float(_pb)
                        lines.append(f"BTTS (NO BET — Yes {_pb:.0%} / No {1 - _pb:.0%})")
                    else:
                        lines.append("BTTS (NO BET)")

                # Correct Score: taruhan bila stake > 0; bila CS dijeda,
                # top-3 skor tampil sebagai info (tanpa stake) lewat
                # format_cs_top_info: probabilitas/EV mentah utama,
                # bobot AH/OU terpisah, label sesuai jumlah skor.
                _cs_bet = False
                for i in range(1, 4):
                    score_str = row.get(f'cs_score_{i}')
                    odds_cs = _safe_float(row.get(f'cs_odds_{i}'))
                    stake_cs = _safe_float(row.get(f'cs_stake_{i}'))
                    if score_str and odds_cs and stake_cs and stake_cs > 0:
                        _cs_bet = True
                        lines.append(f"CS{i} (TARUHAN CS {score_str} @{odds_cs:.2f} - Rp{int(stake_cs):,})")
                if not _cs_bet:
                    _cs_line = format_cs_top_info(row)
                    if _cs_line:
                        lines.append(_cs_line)

                for _market in ('ou', 'ah'):
                    _cc_text = confidence_calibration_text(row, _market)
                    if _cc_text:
                        lines.append(_cc_text)
                if format_opposite_ah_text is not None:
                    _opp_text = format_opposite_ah_text(row)
                    if _opp_text:
                        lines.append(_opp_text)

                if lines:
                    for line in lines:
                        st.markdown(f"<p style='margin:2px 0;'>{safe_html(line)}</p>", unsafe_allow_html=True)
                else:
                    st.markdown("<p>Belum ada rekomendasi.</p>", unsafe_allow_html=True)
                render_shadow_line(row)
                # Keterangan tambahan bila ada pasar yang di-veto coherence
                # (mis. 1X2 bertentangan dengan top-3 Correct Score) — jangan
                # hanya tampil "NO BET" tanpa alasan.
                coh = row.get('coherence_reason')
                if isinstance(coh, str) and coh.strip() and coh != "Data skor tidak tersedia untuk coherence check.":
                    st.markdown(
                        f"<p style='margin:2px 0; color:#f59e0b;'>⚠️ Alasan NO BET: {safe_html(coh)}</p>",
                        unsafe_allow_html=True
                    )
                st.markdown("---")

                def _get_initial(val):
                    if pd.isna(val) or val is None: return None
                    try: return int(float(val))
                    except: return None

                init_ht_h = _get_initial(row.get('home_ht_goals'))
                init_ht_a = _get_initial(row.get('away_ht_goals'))
                init_ft_h = _get_initial(row.get('home_goals'))
                init_ft_a = _get_initial(row.get('away_goals'))

                c1,c2 = st.columns(2)
                with c1: ht_h = st.number_input("HT Home", value=init_ht_h, key=f"hth_{match_uid}", min_value=0, step=1)
                with c2: ht_a = st.number_input("HT Away", value=init_ht_a, key=f"hta_{match_uid}", min_value=0, step=1)
                c3,c4 = st.columns(2)
                with c3: ft_h = st.number_input("FT Home", value=init_ft_h, key=f"fth_{match_uid}", min_value=0, step=1)
                with c4: ft_a = st.number_input("FT Away", value=init_ft_a, key=f"fta_{match_uid}", min_value=0, step=1)

                # Closing odds OU/AH/1X2 untuk CLV. Default KOSONG (0):
                # kosong berarti tidak ada data, bukan CLV 0. Jangan isi
                # dari odds upload. CLV hanya dihitung bila garis closing
                # sama dengan garis taruhan.
                st.markdown("**Closing odds (untuk CLV)** — isi hanya dari record prematch terakhir sebelum kickoff. Kosong = tidak ada data.")
                def _def_close(col):
                    try:
                        v = float(row.get(col))
                        return v if v > 1.0 else 0.0
                    except (TypeError, ValueError):
                        return 0.0
                def _def_line(col):
                    try:
                        return float(row.get(col))
                    except (TypeError, ValueError):
                        return 0.0
                c5,c6,c7 = st.columns(3)
                with c5: close_ou_line = st.number_input("Close OU Line", value=_def_line('close_ou_line'), key=f"cloul_{match_uid}", step=0.25, format="%.2f")
                with c6: close_o = st.number_input("Close Over", value=_def_close('close_over_odds'), key=f"clo_{match_uid}", min_value=0.0, step=0.01, format="%.2f")
                with c7: close_u = st.number_input("Close Under", value=_def_close('close_under_odds'), key=f"clu_{match_uid}", min_value=0.0, step=0.01, format="%.2f")
                c8,c9,c10 = st.columns(3)
                with c8: close_ah_line = st.number_input("Close AH Line (internal)", value=_def_line('close_ah_line_internal'), key=f"clahl_{match_uid}", step=0.25, format="%.2f")
                with c9: close_ah_home = st.number_input("Close AH Home", value=_def_close('close_ah_home_odds'), key=f"clahh_{match_uid}", min_value=0.0, step=0.01, format="%.2f")
                with c10: close_ah_away = st.number_input("Close AH Away", value=_def_close('close_ah_away_odds'), key=f"claha_{match_uid}", min_value=0.0, step=0.01, format="%.2f")
                c11,c12,c13 = st.columns(3)
                with c11: close_1x2_home = st.number_input("Close 1X2 Home", value=_def_close('close_1x2_home_odds'), key=f"cl1h_{match_uid}", min_value=0.0, step=0.01, format="%.2f")
                with c12: close_1x2_draw = st.number_input("Close 1X2 Draw", value=_def_close('close_1x2_draw_odds'), key=f"cl1d_{match_uid}", min_value=0.0, step=0.01, format="%.2f")
                with c13: close_1x2_away = st.number_input("Close 1X2 Away", value=_def_close('close_1x2_away_odds'), key=f"cl1a_{match_uid}", min_value=0.0, step=0.01, format="%.2f")
                closing_source = st.text_input(
                    "Sumber closing odds",
                    value=str(row.get('closing_source') or ''),
                    key=f"clsrc_{match_uid}")
                c14,c15,c16 = st.columns(3)
                with c14: close_ou_record_at = st.text_input("Waktu record closing OU (UTC ISO)", value=str(row.get('close_ou_record_at') or ''), key=f"clout_{match_uid}")
                with c15: close_ah_record_at = st.text_input("Waktu record closing AH (UTC ISO)", value=str(row.get('close_ah_record_at') or ''), key=f"claht_{match_uid}")
                with c16: close_1x2_record_at = st.text_input("Waktu record closing 1X2 (UTC ISO)", value=str(row.get('close_1x2_record_at') or ''), key=f"cl1t_{match_uid}")
                st.caption("Provenance closing OU: raw timestamp + offset zona terverifikasi dikonversi ke UTC eksplisit; kosong tidak dikarang.")
                c17,c18,c19 = st.columns(3)
                with c17: close_ou_record_at_raw = st.text_input("Raw timestamp closing OU", value=str(row.get('close_ou_record_at_raw') or ''), key=f"clouraw_{match_uid}")
                with c18: close_ou_timezone_offset = st.text_input("Offset zona closing OU (menit, mis. 360)", value=str(row.get('close_ou_timezone_offset_minutes') or ''), key=f"clouoff_{match_uid}")
                with c19: close_ou_timezone_verified = st.checkbox("Offset zona closing OU terverifikasi", value=bool(row.get('close_ou_timezone_verified')), key=f"clouver_{match_uid}")
                c20,c21,c22 = st.columns(3)
                with c20: close_ou_source = st.text_input("Source closing OU", value=str(row.get('close_ou_source') or ''), key=f"clousrc_{match_uid}")
                with c21: close_ou_bookmaker = st.text_input("Bookmaker closing OU", value=str(row.get('close_ou_bookmaker') or ''), key=f"cloubm_{match_uid}")
                with c22: close_ou_bookmaker_cid = st.text_input("CID bookmaker closing OU", value=str(row.get('close_ou_bookmaker_cid') or ''), key=f"cloucid_{match_uid}")
                close_ou_record_id = st.text_input("Record ID closing OU", value=str(row.get('close_ou_record_id') or ''), key=f"clourid_{match_uid}")

                processing_key = f"processing_{match_uid}"
                if processing_key not in st.session_state:
                    st.session_state[processing_key] = False

                def _save_callback(match_uid=match_uid):
                    st.session_state[f"processing_{match_uid}"] = True

                if st.button("💾 Save Score", key=f"save_{match_uid}", disabled=st.session_state.get(f"processing_{match_uid}", False), on_click=_save_callback):
                    pass

                if st.session_state.get(f"processing_{match_uid}", False):
                    ht_h_val = int(ht_h or 0); ht_a_val = int(ht_a or 0)
                    ft_h_val = int(ft_h or 0); ft_a_val = int(ft_a or 0)

                    valid, _ = ScoreValidator.validate(row.to_dict(), ht_h_val, ht_a_val, ft_h_val, ft_a_val)
                    df.at[idx,'home_ht_goals'] = ht_h_val
                    df.at[idx,'away_ht_goals'] = ht_a_val
                    df.at[idx,'home_goals'] = ft_h_val
                    df.at[idx,'away_goals'] = ft_a_val

                    if valid:
                        df.at[idx,'prediction_status'] = 'VALIDATED'
                        updated_row = df.loc[idx].to_dict()
                        try:
                            success, message, _ = PendingService.process_settlement(
                                updated_row,
                                ht_h_val, ht_a_val,
                                ft_h_val, ft_a_val,
                                storage,
                                session,
                                closing_odds={
                                    'close_ou_line': float(close_ou_line) if close_o > 1.0 or close_u > 1.0 else None,
                                    'close_over_odds': float(close_o) if close_o > 1.0 else None,
                                    'close_under_odds': float(close_u) if close_u > 1.0 else None,
                                    'close_ah_line_internal': float(close_ah_line) if close_ah_home > 1.0 or close_ah_away > 1.0 else None,
                                    'close_ah_home_odds': float(close_ah_home) if close_ah_home > 1.0 else None,
                                    'close_ah_away_odds': float(close_ah_away) if close_ah_away > 1.0 else None,
                                    'close_1x2_home_odds': float(close_1x2_home) if close_1x2_home > 1.0 else None,
                                    'close_1x2_draw_odds': float(close_1x2_draw) if close_1x2_draw > 1.0 else None,
                                    'close_1x2_away_odds': float(close_1x2_away) if close_1x2_away > 1.0 else None,
                                    'closing_source': closing_source,
                                    'close_ou_record_at': close_ou_record_at,
                                    'close_ah_record_at': close_ah_record_at,
                                    'close_1x2_record_at': close_1x2_record_at,
                                    'close_ou_record_at_raw': close_ou_record_at_raw,
                                    'close_ou_timezone_offset_minutes': close_ou_timezone_offset,
                                    'close_ou_timezone_verified': close_ou_timezone_verified,
                                    'close_ou_source': close_ou_source,
                                    'close_ou_bookmaker': close_ou_bookmaker,
                                    'close_ou_bookmaker_cid': close_ou_bookmaker_cid,
                                    'close_ou_record_id': close_ou_record_id,
                                },
                            )
                            if success:
                                st.success(message)
                            else:
                                st.warning(message)
                        except Exception as e:
                            st.error(f"Terjadi kesalahan saat menyimpan: {e}")
                    else:
                        df.at[idx,'prediction_status'] = 'SCORE_ENTERED'
                        db.save_pending(df)
                        st.warning("Skor disimpan dengan catatan (HT > FT).")

                    st.session_state[processing_key] = False
                    st.rerun()

                with st.expander("🔴 Live Bet (klik untuk buka)"):
                    st.markdown("---")
                    st.subheader("🔴 Live Bet (hanya sesi ini)")
                    lam_total = row.get('expected_goal', 2.5)
                    home_xg = row.get('home_xg', lam_total/2)
                    away_xg = row.get('away_xg', lam_total/2)
                    default_ou = row.get('current_ou', 2.5)
                    default_over_odds = row.get('current_over_odds', 1.8)
                    default_under_odds = row.get('current_under_odds', 1.8)

                    live_menit = st.number_input("Menit berjalan", 0, 120, value=0, key=f"live_menit_{match_uid}")
                    live_home_goals = st.number_input("Skor Home Live", 0, 20, value=0, key=f"live_hg_{match_uid}")
                    live_away_goals = st.number_input("Skor Away Live", 0, 20, value=0, key=f"live_ag_{match_uid}")
                    live_ou = st.number_input("Line Gol Live", step=0.25, value=float(default_ou), key=f"live_ou_{match_uid}")
                    live_over_odds = st.number_input("Odds Over Live", step=0.01, value=float(default_over_odds), key=f"live_o_{match_uid}")
                    live_under_odds = st.number_input("Odds Under Live", step=0.01, value=float(default_under_odds), key=f"live_u_{match_uid}")

                    if st.button("Hitung Rekomendasi Live", key=f"live_btn_{match_uid}"):
                        with st.spinner("Menghitung..."):
                            result_live = calculate_live_recommendation(
                                lam_total=float(lam_total), home_xg=float(home_xg), away_xg=float(away_xg),
                                menit_berjalan=float(live_menit), home_goals_live=int(live_home_goals),
                                away_goals_live=int(live_away_goals), current_ou=float(live_ou),
                                current_over_odds=float(live_over_odds), current_under_odds=float(live_under_odds),
                                storage=storage,
                                # P1-2: pakai kalibrator yang sama dengan prediksi pre-match.
                                calibrate_fn=(predictor._calibrate_fn() if predictor is not None and hasattr(predictor, '_calibrate_fn') else None),
                            )
                            session.set_live_result(match_uid, result_live)

                    if session.get_live_result(match_uid):
                        res = session.get_live_result(match_uid)
                        st.markdown(f"**Rekomendasi:** :{'green' if res['recommendation'] != 'NO BET' else 'red'}[{res['recommendation']}]")
                        st.markdown(f"**EV Over:** {res['ev_over']:+.3f} | **EV Under:** {res['ev_under']:+.3f}")
                        st.markdown(f"**Kelly Over:** {res['kelly_over']:.1%} | **Kelly Under:** {res['kelly_under']:.1%}")
                        st.markdown(f"**BTTS:** {res['btts_pred']} (Yes {res['prob_btts_yes']:.1%} / No {1 - res['prob_btts_yes']:.1%})")

                # Lihat kartu prediksi lengkap — sama seperti tampilan awal
                # saat upload 2 file (OU/AH/BTTS/CS + probabilitas + EV).
                # Summary lengkap disimpan sebagai JSON di kolom summary_json
                # saat Save Pending; entri lama (sebelum fitur ini) tidak
                # punya summary_json dan menampilkan info.
                show_card_uid = st.session_state.get("show_full_card_uid")
                if show_card_uid != match_uid:
                    if st.button("🔍 Lihat Kartu Prediksi Lengkap", key=f"card_{match_uid}"):
                        st.session_state["show_full_card_uid"] = match_uid
                        st.rerun()
                else:
                    card_summary = summary_from_json(row.get('summary_json')) if 'summary_json' in row else None
                    if card_summary is None:
                        # Entri lama tanpa summary_json — bangun ulang kartu
                        # dari baris Pending tersimpan (tanpa upload ulang).
                        card_summary = reconstruct_summary_from_row(row)
                    if card_summary:
                        render_prediction_card(card_summary)
                        # Input odds BTTS (bursa) di kartu ini — agar EV BTTS
                        # bisa dihitung tanpa upload ulang. Probabilitas model
                        # diambil dari summary tersimpan; keputusan memakai
                        # evaluate_btts_filter yang sama seperti saat upload.
                        _pb = card_summary.get('prob_btts')
                        if _pb and 0 < _pb < 1:
                            _fair_yes = 1.0 / _pb
                            _fair_no = 1.0 / (1.0 - _pb)
                            st.caption(
                                f"📊 BTTS model prob {_pb:.0%} — fair odds Yes {_fair_yes:.2f} / No {_fair_no:.2f}. "
                                f"Masukkan odds BTTS dari bursa Anda agar EV bisa dihitung."
                            )
                            _cur_yes = card_summary.get('market_odds_btts_yes') or 0.0
                            _cur_no = card_summary.get('market_odds_btts_no') or 0.0
                            _c_yes, _c_no = st.columns(2)
                            with _c_yes:
                                _p_yes = st.number_input(
                                    "Odds BTTS Yes (bursa)", min_value=0.0,
                                    value=float(_cur_yes), step=0.01,
                                    key=f"pend_btts_yes_{match_uid}",
                                )
                            with _c_no:
                                _p_no = st.number_input(
                                    "Odds BTTS No (bursa)", min_value=0.0,
                                    value=float(_cur_no), step=0.01,
                                    key=f"pend_btts_no_{match_uid}",
                                )
                            if _p_yes and _p_yes > 1 and _p_no and _p_no > 1:
                                _ev_yes = _pb * _p_yes - 1
                                _ev_no = (1.0 - _pb) * _p_no - 1
                                _dec = evaluate_btts_filter(_pb, _p_yes, _p_no, _ev_yes, _ev_no)
                                _rec = _dec['recommendation']
                                # BTTS DIJEDA (2026-12-06): odds & EV tetap
                                # disimpan sebagai info, tapi tidak ada taruhan.
                                if not BTTS_BETTING_ENABLED:
                                    _rec = "NO BET"
                                if _rec in {'YES', 'NO'}:
                                    _odds_stake = _p_yes if _rec == 'YES' else _p_no
                                    _stake = round_stake(100000.0 / (_odds_stake - 1))
                                else:
                                    _stake = 0.0
                                st.markdown(
                                    f"**BTTS:** :{'green' if _rec != 'NO BET' else 'red'}[{_rec}] "
                                    f"| EV Yes {_ev_yes:+.3f} | EV No {_ev_no:+.3f} | Stake Rp{_stake:,.0f}"
                                )
                                if _dec.get('reason'):
                                    st.caption(f"Alasan: {_dec['reason']}")
                                if st.button("💾 Simpan Odds BTTS ke Pending", key=f"savebtts_{match_uid}"):
                                    full_pend = db.load_pending()
                                    if not full_pend.empty and 'match_uid' in full_pend.columns:
                                        _idxs = full_pend.index[full_pend['match_uid'] == match_uid].tolist()
                                        if _idxs:
                                            _idx = _idxs[0]
                                            full_pend.at[_idx, 'market_odds_btts_yes'] = float(_p_yes)
                                            full_pend.at[_idx, 'market_odds_btts_no'] = float(_p_no)
                                            full_pend.at[_idx, 'ev_btts_yes'] = _ev_yes
                                            full_pend.at[_idx, 'ev_btts_no'] = _ev_no
                                            full_pend.at[_idx, 'recommendation_btts'] = _rec
                                            full_pend.at[_idx, 'stake_btts'] = _stake
                                            full_pend.at[_idx, 'recommendation_btts_raw'] = _rec
                                            full_pend.at[_idx, 'stake_btts_raw'] = _stake
                                            full_pend.at[_idx, 'btts_filter_reason'] = _dec.get('reason')
                                            full_pend.at[_idx, 'btts_filtered'] = bool(_dec.get('filtered'))
                                            # Bangun (ulang) summary_json dari baris
                                            # yang sudah diperbarui, agar kartu
                                            # menampilkan keputusan BTTS baru saat
                                            # dibuka lagi. Ini juga mengisi
                                            # summary_json untuk entri lama yang
                                            # belum punya.
                                            _sj = reconstruct_summary_from_row(full_pend.loc[_idx].to_dict())
                                            if _sj is not None:
                                                full_pend.at[_idx, 'summary_json'] = summary_to_json(_sj)
                                            db.save_pending(full_pend)
                                            st.success(f"Odds BTTS tersimpan — BTTS {_rec} (EV Yes {_ev_yes:+.3f} / EV No {_ev_no:+.3f}).")
                                    st.rerun()
                            else:
                                st.caption("Isi kedua odds (Yes dan No, > 1) untuk menghitung EV.")
                        else:
                            st.caption("BTTS tidak tersedia untuk entri ini (probabilitas model tidak tersimpan).")
                    else:
                        st.info("Kartu prediksi lengkap tidak tersedia untuk entri ini (data tersimpan tidak cukup untuk membangun ulang kartu — upload ulang untuk melihat kartu lengkap).")
                    if st.button("Tutup Kartu", key=f"closecard_{match_uid}"):
                        st.session_state["show_full_card_uid"] = None
                        st.rerun()

                # Hapus entri pending (mis. entri NO BET lama yang mau di-upload
                # ulang dengan prediksi baru). Muat ulang data penuh agar filter
                # tampilan (status/liga/confidence) tidak ikut menghapus baris lain.
                if st.button("🗑️ Hapus entri ini dari Pending", key=f"del_{match_uid}"):
                    full_pend = db.load_pending()
                    if not full_pend.empty and 'match_uid' in full_pend.columns:
                        full_pend = full_pend[full_pend['match_uid'] != match_uid]
                        db.save_pending(full_pend)
                        st.success(f"Entri {home_safe} vs {away_safe} dihapus dari Pending.")
                    st.rerun()


def load_settlement_baseline():
    """Muat baseline backtest 109 match (baseline_109.json).

    Baseline: 109 match AH-lengkap (Apr–Sep 2026, dataset seragam),
    AH+OU dihitung ulang dari model (backtest, logika Des 2026).
    Mengembalikan dict baseline atau None bila file tidak ada/rusak.
    """
    path = BASE_DIR / "baseline_109.json"
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or "total_profit" not in data:
            return None
        return data
    except (OSError, ValueError):
        return None


def format_kickoff_wib(kickoff_raw):
    """Format jam kickoff (WIB) untuk judul kartu Pending.

    kickoff_time tersimpan sudah dalam WIB (format 'YYYY-MM-DD HH:MM').
    Selalu '06 Dec 2026 18:30 WIB' agar match live hari ini tetap
    mempunyai tanggal kickoff yang jelas.
    Mengembalikan None bila tidak bisa diparse.
    """
    if kickoff_raw is None or pd.isna(kickoff_raw):
        return None
    try:
        ts = pd.to_datetime(str(kickoff_raw).strip(), errors='coerce')
    except (TypeError, ValueError):
        return None
    if ts is pd.NaT:
        return None
    # Tanggal selalu ditampilkan, termasuk match live hari ini, agar
    # kartu Pending tidak hanya terbaca jam tanpa konteks tanggal.
    return ts.strftime('%d %b %Y %H:%M WIB')


def is_likely_live(kickoff_raw):
    """True bila match kemungkinan sedang berjalan (WIB).

    Heuristik: sekarang berada di antara kickoff dan kickoff + 2 jam
    (durasi match + jeda). Bukan status live resmi — hanya penanda
    supaya Ery tahu mana yang sudah kick-off.
    """
    if kickoff_raw is None or pd.isna(kickoff_raw):
        return False
    try:
        ts = pd.to_datetime(str(kickoff_raw).strip(), errors='coerce')
    except (TypeError, ValueError):
        return False
    if ts is pd.NaT:
        return False
    now_wib = datetime.now(timezone(timedelta(hours=7))).replace(tzinfo=None)
    return ts <= now_wib <= ts + timedelta(hours=2)



# --- Tampilan informasi seragam (22 Des 2026, permintaan Ery) ---
# Satu komponen ringkasan untuk Settlement/1X2/OU/AH/BTTS/OU HT.
# Modul hilang saat partial redeploy = kartu tidak tampil, tab
# lama tetap jalan (fail-open tampilan).
try:
    from services.info_summary import (
        aggregate_info_summary as _aggregate_info_summary,
        render_info_summary as _render_info_summary,
    )
except Exception as _exc:
    _record_local_import_error('services.info_summary', _exc)
    _aggregate_info_summary = None
    _render_info_summary = None

# Label riwayat harian tanpa Rp0 (22 Des 2026): grup per tanggal
# kickoff WIB, ROI/W/P/L hanya taruhan match tanggal KO itu.
try:
    from services.history_label import (
        daily_history_label as _daily_history_label,
        kickoff_wib_date as _kickoff_wib_date,
    )
    from services.info_summary import daily_bets as _daily_bets
except Exception:
    _daily_history_label = None
    _kickoff_wib_date = None
    _daily_bets = None


def _wib_today():
    return datetime.now(timezone(timedelta(hours=7))).date()


def _ko_tanggal_series(df):
    """Tanggal kickoff WIB per baris; None bila tidak terbaca.

    Modul label hilang (partial redeploy) = fallback tanggal
    settlement lama agar riwayat tetap tampil.
    """
    if _kickoff_wib_date is not None and 'kickoff_time' in df.columns:
        return df.apply(
            lambda r: _kickoff_wib_date(r.to_dict()), axis=1)
    if 'settlement_dt' in df.columns:
        return df['settlement_dt'].dt.date
    return pd.Series([None] * len(df), index=df.index)


def _daily_label(label, group, market, baseline_uids=()):
    if _daily_history_label is None or _daily_bets is None:
        return f"▼ {label} ({len(group)} pertandingan)"
    try:
        cats, profit = _daily_bets(
            group.to_dict('records'), market, baseline_uids)
        return "▼ " + _daily_history_label(
            label, len(group), cats, profit)
    except Exception:
        return f"▼ {label} ({len(group)} pertandingan)"


def _daily_caption():
    st.caption(
        "Label per tanggal kickoff WIB; W/P/L dan ROI hanya dari "
        "taruhan Paper flat Rp100.000 match tanggal kickoff itu. "
        "Match NO BET masuk hitungan pertandingan, bukan W/P/L.")


def _render_info_cards(raw, markets):
    if _aggregate_info_summary is None or _render_info_summary is None:
        return
    try:
        fingerprint = (
            len(raw),
            str(raw.get('settlement_time', pd.Series(dtype=str)).max()),
            float(pd.to_numeric(raw.get('home_goals', 0),
                                errors='coerce').fillna(0).sum()),
            float(pd.to_numeric(raw.get('away_goals', 0),
                                errors='coerce').fillna(0).sum()),
        )
        cache = st.session_state.get('_info_summary_cache')
        if not cache or cache[0] != fingerprint:
            summary = _aggregate_info_summary(
                raw.to_dict('records'),
                baseline_uids=_baseline_uids_local())
            st.session_state['_info_summary_cache'] = (fingerprint, summary)
        else:
            summary = cache[1]
        for market in markets:
            _render_info_summary(st, summary, market)
    except Exception:
        st.caption('Ringkasan informasi belum tersedia.')


def render_ou_ht_history(session: SessionManager, storage: StorageProvider):
    st.subheader("⏱️ OU HT")
    st.caption(
        "Belum ada pilihan sisi OU HT tercatat; kartu di bawah "
        "hipotetis Over garis sharp complete dan Over 0,5 HT, "
        "label Paper kecil, bukan keputusan utama.")
    raw, _load_err = _load_history_df(storage)
    if raw.empty:
        if _load_err is not None:
            st.warning(
                "Gagal memuat history OU HT dari storage "
                f"({type(_load_err).__name__}).")
        else:
            st.info("Belum ada data history OU HT.")
        return
    _render_info_cards(raw, ['ou_ht', 'ou_ht05'])

CURRENT_DATASET_START = "2026-12-04"


def _load_history_df(storage):
    """Muat history dengan retry sekali; kembalikan (df, error|None).

    Perbaikan tab OU "Belum ada data" (2026-12-14): kegagalan fetch
    sesaat dulu ditelan bare-except menjadi DataFrame kosong sehingga
    tab OU tampak kosong padahal Settlement mencatat ratusan taruhan.
    Pemanggil wajib membedakan error load dari history benar-benar
    kosong. Simetris untuk tab OU, AH, dan Settlement.
    """
    last_exc = None
    for _attempt in range(2):
        try:
            return storage.load_dataframe(ResourceRegistry.HISTORY), None
        except Exception as exc:  # noqa: BLE001 - dilaporkan ke UI
            last_exc = exc
    return pd.DataFrame(), last_exc


def compute_settlement_totals(history_df, exclude_uids=None, start_date=None):
    """Total akumulasi profit AH + OU dari match yang sudah settle.

    Dipakai tab Settlement (2026-12-06, permintaan Ery): total gabungan
    AH + OU — dua pasar yang kini dipertaruhkan — beserta rincian tiap
    pasar dan jumlah match. exclude_uids: match_uid yang dilewati
    (dipakai untuk menghindari double-counting dengan baseline 109).
    Mengembalikan dict: n_matches, n_ah_bets, ah_profit, n_ou_bets,
    ou_profit, total_profit.
    """
    empty = {
        'n_matches': 0, 'n_ah_bets': 0, 'ah_profit': 0.0,
        'n_ou_bets': 0, 'ou_profit': 0.0, 'total_profit': 0.0,
    }
    if history_df is None or history_df.empty:
        return empty
    df = history_df.copy()
    if exclude_uids and 'match_uid' in df.columns:
        df = df[~df['match_uid'].astype(str).isin({str(u) for u in exclude_uids})]
    if 'settlement_time' in df.columns:
        df['_dt'] = pd.to_datetime(df['settlement_time'], errors='coerce')
        df = df.dropna(subset=['_dt'])
        if start_date:
            df = df[df['_dt'] >= pd.Timestamp(start_date)]
    n_matches = len(df)
    if n_matches == 0:
        return empty

    # --- AH: profit_ah tersimpan dipakai; bila belum ada, hitung settle_ah.
    ah_profit = 0.0
    n_ah_bets = 0
    if 'prediction_ah' in df.columns:
        for _, row in df.iterrows():
            pred = str(row.get('prediction_ah', '')).strip().upper()
            if pred not in ('HOME', 'AWAY'):
                continue
            try:
                stake = float(row.get('stake_ah', 0) or 0)
            except (TypeError, ValueError):
                stake = 0.0
            if stake <= 0:
                continue
            stored = row.get('profit_ah')
            if stored is not None and not pd.isna(stored):
                ah_profit += float(stored)
                n_ah_bets += 1
                continue
            try:
                home_goals = int(row.get('home_goals', 0) or 0)
                away_goals = int(row.get('away_goals', 0) or 0)
                line = float(row.get('ah_line', 0) or 0)
            except (TypeError, ValueError):
                continue
            odds_col = 'ah_home_odds' if pred == 'HOME' else 'ah_away_odds'
            try:
                odds = float(row.get(odds_col, 0) or 0)
            except (TypeError, ValueError):
                odds = 0.0
            if odds <= 1:
                continue
            profit, _result = settle_ah(home_goals, away_goals, line, pred, stake, odds)
            ah_profit += profit
            n_ah_bets += 1

    # --- OU: ProfitCalculator (hanya OU; CS dipisah di cs_profit).
    ou_profit = 0.0
    n_ou_bets = 0
    pc = ProfitCalculator()
    for _, row in df.iterrows():
        rec = str(row.get('recommendation', '')).strip().upper()
        # Baris tanpa catatan taruhan (rec kosong/NaN atau stake NaN)
        # bukan taruhan — lewati (jangan hitung n_ou_bets-nya juga).
        if rec in ('NO BET', 'NAN', ''):
            continue
        stake_raw = row.get('stake', 0)
        if stake_raw is None or (isinstance(stake_raw, float) and stake_raw != stake_raw):
            continue
        try:
            stake = float(stake_raw or 0)
        except (TypeError, ValueError):
            stake = 0.0
        if stake <= 0:
            continue
        profit, _status = pc.calculate(row.to_dict(), 100000)
        ou_profit += profit
        n_ou_bets += 1

    return {
        'n_matches': n_matches, 'n_ah_bets': n_ah_bets, 'ah_profit': ah_profit,
        'n_ou_bets': n_ou_bets, 'ou_profit': ou_profit,
        'total_profit': ah_profit + ou_profit,
    }


def market_accumulated_profit(history_df, market, baseline=None):
    """Akumulasi profit nyata satu pasar, sama dengan tab Settlement.

    Sejak 22 Des 2026 (persetujuan Ery): stake nyata lama dikonversi
    Paper Rp0 dan baseline 109 backtest dikeluarkan dari akumulasi
    nyata, ditampilkan terpisah berlabel backtest/hipotetis. Baris
    baseline di history tetap dikecualikan dari live agar tidak
    dobel. Akumulasi nyata sesudah konversi = Rp0.
    """
    if baseline is None:
        baseline = load_settlement_baseline()
    base_uids = set(baseline.get("match_uids", [])) if baseline else set()
    current = compute_settlement_totals(
        history_df, exclude_uids=base_uids,
        start_date=CURRENT_DATASET_START)
    return current[f"{market}_profit"]


def settled_match_count_7d(history_df, today=None):
    """Jumlah match settle 7 hari terakhir, definisi sama di tab AH/OU.

    Semua baris history dengan settlement_time valid dalam rentang,
    termasuk match lama yang belum punya prediction_ah. Sebelumnya tab
    AH hanya menghitung baris ber-prediction_ah (185) sedangkan tab OU
    menghitung semua match settle (201) untuk periode yang sama.
    """
    if history_df is None or history_df.empty:
        return 0
    if 'settlement_time' not in history_df.columns:
        return 0
    hari_ini = today or datetime.now().date()
    start_date = hari_ini - timedelta(days=6)
    tanggal = pd.to_datetime(
        history_df['settlement_time'], errors='coerce'
    ).dt.date
    return int(((tanggal >= start_date) & (tanggal <= hari_ini)).sum())


def cumulative_profit_series(history_df, baseline=None):
    """Deret kumulatif profit nyata AH/OU dataset seragam.

    Baseline 109 backtest tidak masuk deret sejak 22 Des 2026
    (ditampilkan terpisah); deret mulai dari Rp0 dan sesudah
    konversi stake lama menjadi Paper tetap Rp0.
    """
    if baseline is None:
        baseline = load_settlement_baseline()
    base_ah = 0.0
    base_ou = 0.0
    rows = [{
        "Waktu": pd.Timestamp(CURRENT_DATASET_START) - pd.DateOffset(days=1),
        "AH": base_ah,
        "OU": base_ou,
        "Total AH+OU": base_ah + base_ou,
    }]
    if history_df is None or history_df.empty or "settlement_time" not in history_df.columns:
        return pd.DataFrame(rows).set_index("Waktu")
    df = history_df.copy()
    df["_dt"] = pd.to_datetime(df["settlement_time"], errors="coerce")
    df = df.dropna(subset=["_dt"])
    df = df[df["_dt"] >= pd.Timestamp(CURRENT_DATASET_START)]
    base_uids = set(baseline.get("match_uids", [])) if baseline else set()
    if base_uids and "match_uid" in df.columns:
        df = df[~df["match_uid"].astype(str).isin({str(u) for u in base_uids})]
    df = df.sort_values("_dt")
    for idx in range(len(df)):
        totals = compute_settlement_totals(
            df.iloc[:idx + 1], start_date=CURRENT_DATASET_START)
        ah = base_ah + totals["ah_profit"]
        ou = base_ou + totals["ou_profit"]
        rows.append({
            "Waktu": df.iloc[idx]["_dt"],
            "AH": ah,
            "OU": ou,
            "Total AH+OU": ah + ou,
        })
    return pd.DataFrame(rows).set_index("Waktu")


def cumulative_profit_chart(series):
    """Grafik kumulatif dengan domain rapat mengikuti data aktual.

    st.line_chart membiarkan domain waktu/nilai melebar jauh melampaui
    data (evaluasi 12 Des 2026: sekitar Oct 2026-Feb 2027 dan nilai
    sampai -10 juta), sehingga kurva terkompresi. Plotly di sini
    membatasi sumbu ke rentang series + padding wajar dan membulatkan
    tooltip ke Rupiah penuh.
    """
    melted = series.reset_index().melt(
        id_vars='Waktu', value_vars=['AH', 'OU', 'Total AH+OU'],
        var_name='Pasar', value_name='Profit kumulatif')
    x_min = pd.Timestamp(series.index.min())
    x_max = pd.Timestamp(series.index.max())
    x_pad = pd.Timedelta(seconds=max((x_max - x_min).total_seconds() * 0.03, 12 * 3600))
    y_min = min(float(series.min().min()), 0.0)
    y_max = max(float(series.max().max()), 0.0)
    y_pad = max((y_max - y_min) * 0.10, 100000.0)
    fig = px.line(
        melted, x='Waktu', y='Profit kumulatif', color='Pasar',
        range_x=[(x_min - x_pad).isoformat(), (x_max + x_pad).isoformat()],
        range_y=[y_min - y_pad, y_max + y_pad],
    )
    fig.update_traces(
        hovertemplate='%{x|%d %b %Y %H:%M}<br>%{fullData.name}: '
                      'Rp %{y:+,.0f}<extra></extra>')
    fig.update_layout(
        xaxis_title='Waktu settlement (UTC)',
        yaxis_title='Profit kumulatif (Rp)',
        yaxis_tickformat=',.0f',
        margin=dict(l=10, r=10, t=10, b=10),
    )
    return fig


def format_no_bet_status(verdict):
    """Label NO BET eksplisit; verdict kosong tetap NO BET."""
    verdict = str(verdict or '').strip().upper()
    if verdict == 'BENAR':
        return 'NO BET ✓ BENAR'
    if verdict == 'SALAH':
        return 'NO BET ✗ SALAH'
    if verdict == 'PUSH':
        return 'NO BET — PUSH'
    return 'NO BET'


def paper_history_bg(result):
    """Warna indikator hasil Paper/NO BET stake nyata Rp0 di History.

    Stake 0 bukan berarti hasil tidak dinilai: kartu Paper memakai
    warna menang/kalah/push yang sama jelasnya dengan taruhan
    ber-stake (helper bersama services.outcome_colors), dari hasil
    paper hipotetis (FULL/HALF WIN/LOSE, PUSH) atau verdict NO BET
    (BENAR/SALAH/PUSH). Hasil tidak diketahui tetap abu-abu; warna
    tidak mengubah profit nyata/stake/keputusan.
    """
    return outcome_bg(result)


def render_shadow_line(row):
    """Baris ringkas shadow htbtts_*/ls_* per match, fail-open.

    Warna hasil win/half/push/lose sesudah settle, abu-abu sebelum
    settle; incomplete tampil dengan alasan. Murni tampilan field
    tersimpan, tidak mengubah keputusan/stake/gate.
    """
    try:
        found = shadow_line(row)
        if not found:
            return
        text, label = found
        bg = outcome_bg(label) if label else "#334155"
        st.markdown(
            f"<div style='background-color:{bg}; padding:6px 8px; "
            f"border-radius:8px; margin:4px 0; color:white;'>"
            f"{safe_html(text)}</div>", unsafe_allow_html=True)
    except Exception:
        return

def learning_csv_bytes(frame):
    """CSV UTF-8 BOM dari tabel Learning; kosong -> bytes kosong."""
    if frame is None:
        return b""
    df = frame if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)
    if df.empty:
        return b""
    return df.to_csv(index=False).encode("utf-8-sig")


def learning_zip_bytes(tables):
    """ZIP berisi CSV tabel Learning; kosong -> bytes kosong.

    tables: dict nama file -> bytes CSV atau DataFrame. Nama file
    duplikat diberi sufiks -2, -3, dst. Isi ZIP dicatat di
    _isi-zip.txt supaya Ery bisa memeriksa kelengkapannya.
    """
    items = []
    seen = {}
    for filename, value in (tables or {}).items():
        data = value if isinstance(value, (bytes, bytearray)) \
            else learning_csv_bytes(value)
        if not data:
            continue
        name = str(filename or "learning-tabel.csv")
        if name in seen:
            seen[name] += 1
            stem, dot, ext = name.rpartition(".")
            name = f"{stem}-{seen[name]}.{ext}" if dot else f"{name}-{seen[name]}"
        else:
            seen[name] = 1
        items.append((name, bytes(data)))
    if not items:
        return b""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in items:
            zf.writestr(name, data)
        zf.writestr("_isi-zip.txt",
                    "Isi ZIP tabel Learning:\n"
                    + "\n".join(name for name, _ in items) + "\n")
    return buf.getvalue()


def _register_learning_table(filename, data):
    """Catat CSV tabel Learning sesi ini untuk unduh ZIP sekaligus.

    Fail open: session_state tidak tersedia (test/partial redeploy)
    tidak boleh menjatuhkan tab Learning.
    """
    try:
        tables = st.session_state.setdefault("learning_zip_tables", {})
        tables[filename] = data
    except Exception:
        pass


def render_learning_csv_download(label, frame, filename, key):
    """Tombol unduh CSV tabel Learning; gagal tampil tidak menjatuhkan tab."""
    try:
        data = learning_csv_bytes(frame)
        if not data:
            return False
        _register_learning_table(filename, data)
        st.download_button(label, data=data, file_name=filename,
                           mime="text/csv", key=key)
        return True
    except Exception:
        st.caption("Unduhan CSV tabel ini belum tersedia pada deploy ini.")
        return False


def _learning_raw_csv_bytes(frame):
    """CSV data tersimpan apa adanya; 0 baris tetap membawa header."""
    if frame is None:
        return b""
    df = frame if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)
    if len(df.columns) == 0:
        return b""
    return df.to_csv(index=False).encode("utf-8-sig")


def _learning_clv_tables(hist):
    """Ringkasan CLV dari kolom tersimpan, tanpa render evaluator.

    CLV mentah dari kolom clv_ou/clv_ah; CLV disesuaikan garis
    dihitung sekali per baris untuk kedua pasar (bukan dua loop
    evaluator). Gagal di satu bagian tidak menggagalkan ZIP.
    """
    tables = {}
    if hist is None or not isinstance(hist, pd.DataFrame) or hist.empty:
        return tables
    try:
        rows = []
        for label, col, fallback in (
                ("OU", "clv_ou", "clv"), ("AH", "clv_ah", None)):
            series_col = col if col in hist.columns else fallback
            if not series_col or series_col not in hist.columns:
                continue
            values = pd.to_numeric(hist[series_col],
                                   errors="coerce").dropna()
            if not values.empty:
                rows.append({
                    "Pasar": label,
                    "Taruhan dengan CLV": len(values),
                    "Rata-rata CLV": float(values.mean()),
                    "CLV positif": float((values > 0).mean()),
                })
        if rows:
            tables["learning-clv.csv"] = learning_csv_bytes(
                pd.DataFrame(rows))
    except Exception:
        pass
    try:
        if clv_adjusted is not None:
            agg = {m: {"vals": [], "same": [], "base": [], "diff": [],
                       "qualities": {}} for m in ("ou", "ah")}
            for _rowd in hist.to_dict("records"):
                # Normalisasi NaN timestamp baris lama, sama seperti
                # evaluator utama: fallback ke close_*_record_at.
                for _m in ("ou", "ah"):
                    _utc = _rowd.get(f"close_{_m}_record_at_utc")
                    if _utc is None or (isinstance(_utc, float)
                                        and _utc != _utc) or (
                            isinstance(_utc, str) and _utc.strip()
                            .lower() in ("", "nan", "none", "nat")):
                        _rowd[f"close_{_m}_record_at_utc"] = \
                            _rowd.get(f"close_{_m}_record_at")
                _adj = clv_adjusted(_rowd)
                for _m in ("ou", "ah"):
                    _q = _adj.get(f"close_quality_{_m}")
                    _a = agg[_m]
                    _a["qualities"][_q] = _a["qualities"].get(_q, 0) + 1
                    if _q != "valid":
                        continue
                    for _src, _dst in (
                            (f"clv_adj_{_m}", "vals"),
                            (f"clv_same_line_{_m}", "same"),
                            (f"clv_baseline_margin_{_m}", "base"),
                            (f"clv_adj_minus_baseline_{_m}", "diff")):
                        if _adj.get(_src) is not None:
                            _a[_dst].append(_adj[_src])

            def _mean(values):
                return float(sum(values) / len(values)) if values else None

            tables["learning-clv-disesuaikan-garis.csv"] = \
                learning_csv_bytes(pd.DataFrame([{
                    "Pasar": _m.upper(),
                    "CLV same-line n (valid)": len(agg[_m]["same"]),
                    "CLV same-line": _mean(agg[_m]["same"]),
                    "CLV disesuaikan garis n (valid)": len(agg[_m]["vals"]),
                    "CLV disesuaikan garis": _mean(agg[_m]["vals"]),
                    "Baseline margin n": len(agg[_m]["base"]),
                    "Baseline margin": _mean(agg[_m]["base"]),
                    "CLV adj - baseline": _mean(agg[_m]["diff"]),
                    "close_quality": str(agg[_m]["qualities"]),
                } for _m in ("ou", "ah")]))
    except Exception:
        pass
    return tables


def build_learning_zip_tables(storage, session_tables=None):
    """Isi ZIP Learning dari data tersimpan, tanpa evaluator berat.

    Berisi data mentah tersimpan (history/pending/dataset, superset
    informasi tabel evaluator untuk dianalisis offline), registri
    shadow, ringkasan CLV dari kolom tersimpan, dan tabel evaluator
    yang kebetulan sudah dibuka pada sesi ini. Setiap sumber gagal
    sendiri-sendiri (fail open); keputusan/stake/data tidak berubah.
    """
    tables = {}
    hist = None
    if storage is not None:
        for filename, resource in (
                ("data-history.csv", ResourceRegistry.HISTORY),
                ("data-pending.csv", ResourceRegistry.PENDING),
                ("data-dataset-with-goal.csv",
                 ResourceRegistry.DATASET_WITH_GOAL)):
            try:
                frame = storage.load_dataframe(resource)
            except Exception:
                continue
            if filename == "data-history.csv":
                hist = frame
            data = _learning_raw_csv_bytes(frame)
            if data:
                tables[filename] = data
    try:
        if SHADOW_REGISTRY:
            tables["learning-registri-shadow.csv"] = learning_csv_bytes(
                pd.DataFrame([{
                    "Shadow": r["shadow"],
                    "Beku": r["freeze_date"],
                    "Metrik utama": r["primary_metric"],
                    "Gerbang sekunder": r["secondary_gates"],
                    "Sampel minimum": r["min_sample"],
                    "Hipotesis": r["hypotheses"],
                    "Peran": r.get("role", "eksploratori"),
                    "Multiplisitas": r.get("multiplicity", ""),
                    "Holm alpha keluarga": r["holm_alpha_family"],
                } for r in SHADOW_REGISTRY]))
    except Exception:
        pass
    tables.update(_learning_clv_tables(hist))
    # Tabel evaluator yang sudah dibuka sesi ini ikut, menimpa
    # ringkasan sejenis agar versi tampil yang dipakai.
    for filename, data in (session_tables or {}).items():
        if data:
            tables[filename] = data
    tables["_catatan.txt"] = (
        "ZIP Learning dari data tersimpan, tanpa membuka evaluator "
        "berat.\nIsi: data mentah history/pending/dataset, registri "
        "shadow, ringkasan CLV, dan tabel evaluator yang sudah "
        "dibuka pada sesi ini bila ada.\nDaftar file: _isi-zip.txt\n"
    ).encode("utf-8")
    return tables


# Cache proses ZIP Learning: hitung sekali, sesi berikutnya langsung
# unduh. Maksimal basi 10 menit; tombol Perbarui memaksa hitung ulang.
_LEARNING_ZIP_CACHE = {}
_LEARNING_ZIP_TTL_SECS = 600


def _get_learning_zip(storage, session_tables=None, force=False):
    """(bytes ZIP, jumlah CSV) dari cache proses atau hitung baru."""
    now = datetime.now(timezone.utc).timestamp()
    cached = _LEARNING_ZIP_CACHE.get("zip")
    if (not force and cached
            and now - cached[0] < _LEARNING_ZIP_TTL_SECS):
        return cached[1], cached[2]
    tables = build_learning_zip_tables(storage, session_tables)
    data = learning_zip_bytes(tables)
    count = sum(1 for name in tables if name.endswith(".csv"))
    if data:
        _LEARNING_ZIP_CACHE["zip"] = (now, data, count)
    return data, count


def render_learning_zip_download(key, storage=None):
    """Tombol unduh semua Learning (ZIP) selalu tampil, tanpa centang.

    Klik pertama menyiapkan ZIP dari data tersimpan (tanpa render
    evaluator berat), lalu tombol unduh muncul pada run yang sama.
    Hasil di-cache proses 10 menit sehingga sesi berikutnya tombol
    unduh langsung tampil; Perbarui memaksa hitung ulang termasuk
    tabel evaluator yang baru dibuka.
    """
    try:
        session_tables = {}
        try:
            session_tables = dict(
                st.session_state.get("learning_zip_tables") or {})
        except Exception:
            session_tables = {}
        now = datetime.now(timezone.utc).timestamp()
        cached = _LEARNING_ZIP_CACHE.get("zip")
        fresh = bool(cached
                     and now - cached[0] < _LEARNING_ZIP_TTL_SECS)
        if not fresh:
            if not st.button(
                    "⬇️ Siapkan unduh semua Learning sekaligus (ZIP)",
                    key=f"{key}_prepare"):
                st.caption(
                    "ZIP disiapkan dari data tersimpan (history/"
                    "pending/dataset, registri, CLV) tanpa membuka "
                    "evaluator berat.")
                return False
            with st.spinner("Menyiapkan ZIP Learning..."):
                data, count = _get_learning_zip(
                    storage, session_tables, force=True)
        else:
            data, count = cached[1], cached[2]
        if not data:
            st.caption("Unduhan ZIP Learning belum tersedia pada deploy ini.")
            return False
        st.download_button(
            f"⬇️ Unduh semua tabel Learning sekaligus (ZIP, {count} CSV)",
            data=data, file_name="learning-semua-tabel.zip",
            mime="application/zip", key=key)
        if st.button("🔄 Perbarui ZIP Learning", key=f"{key}_refresh"):
            with st.spinner("Menyiapkan ZIP Learning..."):
                _get_learning_zip(storage, session_tables, force=True)
            st.caption(
                "ZIP diperbarui dari data tersimpan terbaru; klik "
                "tombol unduh di atas untuk mengambilnya.")
            try:
                st.rerun()
            except Exception:
                pass
        st.caption(
            "ZIP dari data tersimpan + registri + CLV, tanpa membuka "
            "evaluator berat; cache maksimal 10 menit. Daftar file "
            "ada di _isi-zip.txt.")
        return True
    except Exception:
        st.caption("Unduhan ZIP Learning belum tersedia pada deploy ini.")
        return False


def ah_no_bet_text(row):
    """Ringkasan AH NO BET dari field tersimpan; kosong tidak dikarang."""
    side = str(row.get('ah_model_side') or '').strip().upper()
    if side not in ('HOME', 'AWAY'):
        side = ah_top_pick(row if isinstance(row, dict) else row.to_dict()) or ''
    line = _safe_float(row.get('ah_display_line'))
    if line is None and side in ('HOME', 'AWAY'):
        internal = _safe_float(row.get('ah_line'))
        line = display_ah_line(internal, side) if internal is not None else None
    odds = _safe_float(row.get('ah_selected_odds'))
    if odds is None and side in ('HOME', 'AWAY'):
        odds = _safe_float(row.get(
            'ah_home_odds' if side == 'HOME' else 'ah_away_odds'))
    ev = _safe_float(row.get('ah_selected_ev'))
    if ev is None and side in ('HOME', 'AWAY'):
        ev = _safe_float(row.get(
            'ev_ah_home' if side == 'HOME' else 'ev_ah_away'))
    reason = str(row.get('ah_no_bet_reason') or '').strip()
    if side not in ('HOME', 'AWAY'):
        return ('AH (NO BET — data tidak lengkap, stake Rp0)'
                if reason == 'incomplete_data' else 'AH (NO BET)')
    line_txt = f" {line:+.2f}" if line is not None else ''
    odds_txt = f" @{odds:.2f}" if odds is not None and odds > 1 else ''
    ev_txt = f" EV {ev:+.1%}" if ev is not None else ''
    return f"AH (NO BET {side}{line_txt}{odds_txt}{ev_txt}, stake Rp0)"


def ou_no_bet_text(row):
    """Ringkasan OU NO BET dari field tersimpan; kosong tidak dikarang."""
    direction = str(row.get('ou_model_direction') or '').strip().upper()
    if direction not in ('OVER', 'UNDER'):
        pred = str(row.get('prediction') or '').strip().upper()
        direction = ('OVER' if pred.startswith('OVER')
                     else 'UNDER' if pred.startswith('UNDER') else '')
    line = _safe_float(row.get('ou_model_line'))
    if line is None:
        line = _safe_float(row.get('current_ou'))
    odds = _safe_float(row.get('ou_selected_odds'))
    if odds is None and direction in ('OVER', 'UNDER'):
        odds = _safe_float(row.get(
            'ou_over_odds' if direction == 'OVER' else 'ou_under_odds'))
        if odds is None:
            odds = _safe_float(row.get(
                'current_over_odds' if direction == 'OVER'
                else 'current_under_odds'))
    ev = _safe_float(row.get('ou_selected_ev'))
    if ev is None and direction in ('OVER', 'UNDER'):
        ev = _safe_float(row.get(
            'ou_ev_over' if direction == 'OVER' else 'ou_ev_under'))
    if direction not in ('OVER', 'UNDER'):
        return 'OU (NO BET)'
    line_txt = f" {line:.2f}" if line is not None else ''
    odds_txt = f" @{odds:.2f}" if odds is not None and odds > 1 else ''
    ev_txt = f" EV {ev:+.1%}" if ev is not None else ''
    return f"{direction}{line_txt} (NO BET{odds_txt}{ev_txt}, stake Rp0)"


def confidence_calibration_text(row, market):
    """Confidence utama satu pasar; kosong tidak dikarang.

    Match baru: hanya confidence R&D yang tampil (legacy tidak
    ditampilkan). Match lama: label legacy + shadow terkalibrasi
    apa adanya agar era tidak tercampur.
    """
    market = str(market or '').strip().lower()
    if market not in ('ah', 'ou'):
        return ''
    label = market.upper()
    if is_confidence_rd(row):
        rd = main_confidence(row, market)
        if rd is None:
            return f"Blend pasar–model {label} (belum terbukti): -"
        display = confidence_display_text(row, market) or confidence_display_range(rd)
        return (f"Blend pasar–model {label} (belum terbukti): {display} "
                f"(pasar 80% + model 20%; exact tersimpan tidak diubah)")
    production = _safe_float(row.get(f'cc_{market}_confidence_production'))
    shadow = _safe_float(row.get(f'cc_{market}_confidence_shadow'))
    if production is None and shadow is None:
        return ''
    production_txt = f"{production:.0%}" if production is not None else '-'
    shadow_txt = f"{shadow:.0%}" if shadow is not None else '-'
    return (f"Confidence {label} (legacy): {production_txt} · "
            f"shadow terkalibrasi {shadow_txt}")


def _confidence_pending_fallback(pending_df):
    """Ringkasan snapshot Pending bila evaluator lama ter-cache.

    Redeploy Streamlit tidak atomik: app.py baru dapat berjalan dengan
    services.confidence_calibration_shadow lama yang hanya menerima
    history. Fallback ini hanya menghitung/mendaftar Pending; metrik
    settle tetap berasal dari evaluator lama.
    """
    result = {
        market: {
            'pending_n': 0, 'pending_active': 0, 'pending_no_bet': 0,
            'pending_unknown': 0, 'pending_matches': [],
        }
        for market in ('ah', 'ou')
    }
    if pending_df is None or getattr(pending_df, 'empty', True):
        return result
    if 'cc_version' not in getattr(pending_df, 'columns', []):
        return result
    seen = {market: set() for market in result}
    for _, row in pending_df.iterrows():
        if str(row.get('cc_version') or '').strip() != (
                'confidence-calibration-shadow-v1'):
            continue
        home = str(row.get('home_team') or '').strip()
        away = str(row.get('away_team') or '').strip()
        uid = str(row.get('match_uid') or '').strip()
        match = f'{home} vs {away}' if home and away else (
            uid or 'Match tanpa nama')
        for market in ('ah', 'ou'):
            side = str(row.get(f'cc_{market}_side') or '').strip().upper()
            valid = ('HOME', 'AWAY') if market == 'ah' else ('OVER', 'UNDER')
            line = _safe_float(row.get(f'cc_{market}_line'))
            if side not in valid or line is None:
                continue
            identity = uid or f'{match}|{row.get("kickoff_time") or ""}'
            if identity in seen[market]:
                continue
            seen[market].add(identity)
            raw_active = row.get(f'cc_{market}_active')
            stake = _safe_float(row.get(f'cc_{market}_stake'))
            if isinstance(raw_active, bool):
                active = raw_active
            elif str(raw_active).strip().lower() in (
                    'true', '1', 'yes', 'aktif', 'active'):
                active = True
            elif str(raw_active).strip().lower() in (
                    'false', '0', 'no', 'no bet', 'nobet'):
                active = False
            elif stake is not None:
                active = stake > 0
            else:
                active = None
            entry = {
                'match': match,
                'kickoff_time': row.get('kickoff_time'),
                'side': side,
                'line': line,
                'display_line': _safe_float(
                    row.get(f'cc_{market}_display_line')),
                'active': active,
                'status': ('Aktif' if active is True else
                           'NO BET' if active is False else
                           'Tidak diketahui'),
                'stake': stake,
                'odds': _safe_float(row.get(f'cc_{market}_odds')),
                'ev': _safe_float(row.get(f'cc_{market}_ev')),
                'confidence_production': _safe_float(
                    row.get(f'cc_{market}_confidence_production')),
                'confidence_shadow': _safe_float(
                    row.get(f'cc_{market}_confidence_shadow')),
            }
            result[market]['pending_matches'].append(entry)
    for market in result:
        entries = sorted(
            result[market]['pending_matches'],
            key=lambda entry: (
                str(entry.get('kickoff_time') or ''),
                entry.get('match') or ''))
        result[market]['pending_matches'] = entries
        result[market]['pending_n'] = len(entries)
        result[market]['pending_active'] = sum(
            1 for entry in entries if entry['active'] is True)
        result[market]['pending_no_bet'] = sum(
            1 for entry in entries if entry['active'] is False)
        result[market]['pending_unknown'] = sum(
            1 for entry in entries if entry['active'] is None)
    return result


def evaluate_confidence_calibration_shadow_compat(
        func, history_df, pending_df=None, dataset_df=None):
    """Evaluator confidence tahan redeploy sebagian.

    Fungsi baru menerima Pending + dataset settle. Fungsi lama hanya
    menerima history; dalam keadaan itu hitungan Pending dilengkapi
    fallback lokal, tanpa mengubah metrik settle dari fungsi lama.
    """
    if func is None:
        result = {
            market: {'n': 0, 'settled_n': 0, 'variants': {}}
            for market in ('ah', 'ou')
        }
    else:
        try:
            params = inspect.signature(func).parameters
            supports_new = (
                'pending_df' in params
                or any(p.kind == inspect.Parameter.VAR_KEYWORD
                       for p in params.values()))
        except (TypeError, ValueError):
            supports_new = True
        if supports_new:
            try:
                return func(
                    history_df, pending_df=pending_df,
                    dataset_df=dataset_df)
            except TypeError as exc:
                if 'unexpected keyword argument' not in str(exc):
                    raise
        result = func(history_df) or {}

    fallback = _confidence_pending_fallback(pending_df)
    merged = {}
    for market in ('ah', 'ou'):
        market_result = dict(result.get(market) or {})
        settled_n = market_result.get('settled_n', market_result.get('n', 0))
        market_result.setdefault('n', settled_n)
        market_result.setdefault('settled_n', settled_n)
        market_result.setdefault('variants', {})
        for key, value in fallback[market].items():
            market_result.setdefault(key, value)
        market_result.setdefault(
            'total_n',
            int(market_result.get('settled_n') or 0)
            + int(market_result.get('pending_n') or 0))
        merged[market] = market_result
    return merged


def ah_confidence_text(row, side):
    """Confidence AH dari field tersimpan, tanpa mengarang.

    Tidak ada kolom confidence_ah khusus. Snapshot segmen menyimpan
    ah_segment_model_prob (probabilitas model sisi terpilih) dan
    ah_conf_segment (shadow). Bila snapshot tidak ada, probabilitas
    diturunkan dari EV tersimpan + odds sisi terpilih, pola yang sama
    dengan backfill snapshot Pending. Bila semua kosong: '-'.
    """
    side = str(side or '').strip().upper()
    model_prob = None
    if side and side == str(row.get('ah_model_side') or '').strip().upper():
        model_prob = _safe_float(row.get('ah_p_cover'))
    if model_prob is None:
        model_prob = _safe_float(row.get('ah_segment_model_prob'))
    if model_prob is None and side in ('HOME', 'AWAY'):
        ev = _safe_float(row.get(
            'ev_ah_home' if side == 'HOME' else 'ev_ah_away'))
        odds = _safe_float(row.get(
            'ah_home_odds' if side == 'HOME' else 'ah_away_odds'))
        if ev is not None and odds is not None and odds > 1:
            model_prob = min(max((ev + 1.0) / odds, 0.0), 1.0)
    parts = []
    if is_confidence_rd(row):
        rd = main_confidence(row, 'ah')
        display = confidence_display_text(row, 'ah')
        parts.append(
            f"Conf AH (R&D): {display}" if display
            else "Conf AH (R&D): -")
    elif model_prob is not None:
        parts.append(f"Conf AH (legacy): {model_prob:.0%}")
    conf_segment = _safe_float(row.get('ah_conf_segment'))
    if conf_segment is not None:
        parts.append(f"Conf segmen AH: {conf_segment:.0%}")
    return ' | '.join(parts) if parts else 'Conf AH: -'


def ou_odds_stake_text(row):
    """Odds + stake OU dari field tersimpan; kosong tampil '-'."""
    prediction = str(row.get('prediction', '')).strip().upper()
    odds = _safe_float(row.get('ou_selected_odds'))
    if odds is None:
        odds = _safe_float(row.get(
            'current_over_odds' if prediction.startswith('OVER')
            else 'current_under_odds'))
    stake = _safe_float(row.get('stake'))
    odds_text = f"@{odds:.2f}" if odds is not None and odds > 1 else '@-'
    if is_paper_ou(row):
        _hypo = paper_ou_hypothetical_stake(row) or (
            _safe_float(row.get('ou_paper_stake_hypothetical')) or 0.0)
        stake_text = ("Paper OU stake nyata Rp0"
                      + (f" | paper flat Rp{_hypo:,.0f}"
                         if _hypo > 0 else " | NO BET paper"))
    elif stake is not None and stake > 0:
        stake_text = f"Stake: Rp{stake:,.0f}"
    elif str(row.get('recommendation', '')).strip().upper() == 'NO BET':
        stake_text = 'Stake: Rp0'
    else:
        stake_text = 'Stake: -'
    return f"{odds_text} | {stake_text}"


def render_excel_table(session: SessionManager, storage: StorageProvider):
    """Tab tabel seperti Excel: Pending + History, satu match satu baris.

    Tampilan tambahan (permintaan Ery 2026-12-12); kartu Pending dan
    History lama tetap ada. Kolom exact: Tanggal, Match, Tips OU,
    Odds OU, Stake OU, Tips AH, Odds AH, Stake AH, Result HT:FT,
    Tips Result OU, Profit OU, Tips Result AH, Profit AH.
    """
    st.subheader("📊 Tabel Excel")
    if build_excel_table_with_metadata is None:
        st.info(
            "Tabel Excel belum tersedia pada deploy ini. "
            "Tab Pending dan History tetap bisa dipakai.")
        return

    db = DatabaseManager(storage)
    try:
        pending_df = db.load_pending()
    except Exception:
        pending_df = pd.DataFrame()
    try:
        history_df = storage.load_dataframe(ResourceRegistry.HISTORY)
    except Exception:
        history_df = pd.DataFrame()

    _excel_cols = [
        "match_uid", "kickoff_time", "home_team", "away_team", "league_name",
        "league_code",
        "prediction", "recommendation", "current_ou", "current_over_odds",
        "current_under_odds", "stake", "prediction_ah", "ah_display_line",
        "ah_line", "ah_selected_odds", "stake_ah", "home_ht_goals",
        "away_ht_goals", "home_goals", "away_goals", "profit_ou",
        "profit_ah", "result_ou", "result_ah", "settlement_time",
        "ou_no_bet_direction", "ah_model_side",
        "ou_paper_mode", "ou_paper_stake_hypothetical",
        "ou_paper_would_be_active", "ou_model_line",
        "ou_selected_odds", "ah_paper_mode",
        "ah_paper_stake_hypothetical", "ah_stake_would_be",
        "ah_selected_odds", "ah_line",
        "htbtts_status", "htbtts_btts_yes_price", "htbtts_ou_ht_line",
        "ls_status", "ls_best_over_odds"]
    table = _cached_by_data(
        "excel_table_shadow_v6_conf_honest",
        [(pending_df, _excel_cols), (history_df, _excel_cols)],
        lambda: build_excel_table_with_metadata(pending_df, history_df))
    if table.empty:
        st.info("Belum ada data Pending atau History.")
        return

    st.caption(
        "Pending kickoff terdekat di atas, lalu match settle terbaru. "
        "Klik judul kolom untuk sortir. NO BET stake/profit Rp0; "
        "sel kosong berarti data tidak tercatat.")

    filter_cols = st.columns([1, 2, 2])
    with filter_cols[0]:
        status = st.selectbox(
            "Status", ["Semua", "Pending", "Settle"],
            key="excel_table_status")
    with filter_cols[1]:
        search = st.text_input(
            "Cari match / liga", key="excel_table_search",
            placeholder="mis. Persija atau A-League")
    kickoff_dates = pd.to_datetime(
        table["_kickoff_dt"], errors="coerce").dropna().dt.date
    date_range = None
    if not kickoff_dates.empty:
        with filter_cols[2]:
            _show_all_dates = st.checkbox(
                "Tampilkan semua tanggal", value=False,
                key="excel_table_all_dates")
            if _show_all_dates:
                _default_range = (kickoff_dates.min(), kickoff_dates.max())
            elif excel_default_date_range is not None:
                _default_range = excel_default_date_range(
                    list(kickoff_dates), days=14)
            else:
                _default_range = (kickoff_dates.min(), kickoff_dates.max())
            date_range = st.date_input(
                "Rentang tanggal kickoff Settle (default 14 hari "
                "terakhir; semua Pending selalu tampil)",
                value=_default_range,
                min_value=kickoff_dates.min(),
                max_value=kickoff_dates.max(),
                key=f"excel_table_dates_{'all' if _show_all_dates else '14d'}")

    if filter_excel_table is not None:
        # Rentang tanggal hanya membatasi Settle; Pending lama/tertunda
        # tidak boleh hilang dari tabel hanya karena kickoff-nya lama.
        filtered = filter_excel_table(table, status, search, date_range)
    else:
        filtered = table
        if status != "Semua":
            filtered = filtered[filtered["_status"] == status]
        if search and search.strip():
            needle = search.strip().lower()
            if needle.isdigit():
                # Token kode liga exact: "848" jangan menangkap 1848.
                filtered = filtered[
                    filtered["_search"].str.contains(
                        rf"(?<!\d){needle}(?!\d)",
                        regex=True, na=False)]
            else:
                filtered = filtered[
                    filtered["_search"].str.contains(
                        needle, regex=False, na=False)]
        if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
            start_date, end_date = date_range
            dates = pd.to_datetime(
                filtered["_kickoff_dt"], errors="coerce").dt.date
            filtered = filtered[
                dates.notna() & (dates >= start_date) & (dates <= end_date)]

    # Daftar kolom milik entrypoint agar modul excel_table lama saat
    # redeploy sebagian tidak menyembunyikan kolom shadow; kolom
    # hilang ditambah kosong (fail-open tampilan).
    _display_columns = [
        "Tanggal", "Match", "Tips OU", "Odds OU", "Stake OU",
        "Tips AH", "Odds AH", "Stake AH", "Result HT:FT",
        "Tips Result OU", "Profit OU", "Tips Result AH", "Profit AH",
        "htbtts_status", "htbtts_btts_yes_price", "htbtts_ou_ht_line",
        "ls_status", "ls_best_over_odds"]
    for _col in _display_columns:
        if _col not in filtered.columns:
            filtered[_col] = None
    display = filtered[_display_columns].reset_index(drop=True)
    st.caption(
        f"{len(display)} match tampil "
        f"({int((filtered['_status'] == 'Pending').sum())} Pending, "
        f"{int((filtered['_status'] == 'Settle').sum())} Settle).")
    if display.empty:
        st.info("Tidak ada match yang cocok dengan filter.")
        return

    styled = (
        style_excel_table(display)
        if style_excel_table is not None else display)
    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True,
        height=min(720, 80 + 36 * len(display)),
        column_config={
            "Tanggal": st.column_config.TextColumn(
                "Tanggal", width="medium"),
            "Match": st.column_config.TextColumn("Match", width="large"),
            "Tips OU": st.column_config.TextColumn("Tips OU", width="medium"),
            "Odds OU": st.column_config.NumberColumn(
                "Odds OU", format="%.2f", width="small"),
            "Stake OU": st.column_config.NumberColumn(
                "Stake OU", format="Rp%,.0f", width="small"),
            "Tips AH": st.column_config.TextColumn("Tips AH", width="medium"),
            "Odds AH": st.column_config.NumberColumn(
                "Odds AH", format="%.2f", width="small"),
            "Stake AH": st.column_config.NumberColumn(
                "Stake AH", format="Rp%,.0f", width="small"),
            "Result HT:FT": st.column_config.TextColumn(
                "Result HT:FT", width="medium"),
            "Tips Result OU": st.column_config.TextColumn(
                "Tips Result OU", width="medium"),
            "Profit OU": st.column_config.NumberColumn(
                "Profit OU", format="Rp%+,.0f", width="small"),
            "Tips Result AH": st.column_config.TextColumn(
                "Tips Result AH", width="medium"),
            "Profit AH": st.column_config.NumberColumn(
                "Profit AH", format="Rp%+,.0f", width="small"),
            "htbtts_status": st.column_config.TextColumn(
                "htbtts_status", width="small"),
            "htbtts_btts_yes_price": st.column_config.NumberColumn(
                "htbtts_btts_yes_price", format="%.2f", width="small"),
            "htbtts_ou_ht_line": st.column_config.NumberColumn(
                "htbtts_ou_ht_line", format="%.2f", width="small"),
            "ls_status": st.column_config.TextColumn(
                "ls_status", width="small"),
            "ls_best_over_odds": st.column_config.NumberColumn(
                "ls_best_over_odds", format="%.2f", width="small"),
        },
    )
    st.download_button(
        "⬇️ Unduh CSV",
        data=display.to_csv(index=False).encode("utf-8-sig"),
        file_name="football-ai-tabel-excel.csv",
        mime="text/csv",
        key="excel_table_download",
    )


def render_settlement(session: SessionManager, storage: StorageProvider):
    """Tab Settlement: akumulasi profit nyata AH + OU dataset seragam.

    Sejak 22 Des 2026 stake nyata lama dikonversi Paper Rp0 dan
    baseline 109 backtest ditampilkan terpisah, tidak masuk
    akumulasi nyata. Rincian per pasar ada di tab AH dan OU.
    """
    st.subheader("📝 Settlement — Total Akumulasi AH + OU")
    raw, _load_err = _load_history_df(storage)
    if raw.empty:
        if _load_err is not None:
            st.warning(
                "Gagal memuat data settlement dari storage "
                f"({type(_load_err).__name__}). Ini bukan berarti data "
                "kosong — coba Refresh Data.")
        else:
            st.info("Belum ada data settlement.")
        return
    baseline = load_settlement_baseline()
    base_uids = set(baseline.get("match_uids", [])) if baseline else set()
    live = compute_settlement_totals(
        raw, exclude_uids=base_uids, start_date=CURRENT_DATASET_START)
    base_total = float(baseline.get("total_profit", 0.0)) if baseline else 0.0
    base_ah = float(baseline.get("ah", {}).get("profit", 0.0)) if baseline else 0.0
    base_ou = float(baseline.get("ou", {}).get("profit", 0.0)) if baseline else 0.0
    base_n = int(baseline.get("n_matches", 0)) if baseline else 0
    # Baseline backtest terpisah sejak 22 Des 2026: tidak masuk
    # akumulasi nyata (stake lama sudah dikonversi Paper Rp0).
    combined_total = live['total_profit']
    combined_ah = live['ah_profit']
    combined_ou = live['ou_profit']
    _n_ah_bets = live['n_ah_bets']
    _n_ou_bets = live['n_ou_bets']
    _n_match_akumulasi = live['n_matches']
    # Label eksplisit anti salah baca (2026-12-14): blok ini AKUMULASI
    # baseline + dataset seragam, bukan 7 hari. Jumlah match/taruhan
    # akumulasi selalu menyertai profitnya.
    _render_info_cards(raw, ['settlement', 'ou', 'ah'])
    if baseline:
        st.caption(
            f"Baseline {base_n} match backtest hipotetis terpisah: "
            f"Rp {base_total:+,.0f} (AH Rp {base_ah:+,.0f} · "
            f"OU Rp {base_ou:+,.0f}), tidak masuk kartu di atas.")
    st.markdown("**Grafik Profit Kumulatif AH dan OU**")
    st.plotly_chart(cumulative_profit_chart(
        cumulative_profit_series(raw, baseline)), use_container_width=True)
    st.caption(
        "Baseline 109 match adalah backtest hipotetis (AH+OU dihitung "
        "ulang dari model, logika Des 2026), ditampilkan terpisah dan "
        "tidak masuk akumulasi nyata. Stake nyata lama dataset seragam "
        "dikonversi menjadi Paper Rp0 pada 22 Des 2026 atas persetujuan "
        "Ery; hasil Paper flat Rp100.000 ada di tab AH dan OU."
    )


def render_ou_history(session: SessionManager, storage: StorageProvider):
    st.subheader("📈 OU History")
    st.caption(
        "Paper OU: rekomendasi OU tetap dicatat, stake nyata Rp0, "
        "ROI paper flat Rp100.000. Stake nyata lama dikonversi "
        "menjadi Paper pada 22 Des 2026, jadi Paper kumulatif "
        "mencakup seluruh dataset seragam. Uang nyata dibuka lagi "
        "hanya gerbang anchor80 n>=1300 complete prospektif + Brier "
        "mengalahkan pasar + ROI flat positif + CLV bersih positif.")
    db = DatabaseManager(storage)
    raw, _load_err = _load_history_df(storage)
    if raw.empty:
        if _load_err is not None:
            st.warning(
                "Gagal memuat history OU dari storage "
                f"({type(_load_err).__name__}). Ini bukan berarti data "
                "OU kosong — coba Refresh Data.")
        else:
            st.info("Belum ada data history OU.")
        return
    if 'settlement_time' not in raw.columns: st.warning("Data history tidak memiliki kolom settlement_time."); return

    _render_info_cards(raw, ['ou'])
    raw['settlement_dt'] = pd.to_datetime(raw['settlement_time'], errors='coerce')
    raw = raw.dropna(subset=['settlement_dt'])
    if raw.empty: st.info("Tidak ada data dengan settlement_time valid."); return

    raw['tanggal'] = _ko_tanggal_series(raw)
    hari_ini = _wib_today()

    pc = ProfitCalculator()
    # Evaluator lokal entrypoint: modul lama saat partial redeploy
    # membaca TARUHAN sebagai bukan taruhan (ROI "-"/0 settle).
    if True:
        try:
            _paper_ou_pending = storage.load_dataframe(
                ResourceRegistry.PENDING)
        except Exception:
            _paper_ou_pending = pd.DataFrame()
        _paper_ou_eval = _evaluate_paper_ou_local(
            raw, pending_df=_paper_ou_pending)
        if (_paper_ou_eval.get("settled_n")
                or _paper_ou_eval.get("pending_n")):
            st.metric(
                "ROI Paper OU (flat hipotetis)",
                f"{_paper_ou_eval['roi_paper']:+.2%}"
                if _paper_ou_eval.get("roi_paper") is not None else "-",
                delta=f"Profit paper Rp{_paper_ou_eval['profit_paper']:+,.0f} "
                      f"· {_paper_ou_eval['paper_bets']} paper settle · "
                      f"{_paper_ou_eval['pending_n']} Pending")
    raw['profit'] = [pc.calculate(row.to_dict(), 100000)[0] for _, row in raw.iterrows()]
    raw['status'] = [pc.calculate(row.to_dict(), 100000)[1] for _, row in raw.iterrows()]
    accumulated_profit_ou = market_accumulated_profit(raw, 'ou')
    _baseline_ou = load_settlement_baseline()
    _base_uids_ou = (set(_baseline_ou.get("match_uids", []))
                     if _baseline_ou else set())
    _live_ou = compute_settlement_totals(
        raw, exclude_uids=_base_uids_ou,
        start_date=CURRENT_DATASET_START)
    _base_n_ou = int(_baseline_ou.get("n_matches", 0)) if _baseline_ou else 0
    _n_match_akumulasi_ou = _live_ou['n_matches']
    _n_bets_akumulasi_ou = _live_ou['n_ou_bets']
    st.markdown(
        "### Akumulasi nyata OU (dataset seragam mulai 4 Des 2026)")
    st.caption(
        f"Cakupan akumulasi nyata OU: {_n_match_akumulasi_ou} match "
        f"dataset seragam, {_n_bets_akumulasi_ou} taruhan nyata OU. "
        f"Baseline {_base_n_ou} backtest terpisah, tidak masuk "
        "akumulasi. Blok 7 hari di bawah cakupannya lebih kecil.")
    st.metric(
        "Profit Akumulasi Nyata OU (dataset seragam)",
        f"Rp {accumulated_profit_ou:+,.0f} · "
        f"{_n_match_akumulasi_ou} match · "
        f"{_n_bets_akumulasi_ou} taruhan OU akumulasi")

    start_date = hari_ini - timedelta(days=6)
    st.markdown(
        f"### 7 Hari Terakhir OU (kickoff {start_date.isoformat()} "
        f"s.d. {hari_ini.isoformat()} WIB)")
    mask = (raw['tanggal'] >= start_date) & (raw['tanggal'] <= hari_ini)
    df_recent = raw[mask].copy()
    if df_recent.empty:
        st.info("Tidak ada data settlement OU dalam 7 hari terakhir.")
        return

    _ou_bets = df_recent[df_recent['status'] != 'NO BET']
    _ou_wins = (_ou_bets['status'].astype(str).str.upper()
                .isin(['FULL WIN', 'HALF WIN'])).sum()
    _n_match_7d_ou = settled_match_count_7d(raw, hari_ini)
    st.caption(
        f"Cakupan 7 hari OU: {_n_match_7d_ou} pertandingan settle, "
        f"{len(_ou_bets)} taruhan OU — bukan akumulasi.")
    _daily_caption()
    if _daily_bets is not None:
        _cats7, _profit7 = _daily_bets(
            df_recent.to_dict('records'), 'ou', _base_uids_ou)
        st.metric(
            "ROI Paper OU (7 Hari, kickoff WIB)",
            f"{_profit7 / (100000 * len(_cats7)) * 100:+.2f}%"
            .replace('.', ',') if _cats7 else "—")
    st.metric("Taruhan OU (7 Hari)", f"{len(_ou_bets)} (menang {_ou_wins})")
    st.metric("Total Pertandingan (7 Hari)",
              f"{_n_match_7d_ou}")
    _ou_stake = pd.to_numeric(_ou_bets.get('stake', 0), errors='coerce').fillna(0).sum()
    if _ou_stake > 0:
        st.metric("ROI OU (7 Hari)",
                  f"{_ou_bets['profit'].sum() / _ou_stake * 100:+.1f}%")

    grouped = df_recent.groupby('tanggal')
    tanggal_list = sorted(grouped.groups.keys(), reverse=True)
    hari_map = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']
    bulan_map = {1:'Januari',2:'Februari',3:'Maret',4:'April',5:'Mei',6:'Juni',
                 7:'Juli',8:'Agustus',9:'September',10:'Oktober',11:'November',12:'Desember'}

    for tgl in tanggal_list:
        group = grouped.get_group(tgl)
        total_profit_tgl = group['profit'].sum()
        if tgl == hari_ini: label = "Hari Ini"
        elif tgl == hari_ini - timedelta(days=1): label = "Kemarin"
        else:
            nama_hari = hari_map[tgl.weekday()]
            label = f"{nama_hari}, {tgl.day} {bulan_map[tgl.month]} {tgl.year}"

        with st.expander(_daily_label(label, group, 'ou', _base_uids_ou)):
            group_sorted = group.sort_values('settlement_dt', ascending=False)
            for _, row in group_sorted.iterrows():
                home = safe_html(str(row['home_team']))
                away = safe_html(str(row['away_team']))
                league = safe_html(str(row.get('league_name', '')))
                prediction = safe_html(str(row.get('prediction', '')))
                home_goals = int(row.get('home_goals', 0) or 0)
                away_goals = int(row.get('away_goals', 0) or 0)
                score = f"{home_goals}-{away_goals}"

                conf_parts = []
                _conf_ou = main_confidence(row, 'ou')
                if _conf_ou is not None:
                    _era = "R&D" if is_confidence_rd(row) else "legacy"
                    _disp = (confidence_display_text(row, 'ou')
                             if _era == "R&D" else f"{_conf_ou * 100:.0f}%")
                    conf_parts.append(f"Conf OU ({_era}): {_disp}")
                if not is_confidence_rd(row):
                    conf_btts = row.get('confidence_btts')
                    if conf_btts is not None and not pd.isna(conf_btts):
                        conf_parts.append(
                            f"Conf BTTS (legacy): "
                            f"{float(conf_btts) * 100:.0f}%")
                confidence_text = " | ".join(conf_parts)
                if confidence_text:
                    confidence_text += " | "

                profit = row['profit']
                status = row['status']
                if is_paper_ou(row.to_dict()):
                    # Profit nyata 0 (stake tersimpan 0); tampilkan
                    # hasil paper hipotetis terpisah, bukan NO BET.
                    _hypo = paper_ou_hypothetical_stake(
                        row.to_dict()) or (_safe_float(row.get(
                            'ou_paper_stake_hypothetical')) or 0.0)
                    if _hypo > 0:
                        _prow = row.to_dict()
                        _prow['stake'] = _hypo
                        # Samakan garis/odds/arah dengan ringkasan
                        # paper: TARUHAN + odds terpilih, bukan
                        # prediction/stake nyata 0 (NO BET palsu).
                        _side = _paper_ou_side(_prow)
                        if _side:
                            _prow['prediction'] = _side
                        _line = _safe_float(_prow.get('ou_model_line'))
                        if _line is not None:
                            _prow['current_ou'] = _line
                        _sel = _safe_float(_prow.get('ou_selected_odds'))
                        if _sel is not None and _side:
                            _prow['current_over_odds' if _side == 'OVER'
                                  else 'current_under_odds'] = _sel
                        _p_profit, _p_status = pc.calculate(_prow, 100000)
                        _local_profit = _paper_ou_profit_local(
                            _prow, _hypo)
                        if _local_profit is not None:
                            _p_profit = _local_profit
                        status = f"Paper OU {_p_status}"
                        profit_str = f"profit paper Rp {_p_profit:+,.0f}"
                        bg = paper_history_bg(_p_status)
                    else:
                        # NO BET stake Rp0 tetap dinilai benar/salah dan
                        # diberi warna menang/kalah/push seperti ber-stake.
                        _verdict = ou_nobet(row.to_dict())
                        status = f"Paper OU {format_no_bet_status(_verdict)}"
                        profit_str = "NO BET"
                        bg = paper_history_bg(_verdict)
                    st.markdown(
                        f"<div style='background-color:{bg}; padding:8px; border-radius:8px; "
                        f"margin:4px 0; color:white;'>"
                        f"<strong>{home} vs {away}</strong> | {league} | Pred: {prediction} | "
                        f"Skor: {score} | {confidence_text}{ou_odds_stake_text(row)} | {status} | {profit_str}"
                        f"</div>", unsafe_allow_html=True
                    )
                    render_shadow_line(row)
                    continue
                if status == "NO BET":
                    # NO BET tetap dinilai benar/salah (arah OU vs total gol).
                    verdict = ou_nobet(row.to_dict())
                    status = format_no_bet_status(verdict)
                    bg = outcome_bg(verdict)
                else:
                    bg = outcome_bg(status)
                profit_str = f"Rp {profit:+,.0f}"
                st.markdown(
                    f"<div style='background-color:{bg}; padding:8px; border-radius:8px; "
                    f"margin:4px 0; color:white;'>"
                    f"<strong>{home} vs {away}</strong> | {league} | Pred: {prediction} | "
                    f"Skor: {score} | {confidence_text}{ou_odds_stake_text(row)} | {status} | {profit_str}"
                    f"</div>", unsafe_allow_html=True
                )
                render_shadow_line(row)


def render_1x2_history(session: SessionManager, storage: StorageProvider):
    st.subheader("🎯 1X2 History")
    try:
        raw = storage.load_dataframe(ResourceRegistry.HISTORY)
    except:
        raw = pd.DataFrame()
    if raw.empty:
        st.info("Belum ada data history.")
        return

    _render_info_cards(raw, ['x12'])
    if 'prediction_1x2' not in raw.columns:
        st.info("Data 1X2 belum tersedia di history.")
        return

    df = raw.dropna(subset=['prediction_1x2']).copy()

    # Pisahkan taruhan aktif dan NO BET untuk metrik
    bets_df = df[df['prediction_1x2'] != 'NO BET'].copy()
    nobet_df = df[df['prediction_1x2'] == 'NO BET'].copy()

    # ===== METRIK AKURASI PREDIKSI (pasar dijeda) =====
    # Akumulasi bukan nominal Rp, tapi hitungan prediksi benar/salah.
    if not nobet_df.empty:
        nobet_df['settlement_dt'] = pd.to_datetime(nobet_df.get('settlement_time'), errors='coerce')
        nobet_df = nobet_df.dropna(subset=['settlement_dt'])
        nobet_df['tanggal'] = nobet_df['settlement_dt'].dt.date
        counts_all = count_verdicts(nobet_df.to_dict('records'), x12_nobet)
        hari_ini = datetime.now().date()
        start_date = hari_ini - timedelta(days=6)
        nobet_7d = nobet_df[(nobet_df['tanggal'] >= start_date) & (nobet_df['tanggal'] <= hari_ini)]
        counts_7d = count_verdicts(nobet_7d.to_dict('records'), x12_nobet)
        total_all = counts_all['BENAR'] + counts_all['SALAH']
        total_7d = counts_7d['BENAR'] + counts_7d['SALAH']
        acc_all = counts_all['BENAR'] / total_all * 100 if total_all > 0 else 0.0
        acc_7d = counts_7d['BENAR'] / total_7d * 100 if total_7d > 0 else 0.0
        st.metric("Prediksi 1X2 (Semua)", f"{counts_all['BENAR']} Benar / {counts_all['SALAH']} Salah ({acc_all:.0f}%)")
        st.metric("Prediksi 1X2 (7 Hari)", f"{counts_7d['BENAR']} Benar / {counts_7d['SALAH']} Salah ({acc_7d:.0f}%)")

    # ===== METRIK TARUHAN AKTIF =====
    if not bets_df.empty:
        bets_df['settlement_dt'] = pd.to_datetime(bets_df.get('settlement_time'), errors='coerce')
        bets_df = bets_df.dropna(subset=['settlement_dt'])
        bets_df['tanggal'] = bets_df['settlement_dt'].dt.date

        if 'profit_1x2' not in bets_df.columns:
            bets_df['profit_1x2'] = np.nan
        if 'result_1x2' not in bets_df.columns:
            bets_df['result_1x2'] = None

        for idx, row in bets_df.iterrows():
            if pd.notna(row.get('profit_1x2')):
                continue
            pred = str(row.get('prediction_1x2', '')).strip().upper()
            try:
                stake = float(row.get('stake_1x2', 0) or 0)
            except (TypeError, ValueError):
                stake = 0.0
            try:
                home_goals = int(row.get('home_goals', 0) or 0)
                away_goals = int(row.get('away_goals', 0) or 0)
            except (TypeError, ValueError):
                home_goals = away_goals = 0
            actual = 'HOME' if home_goals > away_goals else ('DRAW' if home_goals == away_goals else 'AWAY')
            try:
                market_odds = float(row.get(f'market_odds_1x2_{pred.lower()}', 0) or 0)
            except (TypeError, ValueError):
                market_odds = 0.0
            if pred in ('HOME', 'DRAW', 'AWAY') and stake > 0 and market_odds > 1:
                profit = stake * (market_odds - 1) if pred == actual else -stake
                bets_df.at[idx, 'profit_1x2'] = profit
                bets_df.at[idx, 'result_1x2'] = 'WIN' if profit > 0 else 'LOSE'

        valid_profit = pd.to_numeric(bets_df['profit_1x2'], errors='coerce').notna()
        bets_df = bets_df[valid_profit].copy()
        if bets_df.empty:
            st.info("Data profit 1X2 belum tersedia di history.")
        else:
            bets_df['profit_1x2'] = pd.to_numeric(bets_df['profit_1x2'], errors='coerce').fillna(0.0)

            hari_ini = datetime.now().date()
            start_date = hari_ini - timedelta(days=6)
            bets_df_7d = bets_df[(bets_df['tanggal'] >= start_date) & (bets_df['tanggal'] <= hari_ini)].copy()
            if bets_df_7d.empty:
                st.info("Tidak ada data 1X2 aktif dalam 7 hari terakhir.")
            else:
                total_profit = bets_df_7d['profit_1x2'].sum()
                total_bets = len(bets_df_7d)
                win_count = (bets_df_7d['result_1x2'].astype(str).str.upper() == 'WIN').sum()
                total_stake = pd.to_numeric(bets_df_7d.get('stake_1x2', 0), errors='coerce').fillna(0).sum()

                if total_bets > 0:
                    win_rate = win_count / total_bets * 100
                    roi = total_profit / total_stake * 100 if total_stake > 0 else 0.0
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Win Rate", f"{win_rate:.1f}%")
                    col2.metric("ROI", f"{roi:.1f}%")
                    col3.metric("Akurasi", f"{win_count}/{total_bets}")

    # ===== ACCORDION GABUNGAN 7 HARI =====
    df_all = raw.dropna(subset=['prediction_1x2']).copy()
    df_all['settlement_dt'] = pd.to_datetime(df_all.get('settlement_time'), errors='coerce')
    df_all = df_all.dropna(subset=['settlement_dt'])
    df_all['tanggal'] = _ko_tanggal_series(df_all)

    hari_ini = _wib_today()
    start_date = hari_ini - timedelta(days=6)
    df_all = df_all[(df_all['tanggal'] >= start_date) & (df_all['tanggal'] <= hari_ini)].copy()
    df_all = df_all.sort_values('settlement_dt', ascending=False)

    if df_all.empty:
        st.info("Tidak ada pertandingan 1X2 (termasuk NO BET) dalam 7 hari terakhir.")
        return

    # Map profit/result dari bets_df yang sudah dihitung
    profit_map = {}
    result_map = {}
    if not bets_df.empty and 'match_uid' in bets_df.columns:
        valid_bets = bets_df[pd.to_numeric(bets_df['profit_1x2'], errors='coerce').notna()]
        profit_map = dict(zip(valid_bets['match_uid'], valid_bets['profit_1x2']))
        result_map = dict(zip(valid_bets['match_uid'], valid_bets['result_1x2']))

    st.markdown("### Riwayat 1X2 (7 Hari) — Semua Status")
    _daily_caption()
    grouped_all = df_all.groupby('tanggal')
    hari_map = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']
    bulan_map = {
        1:'Januari',2:'Februari',3:'Maret',4:'April',5:'Mei',6:'Juni',
        7:'Juli',8:'Agustus',9:'September',10:'Oktober',11:'November',12:'Desember'
    }

    for tgl, group in sorted(grouped_all, key=lambda x: x[0], reverse=True):
        if tgl == hari_ini:
            label = "Hari Ini"
        elif tgl == hari_ini - timedelta(days=1):
            label = "Kemarin"
        else:
            label = pd.Timestamp(tgl).strftime("%A, %d %B %Y")

        with st.expander(_daily_label(label, group, 'x12')):
            group_sorted = group.sort_values('settlement_dt', ascending=False)
            for _, row in group_sorted.iterrows():
                home = safe_html(str(row.get('home_team','')))
                away = safe_html(str(row.get('away_team','')))
                league = safe_html(str(row.get('league_name', '')))
                pred = row.get('prediction_1x2')
                home_goals = int(row.get('home_goals', 0) or 0)
                away_goals = int(row.get('away_goals', 0) or 0)
                score = f"{home_goals}-{away_goals}"

                match_uid = row.get('match_uid')
                try:
                    stake_1x2 = float(row.get('stake_1x2', 0) or 0)
                except (TypeError, ValueError):
                    stake_1x2 = 0.0

                if pred == 'NO BET' or stake_1x2 <= 0:
                    # Tampilkan pilihan model (HOME/DRAW/AWAY) saja —
                    # tanpa tulisan NO BET, verdict cukup ✓ BENAR / ✗ SALAH.
                    top_pick = x12_top_pick(row.to_dict())
                    pred_str = top_pick if top_pick else str(pred)
                    # NO BET tetap dinilai benar/salah (prediksi model vs FT).
                    verdict = x12_nobet(row.to_dict())
                    bg = outcome_bg(verdict)
                    status_str = ("✓ BENAR" if verdict == "BENAR" else
                                      "✗ SALAH" if verdict == "SALAH" else "")
                else:
                    pred_str = str(pred)
                    try:
                        odds_1x2 = float(row.get(f'market_odds_1x2_{pred.lower()}', 0) or 0)
                    except (TypeError, ValueError):
                        odds_1x2 = 0.0
                    profit_val = float(profit_map.get(match_uid, 0.0)) if match_uid in profit_map else 0.0
                    result = result_map.get(match_uid, 'UNKNOWN')
                    bg = outcome_bg(result)
                    profit_str = f"Rp {profit_val:+,.0f}"
                    if odds_1x2 > 0:
                        status_str = f"@{odds_1x2:.2f} | Stake: Rp{stake_1x2:,.0f} | {profit_str}"
                    else:
                        status_str = f"Stake: Rp{stake_1x2:,.0f} | {profit_str}"

                st.markdown(
                    f"<div style='background-color:{bg}; padding:8px; border-radius:8px; "
                    f"margin:4px 0; color:white;'>"
                    f"<strong>{home} vs {away}</strong> | {league} | Pred: {pred_str} | "
                    f"Skor: {score} | {status_str}"
                    f"</div>", unsafe_allow_html=True
                )


def render_opposite_ah_shadow_summary(storage: StorageProvider, history_df):
    """Ringkasan ROI/profit opposite AH shadow di tab AH.

    Hanya snapshot prospektif exact Save Pending yang dinilai evaluator;
    histori opposite sebelum shadow aktif tidak di-backfill. Tab AH
    sendiri lazy (render hanya bila terbuka) dan evaluator di-cache
    ber-fingerprint kolom opposite, jadi tab lain tidak ikut berat.
    Shadow bukan rekomendasi dan tidak mengubah keputusan AH.
    """
    st.markdown("### 🔄 Opposite AH Shadow (prospektif)")
    st.caption(
        "Shadow pencatatan saja, bukan rekomendasi taruhan. Opposite "
        "sisi berlawanan AH produksi dengan odds exact snapshot; "
        "keputusan, threshold, dan stake AH produksi tidak berubah.")
    if evaluate_opposite_ah_shadow is None:
        st.info(
            "Modul opposite AH shadow belum tersedia pada deploy ini. "
            "Keputusan AH produksi tidak berubah.")
        return
    if not st.checkbox(
            "Tampilkan ROI/profit Opposite AH Shadow",
            value=True, key="ah_opposite_shadow_summary"):
        return
    try:
        pending_df = storage.load_dataframe(ResourceRegistry.PENDING)
    except Exception:
        pending_df = pd.DataFrame()
    try:
        dataset_df = storage.load_dataframe(
            ResourceRegistry.DATASET_WITH_GOAL)
    except Exception:
        dataset_df = pd.DataFrame()
    hist = history_df if isinstance(history_df, pd.DataFrame) else pd.DataFrame()
    _opp_cols = lambda df: [c for c in df.columns if str(c).startswith(
        ("opp_", "match_uid", "home_goals", "away_goals",
         "close_ah", "settlement"))]
    try:
        opp_eval = _cached_by_data(
            "opposite_ah_eval_tab_ah",
            [(hist, _opp_cols(hist)),
             (pending_df, _opp_cols(pending_df)),
             (dataset_df, _opp_cols(dataset_df))],
            lambda: evaluate_opposite_ah_shadow(
                hist, pending_df=pending_df, dataset_df=dataset_df))
    except Exception as exc:
        st.info(f"Evaluator opposite AH shadow belum bisa dihitung: {exc}")
        return
    if not opp_eval.get("total_n"):
        st.info(
            "Belum ada snapshot opposite AH shadow. Snapshot mulai "
            "tersimpan pada Save Pending berikutnya; shadow tidak "
            "memengaruhi taruhan.")
        return
    rows = []
    for group, label in (
            ("active", "AH aktif (stake sama produksi)"),
            ("no_bet_hypothetical",
             "AH NO BET hipotetis (flat Rp100.000)"),
            ("combined", "Gabungan aktif + NO BET hipotetis")):
        values = opp_eval.get(group, {})
        roi = values.get("roi")
        clv_mean = values.get("clv_mean")
        clv_pos = values.get("clv_positive")
        rows.append({
            "Kelompok": label,
            "Pending": values.get("pending_n"),
            "Settle": values.get("settled_n"),
            "W": values.get("w"),
            "P": values.get("p"),
            "L": values.get("l"),
            "Modal settle": (
                f"Rp{values.get('modal'):,.0f}"
                if values.get("modal") is not None else "-"),
            "Profit shadow": (
                f"Rp{values.get('profit'):+,.0f}"
                if values.get("profit") is not None else "-"),
            "ROI shadow": f"{roi:+.2%}" if roi is not None else "-",
            "CLV n": values.get("clv_n"),
            "CLV rata-rata": (
                f"{clv_mean:+.2%}" if clv_mean is not None else "-"),
            "CLV positif": (
                f"{clv_pos:.1%}" if clv_pos is not None else "-"),
        })
    st.dataframe(style_outcome_table(pd.DataFrame(rows)), hide_index=True)
    combined = opp_eval.get("combined", {})
    if combined.get("settled_n"):
        st.metric(
            "ROI Opposite AH Shadow (gabungan settle)",
            f"{combined.get('roi'):+.2%}"
            if combined.get("roi") is not None else "-",
            delta=f"Profit Rp{combined.get('profit'):+,.0f} · "
                  f"modal Rp{combined.get('modal'):,.0f} · "
                  f"{combined.get('settled_n')} settle")
    st.caption(
        "W/P/L fraksional (half win W0,5+P0,5, half lose P0,5+L0,5). "
        "CLV hanya bila closing pada garis internal yang sama; kosong "
        "berarti tidak ada data, bukan CLV 0. Evaluator yang sama tetap "
        "tersedia di tab Learning.")


def render_ah_history(session: SessionManager, storage: StorageProvider):
    st.subheader("🎯 AH History")
    raw, _load_err = _load_history_df(storage)
    render_opposite_ah_shadow_summary(storage, raw)
    st.caption(
        "Paper AH: rekomendasi AH tetap dicatat, stake nyata Rp0, "
        "ROI paper flat Rp100.000. Stake nyata lama dikonversi "
        "menjadi Paper pada 22 Des 2026, jadi Paper kumulatif "
        "mencakup seluruh dataset seragam.")
    _render_info_cards(raw, ['ah'])
    if evaluate_paper_ah is not None:
        try:
            _paper_pending = storage.load_dataframe(
                ResourceRegistry.PENDING)
        except Exception:
            _paper_pending = pd.DataFrame()
        _paper_eval = evaluate_paper_ah(
            raw, pending_df=_paper_pending)
        if _paper_eval.get("settled_n") or _paper_eval.get("pending_n"):
            st.metric(
                "ROI Paper AH (flat hipotetis)",
                f"{_paper_eval['roi_paper']:+.2%}"
                if _paper_eval.get("roi_paper") is not None else "-",
                delta=f"Profit paper Rp{_paper_eval['profit_paper']:+,.0f} "
                      f"· {_paper_eval['paper_bets']} paper settle · "
                      f"{_paper_eval['pending_n']} Pending")
    if raw.empty:
        if _load_err is not None:
            st.warning(
                "Gagal memuat history AH dari storage "
                f"({type(_load_err).__name__}). Ini bukan berarti data "
                "AH kosong — coba Refresh Data.")
        else:
            st.info("Belum ada data history AH.")
        return

    if 'prediction_ah' not in raw.columns:
        st.info("Data AH belum tersedia di history.")
        return

    df = raw.dropna(subset=['prediction_ah']).copy()
    bets_df = df[(df['prediction_ah'] != 'NO BET') & ~df.apply(
        lambda r: is_paper_ah(r.to_dict()), axis=1)].copy()
    nobet_df = df[df['prediction_ah'] == 'NO BET'].copy()

    if not bets_df.empty:
        bets_df['settlement_dt'] = pd.to_datetime(bets_df.get('settlement_time'), errors='coerce')
        bets_df = bets_df.dropna(subset=['settlement_dt'])
        bets_df['tanggal'] = bets_df['settlement_dt'].dt.date

        if 'profit_ah' not in bets_df.columns:
            bets_df['profit_ah'] = np.nan
        if 'result_ah' not in bets_df.columns:
            bets_df['result_ah'] = None

        for idx, row in bets_df.iterrows():
            if pd.notna(row.get('profit_ah')):
                continue
            pred = str(row.get('prediction_ah', '')).strip().upper()
            try:
                stake = float(row.get('stake_ah', 0) or 0)
            except (TypeError, ValueError):
                stake = 0.0
            try:
                home_goals = int(row.get('home_goals', 0) or 0)
                away_goals = int(row.get('away_goals', 0) or 0)
            except (TypeError, ValueError):
                home_goals = away_goals = 0
            try:
                line = float(row.get('ah_line', 0) or 0)
            except (TypeError, ValueError):
                line = 0.0
            odds_col = 'ah_home_odds' if pred == 'HOME' else 'ah_away_odds'
            try:
                odds = float(row.get(odds_col, 0) or 0)
            except (TypeError, ValueError):
                odds = 0.0
            if pred in ('HOME', 'AWAY') and stake > 0 and odds > 1:
                profit, result = settle_ah(home_goals, away_goals, line, pred, stake, odds)
                bets_df.at[idx, 'profit_ah'] = profit
                bets_df.at[idx, 'result_ah'] = result

        valid_profit = pd.to_numeric(bets_df['profit_ah'], errors='coerce').notna()
        bets_df = bets_df[valid_profit].copy()
        if bets_df.empty:
            st.info("Data profit AH belum tersedia di history.")
        else:
            bets_df['profit_ah'] = pd.to_numeric(bets_df['profit_ah'], errors='coerce').fillna(0.0)
            accumulated_profit_ah = market_accumulated_profit(raw, 'ah')
            _baseline_ah = load_settlement_baseline()
            _base_uids_ah = (set(_baseline_ah.get("match_uids", []))
                             if _baseline_ah else set())
            _live_ah = compute_settlement_totals(
                raw, exclude_uids=_base_uids_ah,
                start_date=CURRENT_DATASET_START)
            _base_n_ah = (int(_baseline_ah.get("n_matches", 0))
                          if _baseline_ah else 0)
            _n_match_akumulasi_ah = _live_ah['n_matches']
            _n_bets_akumulasi_ah = _live_ah['n_ah_bets']
            st.markdown(
                "### Akumulasi nyata AH (dataset seragam "
                "mulai 4 Des 2026)")
            st.caption(
                f"Cakupan akumulasi nyata AH: {_n_match_akumulasi_ah} "
                f"match dataset seragam, {_n_bets_akumulasi_ah} taruhan "
                f"nyata AH. Baseline {_base_n_ah} backtest terpisah, "
                "tidak masuk akumulasi. Blok 7 hari di bawah "
                "cakupannya lebih kecil.")
            st.metric(
                "Profit Akumulasi Nyata AH (dataset seragam)",
                f"Rp {accumulated_profit_ah:+,.0f} · "
                f"{_n_match_akumulasi_ah} match · "
                f"{_n_bets_akumulasi_ah} taruhan AH akumulasi")

            hari_ini = datetime.now().date()
            start_date = hari_ini - timedelta(days=6)
            st.markdown(
                f"### 7 Hari Terakhir AH (settlement "
                f"{start_date.isoformat()} s.d. {hari_ini.isoformat()}, "
                "tanggal server/UTC)")
            bets_df_7d = bets_df[(bets_df['tanggal'] >= start_date) & (bets_df['tanggal'] <= hari_ini)].copy()
            if bets_df_7d.empty:
                st.info("Tidak ada data AH aktif dalam 7 hari terakhir.")
            else:
                total_profit = bets_df_7d['profit_ah'].sum()
                total_bets = len(bets_df_7d)
                win_count = (bets_df_7d['result_ah'].astype(str).str.upper().isin(['FULL WIN', 'HALF WIN'])).sum()
                total_stake = pd.to_numeric(bets_df_7d.get('stake_ah', 0), errors='coerce').fillna(0).sum()
                _n_match_7d_ah = settled_match_count_7d(raw, hari_ini)
                st.caption(
                    f"Cakupan 7 hari AH: {_n_match_7d_ah} pertandingan "
                    f"settle, {total_bets} taruhan AH — bukan akumulasi.")
                st.metric("Total Profit AH (7 Hari)", f"Rp {total_profit:+,.0f}")
                _today = bets_df_7d[bets_df_7d['tanggal'] == hari_ini]
                _yday = bets_df_7d[bets_df_7d['tanggal'] == hari_ini - timedelta(days=1)]
                st.metric(
                    f"Total Profit Hari Ini AH ({hari_ini.isoformat()}, "
                    "dalam 7 Hari)",
                    f"Rp {_today['profit_ah'].sum() if not _today.empty else 0:+,.0f}")
                st.metric(
                    "Total Profit Kemarin AH "
                    f"({(hari_ini - timedelta(days=1)).isoformat()}, "
                    "dalam 7 Hari)",
                    f"Rp {_yday['profit_ah'].sum() if not _yday.empty else 0:+,.0f}")
                st.metric("Taruhan AH (7 Hari)", f"{total_bets} (menang {win_count})")
                st.metric("Total Pertandingan (7 Hari)",
                          f"{_n_match_7d_ah}")
                if total_stake > 0:
                    st.metric("ROI AH (7 Hari)", f"{total_profit / total_stake * 100:+.1f}%")
    else:
        st.info("Taruhan AH sekarang Paper flat Rp100.000; "
                "riwayat hariannya di bawah.")

    # ===== ACCORDION RIWAYAT 7 HARI (seperti tab BTTS/1X2) =====
    # Sebelumnya tab AH hanya menampilkan metrik agregat tanpa daftar match.
    # Semua match settle, termasuk yang belum punya prediction_ah,
    # supaya jumlahnya sama dengan tab OU / metrik total pertandingan.
    df_all = raw.copy()
    df_all['settlement_dt'] = pd.to_datetime(df_all.get('settlement_time'), errors='coerce')
    df_all = df_all.dropna(subset=['settlement_dt'])
    df_all['tanggal'] = _ko_tanggal_series(df_all)

    hari_ini = _wib_today()
    start_date = hari_ini - timedelta(days=6)
    df_all = df_all[(df_all['tanggal'] >= start_date) & (df_all['tanggal'] <= hari_ini)].copy()
    df_all = df_all.sort_values('settlement_dt', ascending=False)

    if df_all.empty:
        st.info("Tidak ada pertandingan AH (termasuk NO BET) dalam 7 hari terakhir.")
        return

    profit_map = {}
    result_map = {}
    if not bets_df.empty and 'match_uid' in bets_df.columns:
        valid_bets = bets_df[pd.to_numeric(bets_df['profit_ah'], errors='coerce').notna()]
        profit_map = dict(zip(valid_bets['match_uid'], valid_bets['profit_ah']))
        result_map = dict(zip(valid_bets['match_uid'], valid_bets['result_ah']))

    st.markdown("### Riwayat AH (7 Hari) — Semua Status")
    _daily_caption()
    _baseline_ah_lbl = load_settlement_baseline()
    _base_uids_ah_lbl = (set(_baseline_ah_lbl.get("match_uids", []))
                         if _baseline_ah_lbl else set())
    grouped_all = df_all.groupby('tanggal')
    for tgl, group in sorted(grouped_all, key=lambda x: x[0], reverse=True):
        if tgl == hari_ini:
            label = "Hari Ini"
        elif tgl == hari_ini - timedelta(days=1):
            label = "Kemarin"
        else:
            label = pd.Timestamp(tgl).strftime("%A, %d %B %Y")

        with st.expander(_daily_label(
                label, group, 'ah', _base_uids_ah_lbl)):
            group_sorted = group.sort_values('settlement_dt', ascending=False)
            for _, row in group_sorted.iterrows():
                home = safe_html(str(row.get('home_team', '')))
                away = safe_html(str(row.get('away_team', '')))
                league = safe_html(str(row.get('league_name', '')))
                pred = str(row.get('prediction_ah', '')).strip().upper()
                home_goals = int(row.get('home_goals', 0) or 0)
                away_goals = int(row.get('away_goals', 0) or 0)
                score = f"{home_goals}-{away_goals}"

                match_uid = row.get('match_uid')
                try:
                    stake_ah = float(row.get('stake_ah', 0) or 0)
                except (TypeError, ValueError):
                    stake_ah = 0.0
                if pd.isna(stake_ah):
                    stake_ah = 0.0

                if pred in ('', 'NAN', 'NONE') and str(
                        row.get('ah_no_bet_reason') or '') != 'incomplete_data':
                    # Match lama sebelum AH dicatat: tampil apa adanya,
                    # bukan NO BET dan tidak dinilai benar/salah.
                    bg = "#334155"
                    pred_str = "AH tidak tersedia"
                    status_str = ""
                elif is_paper_ah(row.to_dict()):
                    top_pick = pred if pred in ('HOME', 'AWAY') else ah_top_pick(row.to_dict())
                    display_line = _safe_float(row.get('ah_display_line'))
                    if display_line is None and top_pick:
                        internal_line = _safe_float(row.get('ah_line'))
                        display_line = (
                            display_ah_line(internal_line, top_pick)
                            if internal_line is not None else None)
                    pred_str = (
                        f"Paper AH {top_pick} {display_line:+.2f}"
                        if top_pick and display_line is not None
                        else "Paper AH")
                    _hypo = paper_ah_hypothetical_stake(row)
                    _odds = _safe_float(row.get('ah_selected_odds'))
                    _paper_profit = 0.0
                    _paper_result = ""
                    if _hypo > 0 and top_pick and _odds and _odds > 1:
                        _paper_profit, _paper_result = settle_ah(
                            home_goals, away_goals,
                            _safe_float(row.get('ah_line')) or 0.0,
                            top_pick, _hypo, _odds)
                    if _hypo > 0:
                        status_str = (
                            f"Paper flat Rp{_hypo:,.0f} | "
                            f"{_paper_result} | profit paper "
                            f"Rp {_paper_profit:+,.0f}")
                        bg = paper_history_bg(_paper_result)
                    else:
                        # Paper AH NO BET stake Rp0 tetap dinilai
                        # benar/salah dan diberi warna menang/kalah/push.
                        _verdict = ah_nobet(row.to_dict())
                        status_str = format_no_bet_status(_verdict)
                        bg = paper_history_bg(_verdict)
                elif pred == 'NO BET' or stake_ah <= 0:
                    # Tampilkan pilihan model (sisi + line) dan label
                    # NO BET eksplisit beserta verdict-nya.
                    top_pick = ah_top_pick(row.to_dict())
                    display_line = _safe_float(row.get('ah_display_line'))
                    if display_line is None and top_pick:
                        internal_line = _safe_float(row.get('ah_line'))
                        display_line = (
                            display_ah_line(internal_line, top_pick)
                            if internal_line is not None else None)
                    if top_pick and display_line is not None:
                        pred_str = f"{top_pick} {display_line:+.2f}"
                    elif top_pick:
                        pred_str = top_pick
                    else:
                        pred_str = "NO BET"
                    # NO BET tetap dinilai benar/salah (sisi favorit EV vs FT).
                    verdict = ah_nobet(row.to_dict())
                    status_str = format_no_bet_status(verdict)
                    _nb_odds = _safe_float(row.get('ah_selected_odds'))
                    if _nb_odds is None and top_pick:
                        _nb_odds = _safe_float(row.get(
                            'ah_home_odds' if top_pick == 'HOME'
                            else 'ah_away_odds'))
                    _nb_ev = _safe_float(row.get('ah_selected_ev'))
                    if _nb_ev is None and top_pick:
                        _nb_ev = _safe_float(row.get(
                            'ev_ah_home' if top_pick == 'HOME'
                            else 'ev_ah_away'))
                    if _nb_odds is not None and _nb_odds > 1:
                        status_str += f" | @{_nb_odds:.2f}"
                    if _nb_ev is not None:
                        status_str += f" | EV {_nb_ev:+.1%}"
                    bg = outcome_bg(verdict)
                else:
                    try:
                        line = float(row.get('ah_line', 0) or 0)
                    except (TypeError, ValueError):
                        line = 0.0
                    odds_col = 'ah_home_odds' if pred == 'HOME' else 'ah_away_odds'
                    try:
                        odds_ah = float(row.get(odds_col, 0) or 0)
                    except (TypeError, ValueError):
                        odds_ah = 0.0
                    profit_val = float(profit_map.get(match_uid, 0.0)) if match_uid in profit_map else 0.0
                    result = str(result_map.get(match_uid, 'UNKNOWN')).upper()
                    bg = outcome_bg(result)
                    # Line tampil konvensi bandar (display_ah_line): angka di
                    # samping tim = voor yang diterima tim itu.
                    line_txt = f" {display_ah_line(line, pred):+.2f}"
                    pred_str = f"{pred}{line_txt}"
                    profit_str = f"Rp {profit_val:+,.0f}"
                    if odds_ah > 0:
                        status_str = f"@{odds_ah:.2f} | Stake: Rp{stake_ah:,.0f} | {result} | {profit_str}"
                    else:
                        status_str = f"Stake: Rp{stake_ah:,.0f} | {result} | {profit_str}"

                _conf_side = pred if pred in ('HOME', 'AWAY') else ah_top_pick(row.to_dict())
                _conf_text = ah_confidence_text(row, _conf_side)
                st.markdown(
                    f"<div style='background-color:{bg}; padding:8px; border-radius:8px; "
                    f"margin:4px 0; color:white;'>"
                    f"<strong>{home} vs {away}</strong> | {league} | Pred: {pred_str} | "
                    f"Skor: {score} | {_conf_text} | {status_str}"
                    f"</div>", unsafe_allow_html=True
                )


def render_btts_history(session: SessionManager, storage: StorageProvider):
    st.subheader("🤝 BTTS History")
    try:
        raw = storage.load_dataframe(ResourceRegistry.HISTORY)
    except:
        raw = pd.DataFrame()
    if raw.empty:
        st.info("Belum ada data history.")
        return

    _render_info_cards(raw, ['btts_rec', 'btts_shadow'])
    if 'recommendation_btts' not in raw.columns:
        st.info("Data BTTS belum tersedia di history.")
        return

    df = raw.dropna(subset=['recommendation_btts']).copy()

    # Pisahkan taruhan aktif dan NO BET untuk metrik
    bets_df = df[df['recommendation_btts'] != 'NO BET'].copy()
    nobet_df = df[df['recommendation_btts'] == 'NO BET'].copy()

    # ===== METRIK AKURASI PREDIKSI (pasar dijeda) =====
    # Akumulasi bukan nominal Rp, tapi hitungan prediksi benar/salah.
    if not nobet_df.empty:
        nobet_df['settlement_dt'] = pd.to_datetime(nobet_df.get('settlement_time'), errors='coerce')
        nobet_df = nobet_df.dropna(subset=['settlement_dt'])
        nobet_df['tanggal'] = nobet_df['settlement_dt'].dt.date
        counts_all = count_verdicts(nobet_df.to_dict('records'), btts_nobet)
        hari_ini = datetime.now().date()
        start_date = hari_ini - timedelta(days=6)
        nobet_7d = nobet_df[(nobet_df['tanggal'] >= start_date) & (nobet_df['tanggal'] <= hari_ini)]
        counts_7d = count_verdicts(nobet_7d.to_dict('records'), btts_nobet)
        total_all = counts_all['BENAR'] + counts_all['SALAH']
        total_7d = counts_7d['BENAR'] + counts_7d['SALAH']
        acc_all = counts_all['BENAR'] / total_all * 100 if total_all > 0 else 0.0
        acc_7d = counts_7d['BENAR'] / total_7d * 100 if total_7d > 0 else 0.0
        st.metric("Prediksi BTTS (Semua)", f"{counts_all['BENAR']} Benar / {counts_all['SALAH']} Salah ({acc_all:.0f}%)")
        st.metric("Prediksi BTTS (7 Hari)", f"{counts_7d['BENAR']} Benar / {counts_7d['SALAH']} Salah ({acc_7d:.0f}%)")

    # ===== METRIK TARUHAN AKTIF =====
    if not bets_df.empty:
        bets_df['settlement_dt'] = pd.to_datetime(bets_df.get('settlement_time'), errors='coerce')
        bets_df = bets_df.dropna(subset=['settlement_dt'])
        bets_df['tanggal'] = bets_df['settlement_dt'].dt.date

        if 'profit_btts' not in bets_df.columns:
            bets_df['profit_btts'] = np.nan
        if 'result_btts' not in bets_df.columns:
            bets_df['result_btts'] = None

        for idx, row in bets_df.iterrows():
            if pd.notna(row.get('profit_btts')):
                continue
            pred = str(row.get('recommendation_btts', '')).strip().upper()
            try:
                stake = float(row.get('stake_btts', 0) or 0)
            except (TypeError, ValueError):
                stake = 0.0
            try:
                actual_btts = int(row.get('actual_btts', 0) or 0)
            except (TypeError, ValueError):
                actual_btts = 0
            odds_col = 'market_odds_btts_yes' if pred == 'YES' else 'market_odds_btts_no'
            try:
                market_odds = float(row.get(odds_col, 0) or 0)
            except (TypeError, ValueError):
                market_odds = 0.0
            if pred in ('YES', 'NO') and stake > 0 and market_odds > 1:
                won = (pred == 'YES' and actual_btts == 1) or (pred == 'NO' and actual_btts == 0)
                profit = stake * (market_odds - 1) if won else -stake
                bets_df.at[idx, 'profit_btts'] = profit
                bets_df.at[idx, 'result_btts'] = 'WIN' if profit > 0 else 'LOSE'

        valid_profit = pd.to_numeric(bets_df['profit_btts'], errors='coerce').notna()
        bets_df = bets_df[valid_profit].copy()
        if bets_df.empty:
            st.info("Data profit BTTS belum tersedia di history.")
        else:
            bets_df['profit_btts'] = pd.to_numeric(bets_df['profit_btts'], errors='coerce').fillna(0.0)

            hari_ini = datetime.now().date()
            start_date = hari_ini - timedelta(days=6)
            bets_df_7d = bets_df[(bets_df['tanggal'] >= start_date) & (bets_df['tanggal'] <= hari_ini)].copy()
            if bets_df_7d.empty:
                st.info("Tidak ada data BTTS aktif dalam 7 hari terakhir.")
            else:
                total_profit = bets_df_7d['profit_btts'].sum()
                total_bets = len(bets_df_7d)
                win_count = (bets_df_7d['result_btts'].astype(str).str.upper() == 'WIN').sum()
                total_stake = pd.to_numeric(bets_df_7d.get('stake_btts', 0), errors='coerce').fillna(0).sum()

                if total_bets > 0:
                    win_rate = win_count / total_bets * 100
                    roi = total_profit / total_stake * 100 if total_stake > 0 else 0.0
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Win Rate", f"{win_rate:.1f}%")
                    col2.metric("ROI", f"{roi:.1f}%")
                    col3.metric("Akurasi", f"{win_count}/{total_bets}")

    # ===== ACCORDION GABUNGAN 7 HARI =====
    df_all = raw.dropna(subset=['recommendation_btts']).copy()
    df_all['settlement_dt'] = pd.to_datetime(df_all.get('settlement_time'), errors='coerce')
    df_all = df_all.dropna(subset=['settlement_dt'])
    df_all['tanggal'] = _ko_tanggal_series(df_all)

    hari_ini = _wib_today()
    start_date = hari_ini - timedelta(days=6)
    df_all = df_all[(df_all['tanggal'] >= start_date) & (df_all['tanggal'] <= hari_ini)].copy()
    df_all = df_all.sort_values('settlement_dt', ascending=False)

    if df_all.empty:
        st.info("Tidak ada pertandingan BTTS (termasuk NO BET) dalam 7 hari terakhir.")
        return

    profit_map = {}
    result_map = {}
    if not bets_df.empty and 'match_uid' in bets_df.columns:
        valid_bets = bets_df[pd.to_numeric(bets_df['profit_btts'], errors='coerce').notna()]
        profit_map = dict(zip(valid_bets['match_uid'], valid_bets['profit_btts']))
        result_map = dict(zip(valid_bets['match_uid'], valid_bets['result_btts']))

    st.markdown("### Riwayat BTTS (7 Hari) — Semua Status")
    _daily_caption()
    grouped_all = df_all.groupby('tanggal')
    for tgl, group in sorted(grouped_all, key=lambda x: x[0], reverse=True):
        if tgl == hari_ini:
            label = "Hari Ini"
        elif tgl == hari_ini - timedelta(days=1):
            label = "Kemarin"
        else:
            label = pd.Timestamp(tgl).strftime("%A, %d %B %Y")

        with st.expander(_daily_label(label, group, 'btts_rec')):
            group_sorted = group.sort_values('settlement_dt', ascending=False)
            for _, row in group_sorted.iterrows():
                home = safe_html(str(row.get('home_team','')))
                away = safe_html(str(row.get('away_team','')))
                league = safe_html(str(row.get('league_name', '')))
                pred = row.get('recommendation_btts')
                home_goals = int(row.get('home_goals', 0) or 0)
                away_goals = int(row.get('away_goals', 0) or 0)
                score = f"{home_goals}-{away_goals}"

                match_uid = row.get('match_uid')
                try:
                    stake_btts = float(row.get('stake_btts', 0) or 0)
                except (TypeError, ValueError):
                    stake_btts = 0.0

                if pred == 'NO BET' or stake_btts <= 0:
                    # Tampilkan pilihan model (YES/NO) saja — tanpa
                    # tulisan NO BET, verdict cukup ✓ BENAR / ✗ SALAH.
                    top_pick = btts_top_pick(row.to_dict())
                    pred_str = top_pick if top_pick else "NO BET"
                    # NO BET tetap dinilai benar/salah (arah model vs BTTS aktual).
                    verdict = btts_nobet(row.to_dict())
                    bg = outcome_bg(verdict)
                    status_str = ("✓ BENAR" if verdict == "BENAR" else
                                      "✗ SALAH" if verdict == "SALAH" else "")
                else:
                    pred_str = str(pred)
                    if pred == 'YES':
                        odds_col = 'market_odds_btts_yes'
                    else:
                        odds_col = 'market_odds_btts_no'
                    try:
                        odds_btts = float(row.get(odds_col, 0) or 0)
                    except (TypeError, ValueError):
                        odds_btts = 0.0
                    profit_val = float(profit_map.get(match_uid, 0.0)) if match_uid in profit_map else 0.0
                    result = result_map.get(match_uid, 'UNKNOWN')
                    bg = outcome_bg(result)
                    profit_str = f"Rp {profit_val:+,.0f}"
                    if odds_btts > 0:
                        status_str = f"@{odds_btts:.2f} | Stake: Rp{stake_btts:,.0f} | {profit_str}"
                    else:
                        status_str = f"Stake: Rp{stake_btts:,.0f} | {profit_str}"

                st.markdown(
                    f"<div style='background-color:{bg}; padding:8px; border-radius:8px; "
                    f"margin:4px 0; color:white;'>"
                    f"<strong>{home} vs {away}</strong> | {league} | Pred: {pred_str} | "
                    f"Skor: {score} | {status_str}"
                    f"</div>", unsafe_allow_html=True
                )


def render_history(session: SessionManager, storage: StorageProvider):
    st.subheader("📜 History Manager")
    try: raw = storage.load_dataframe(ResourceRegistry.HISTORY)
    except: raw = pd.DataFrame()
    if raw.empty: st.warning("History kosong."); return
    if 'settlement_time' in raw.columns: raw = raw.sort_values('settlement_time', ascending=False)

    flash = st.session_state.pop("_score_correction_flash", None)
    if flash:
        st.success(flash)

    if (correct_settled_score is not None and closing_defaults is not None
            and format_correction_success is not None
            and 'match_uid' in raw.columns):
        with st.expander("✏️ Koreksi Skor & Closing Odds Pertandingan Sudah Settle"):
            st.caption(
                "Untuk salah input HT/FT dan/atau closing odds. Koreksi "
                "memperbarui History, dataset_with_goal, dan dataset yang "
                "memuat match yang sama. Skor berubah menghitung ulang "
                "hasil/profit OU, AH, CS, 1X2, dan BTTS; koreksi closing "
                "saja hanya memperbarui closing odds dan CLV. Tanggal "
                "settlement tidak diubah. Kosong = tidak ada data.")
            recent = raw.head(100).copy()
            options = []
            labels = {}
            for _, row in recent.iterrows():
                uid = str(row.get('match_uid'))
                if uid in labels:
                    continue
                options.append(uid)
                labels[uid] = (
                    f"{row.get('settlement_time')} UTC — "
                    f"{row.get('home_team')} vs {row.get('away_team')} "
                    f"(FT {row.get('home_goals')}-{row.get('away_goals')})")
            selected_uid = st.selectbox(
                "Pertandingan", options,
                format_func=lambda uid: labels.get(uid, uid),
                key="score_correction_match")
            selected = recent[
                recent['match_uid'].astype(str) == str(selected_uid)].iloc[0]

            def _score_value(column):
                try:
                    return int(float(selected.get(column)))
                except (TypeError, ValueError):
                    return 0

            key_suffix = str(selected_uid)
            c1, c2 = st.columns(2)
            with c1:
                ht_home = st.number_input(
                    "HT Home aktual", min_value=0, step=1,
                    value=_score_value('home_ht_goals'),
                    key=f"corr_ht_home_{key_suffix}")
            with c2:
                ht_away = st.number_input(
                    "HT Away aktual", min_value=0, step=1,
                    value=_score_value('away_ht_goals'),
                    key=f"corr_ht_away_{key_suffix}")
            c3, c4 = st.columns(2)
            with c3:
                ft_home = st.number_input(
                    "FT Home aktual", min_value=0, step=1,
                    value=_score_value('home_goals'),
                    key=f"corr_ft_home_{key_suffix}")
            with c4:
                ft_away = st.number_input(
                    "FT Away aktual", min_value=0, step=1,
                    value=_score_value('away_goals'),
                    key=f"corr_ft_away_{key_suffix}")

            # Closing odds tersimpan ter-load sebagai default; 0/kosong
            # di form berarti tidak ada data. Satu pasar harus lengkap
            # atau kosong semua (divalidasi di score_correction).
            _close = closing_defaults(selected.to_dict())

            def _close_num(column):
                value = _close.get(column)
                return float(value) if value is not None else 0.0

            st.markdown(
                "**Closing odds** — record prematch terakhir sebelum "
                "kickoff aktual. Garis AH internal: positif = home "
                "memberi voor, negatif = away memberi voor.")
            cc1, cc2, cc3 = st.columns(3)
            with cc1:
                corr_close_ou_line = st.number_input(
                    "Close OU Line", step=0.25, format="%.2f",
                    value=_close_num('close_ou_line'),
                    key=f"corr_cloul_{key_suffix}")
            with cc2:
                corr_close_over = st.number_input(
                    "Close Over", min_value=0.0, step=0.01, format="%.2f",
                    value=_close_num('close_over_odds'),
                    key=f"corr_clo_{key_suffix}")
            with cc3:
                corr_close_under = st.number_input(
                    "Close Under", min_value=0.0, step=0.01, format="%.2f",
                    value=_close_num('close_under_odds'),
                    key=f"corr_clu_{key_suffix}")
            cc4, cc5, cc6 = st.columns(3)
            with cc4:
                corr_close_ah_line = st.number_input(
                    "Close AH Line (internal)", step=0.25, format="%.2f",
                    value=_close_num('close_ah_line_internal'),
                    key=f"corr_clahl_{key_suffix}")
            with cc5:
                corr_close_ah_home = st.number_input(
                    "Close AH Home", min_value=0.0, step=0.01, format="%.2f",
                    value=_close_num('close_ah_home_odds'),
                    key=f"corr_clahh_{key_suffix}")
            with cc6:
                corr_close_ah_away = st.number_input(
                    "Close AH Away", min_value=0.0, step=0.01, format="%.2f",
                    value=_close_num('close_ah_away_odds'),
                    key=f"corr_claha_{key_suffix}")
            cc7, cc8, cc9 = st.columns(3)
            with cc7:
                corr_close_1x2_home = st.number_input(
                    "Close 1X2 Home", min_value=0.0, step=0.01, format="%.2f",
                    value=_close_num('close_1x2_home_odds'),
                    key=f"corr_cl1h_{key_suffix}")
            with cc8:
                corr_close_1x2_draw = st.number_input(
                    "Close 1X2 Draw", min_value=0.0, step=0.01, format="%.2f",
                    value=_close_num('close_1x2_draw_odds'),
                    key=f"corr_cl1d_{key_suffix}")
            with cc9:
                corr_close_1x2_away = st.number_input(
                    "Close 1X2 Away", min_value=0.0, step=0.01, format="%.2f",
                    value=_close_num('close_1x2_away_odds'),
                    key=f"corr_cl1a_{key_suffix}")
            corr_closing_source = st.text_input(
                "Sumber closing odds",
                value=_close.get('closing_source') or '',
                key=f"corr_clsrc_{key_suffix}")
            cc10, cc11, cc12 = st.columns(3)
            with cc10:
                corr_close_ou_record = st.text_input(
                    "Waktu record closing OU (UTC ISO)",
                    value=_close.get('close_ou_record_at') or '',
                    key=f"corr_clout_{key_suffix}")
            with cc11:
                corr_close_ah_record = st.text_input(
                    "Waktu record closing AH (UTC ISO)",
                    value=_close.get('close_ah_record_at') or '',
                    key=f"corr_claht_{key_suffix}")
            with cc12:
                corr_close_1x2_record = st.text_input(
                    "Waktu record closing 1X2 (UTC ISO)",
                    value=_close.get('close_1x2_record_at') or '',
                    key=f"corr_cl1t_{key_suffix}")
            st.caption("Provenance closing OU: raw timestamp + offset zona terverifikasi dikonversi ke UTC eksplisit; kosong tidak dikarang.")
            cc13, cc14, cc15 = st.columns(3)
            with cc13:
                corr_close_ou_raw = st.text_input(
                    "Raw timestamp closing OU",
                    value=_close.get('close_ou_record_at_raw') or '',
                    key=f"corr_clouraw_{key_suffix}")
            with cc14:
                corr_close_ou_offset = st.text_input(
                    "Offset zona closing OU (menit, mis. 360)",
                    value=str(_close.get(
                        'close_ou_timezone_offset_minutes') or ''),
                    key=f"corr_clouoff_{key_suffix}")
            with cc15:
                corr_close_ou_verified = st.checkbox(
                    "Offset zona closing OU terverifikasi",
                    value=bool(_close.get('close_ou_timezone_verified')),
                    key=f"corr_clouver_{key_suffix}")
            cc16, cc17, cc18 = st.columns(3)
            with cc16:
                corr_close_ou_source = st.text_input(
                    "Source closing OU",
                    value=_close.get('close_ou_source') or '',
                    key=f"corr_clousrc_{key_suffix}")
            with cc17:
                corr_close_ou_bookmaker = st.text_input(
                    "Bookmaker closing OU",
                    value=_close.get('close_ou_bookmaker') or '',
                    key=f"corr_cloubm_{key_suffix}")
            with cc18:
                corr_close_ou_cid = st.text_input(
                    "CID bookmaker closing OU",
                    value=_close.get('close_ou_bookmaker_cid') or '',
                    key=f"corr_cloucid_{key_suffix}")
            corr_close_ou_record_id = st.text_input(
                "Record ID closing OU",
                value=_close.get('close_ou_record_id') or '',
                key=f"corr_clourid_{key_suffix}")

            if st.button("💾 Simpan Koreksi Skor & Closing Odds",
                         key=f"corr_save_{key_suffix}"):
                try:
                    def _odds_or_none(value):
                        return float(value) if float(value) != 0 else None

                    closing_odds = {
                        'close_ou_line': (
                            float(corr_close_ou_line)
                            if corr_close_ou_line != 0
                            or corr_close_over != 0
                            or corr_close_under != 0 else None),
                        'close_over_odds': _odds_or_none(corr_close_over),
                        'close_under_odds': _odds_or_none(corr_close_under),
                        'close_ou_record_at': corr_close_ou_record,
                        'close_ah_line_internal': (
                            float(corr_close_ah_line)
                            if corr_close_ah_line != 0
                            or corr_close_ah_home != 0
                            or corr_close_ah_away != 0 else None),
                        'close_ah_home_odds': _odds_or_none(
                            corr_close_ah_home),
                        'close_ah_away_odds': _odds_or_none(
                            corr_close_ah_away),
                        'close_ah_record_at': corr_close_ah_record,
                        'close_1x2_home_odds': _odds_or_none(
                            corr_close_1x2_home),
                        'close_1x2_draw_odds': _odds_or_none(
                            corr_close_1x2_draw),
                        'close_1x2_away_odds': _odds_or_none(
                            corr_close_1x2_away),
                        'close_1x2_record_at': corr_close_1x2_record,
                        'closing_source': corr_closing_source,
                        'close_ou_record_at_raw': corr_close_ou_raw,
                        'close_ou_timezone_offset_minutes': corr_close_ou_offset,
                        'close_ou_timezone_verified': corr_close_ou_verified,
                        'close_ou_source': corr_close_ou_source,
                        'close_ou_bookmaker': corr_close_ou_bookmaker,
                        'close_ou_bookmaker_cid': corr_close_ou_cid,
                        'close_ou_record_id': corr_close_ou_record_id,
                    }
                    summary = correct_settled_score(
                        storage, str(selected_uid),
                        int(ht_home), int(ht_away),
                        int(ft_home), int(ft_away),
                        closing_odds=closing_odds)
                    st.session_state["_score_correction_flash"] = (
                        format_correction_success(summary))
                    st.rerun()
                except Exception as exc:
                    st.error(f"Koreksi gagal: {exc}")

    st.caption(
        "settlement_time tersimpan sebagai waktu server UTC "
        "(pd.Timestamp.now() di Streamlit Cloud); label UTC ditampilkan "
        "eksplisit agar tidak terbaca sebagai WIB.")
    _hist_view = raw.head(20).copy()
    _pc = ProfitCalculator()
    _statuses = []
    for _, _row in _hist_view.iterrows():
        _rd = _row.to_dict()
        if is_paper_ou(_rd) and _paper_ou_side(_rd):
            # TARUHAN paper stake nyata 0 bukan NO BET: nilai hasil
            # paper flat-nya, profit nyata tetap Rp0.
            _prow = dict(_rd)
            _prow['stake'] = paper_ou_hypothetical_stake(_rd)
            _prow['prediction'] = _paper_ou_side(_rd)
            _line = _safe_float(_prow.get('ou_model_line'))
            if _line is not None:
                _prow['current_ou'] = _line
            _sel = _safe_float(_prow.get('ou_selected_odds'))
            if _sel is not None:
                _prow['current_over_odds'
                      if _paper_ou_side(_rd) == 'OVER'
                      else 'current_under_odds'] = _sel
            _status = f"Paper OU {_pc.calculate(_prow, 100000)[1]}"
        elif is_paper_ou(_rd):
            _status = (f"Paper OU "
                       f"{format_no_bet_status(ou_nobet(_rd))}")
        else:
            _status = _pc.calculate(_rd, 100000)[1]
            if _status == 'NO BET':
                _status = format_no_bet_status(ou_nobet(_rd))
        _statuses.append(_status)
    _hist_view['status_ou'] = _statuses
    _hist_view['shadow_htbtts_ls'] = [
        (shadow_line(_r.to_dict()) or ('', None))[0]
        for _, _r in _hist_view.iterrows()]
    _hist_view = _hist_view.rename(columns={
        'settlement_time': 'settlement_time (UTC)'})
    st.dataframe(style_outcome_table(_hist_view[[
        'settlement_time (UTC)', 'home_team', 'away_team', 'prediction',
        'recommendation', 'status_ou', 'shadow_htbtts_ls',
        'home_goals', 'away_goals']]))


def render_cs_history(session: SessionManager, storage: StorageProvider):
    st.subheader("🎯 Correct Score History")
    try:
        raw = storage.load_dataframe(ResourceRegistry.HISTORY)
    except:
        raw = pd.DataFrame()
    if raw.empty:
        st.info("Belum ada data.")
        return

    base_cols = ['settlement_time','home_team','away_team','home_goals','away_goals']
    cs_cols = ['cs_score_1','cs_score_2','cs_score_3','cs_profit',
               'cs_stake_1','cs_stake_2','cs_stake_3']
    available_cs = [c for c in cs_cols if c in raw.columns]
    available_cols = base_cols + available_cs
    if 'cs_profit' not in available_cols:
        st.info("Data correct score belum tersedia di history.")
        return

    df = raw[available_cols].copy()
    df['settlement_time'] = pd.to_datetime(df['settlement_time'], errors='coerce')
    df = df.dropna(subset=['settlement_time'])
    df['tanggal'] = df['settlement_time'].dt.date

    df['cs_profit'] = pd.to_numeric(df['cs_profit'], errors='coerce')
    df = df.dropna(subset=['cs_profit']).copy()
    if df.empty:
        st.info("Data profit Correct Score belum tersedia di history.")
        return

    # Nominal profit hanya dari taruhan CS nyata (stake > 0, atau baris
    # legacy tanpa kolom stake). Baris CS dijeda (stake 0) profit-nya
    # palsu bila dihitung — baris itu dinilai benar/salah saja.
    for _c in ('cs_stake_1', 'cs_stake_2', 'cs_stake_3'):
        if _c not in df.columns:
            df[_c] = np.nan
        df[_c] = pd.to_numeric(df[_c], errors='coerce')
    df['_cs_active'] = (
        (df[['cs_stake_1', 'cs_stake_2', 'cs_stake_3']] > 0).any(axis=1)
        | df[['cs_stake_1', 'cs_stake_2', 'cs_stake_3']].isna().all(axis=1))
    accumulated_profit_cs = df.loc[df['_cs_active'], 'cs_profit'].sum()
    st.metric("Profit Akumulasi Correct Score (taruhan aktif)",
              f"Rp {accumulated_profit_cs:+,.0f}")

    hari_ini = datetime.now().date()
    start_date = hari_ini - timedelta(days=6)
    df = df[(df['tanggal'] >= start_date) & (df['tanggal'] <= hari_ini)].copy()
    if df.empty:
        st.info("Tidak ada data Correct Score dalam 7 hari terakhir.")
        return
    df = df.sort_values('settlement_time', ascending=False)

    total_cs_profit = df.loc[df['_cs_active'], 'cs_profit'].sum()
    st.metric("Total Profit Correct Score (7 Hari, taruhan aktif)",
              f"Rp {total_cs_profit:+,.0f}")

    wins = 0
    total_bets = len(df)
    for _, row in df.iterrows():
        home_goals = int(row.get('home_goals', 0) or 0)
        away_goals = int(row.get('away_goals', 0) or 0)
        for i in range(1, 4):
            score_str = row.get(f'cs_score_{i}')
            if score_str:
                try:
                    h, a = map(int, score_str.split(':'))
                    if h == home_goals and a == away_goals:
                        wins += 1
                        break
                except:
                    pass
    win_rate = (wins / total_bets * 100) if total_bets > 0 else 0
    st.metric("Prediksi CS tepat (7 Hari)",
              f"{wins} Benar / {total_bets - wins} Salah ({win_rate:.1f}%)")

    df.loc[~df['_cs_active'], 'cs_profit'] = 0.0
    display_cols = [c for c in base_cols + ['cs_score_1', 'cs_score_2',
                                            'cs_score_3', 'cs_profit']
                    if c in df.columns]
    st.dataframe(style_outcome_table(df[display_cols]))


def render_ou_parlay(session: SessionManager, storage: StorageProvider):
    """Tab sendiri Parlay OU (Ery 2026-12-14): minimal 3 match.

    Default ringan: hanya aturan yang tampil. Evaluator berat lazy di
    balik checkbox dan hanya dihitung bila tab ini dibuka + checkbox
    dicentang, agar home/cold start tidak terbebani. Shadow pencatatan
    saja, bukan rekomendasi taruhan; keputusan/stake produksi tetap.
    """
    st.subheader("🎯 Parlay OU")
    # Rekomendasi pre-match snapshot T-12/T-7/T-2/T-XI (Paper, riset
    # belum terbukti) di atas evaluator parlay lama; fail-open.
    # Amendemen pra-registrasi 24 Des 12:38 WIB: caption kriteria dibaca
    # dari manifest agar tidak kalah version-skew modul ter-cache.
    if render_snapshot_horizon is not None:
        try:
            render_snapshot_horizon(st, style_outcome_table)
        except Exception as _exc:
            st.info(
                "Rekomendasi snapshot horizon belum dapat ditampilkan "
                f"pada deploy ini ({_exc}). Evaluator parlay OU di bawah "
                "tetap jalan.")
    st.caption(
        "Shadow pencatatan parlay OU prospektif, minimal 3 match per "
        "parlay: hanya parlay 3, 4, dan 5 leg nested yang dinilai "
        "terpisah (tidak ada parlay 2 leg). Freeze tiap jam UTC dari "
        "snapshot exact Save Pending sebelum kickoff, pool kickoff "
        ">30 menit-3,5 jam, confidence R&D >=52% (blend pasar 80% + "
        "model 20% disusutkan ke 50%; legacy confidence tidak dipakai), "
        "EV shadow exact >0%, odds 1,70-2,10, garis 2,00-3,50, ranking "
        "EV lalu confidence, maksimum satu leg per liga, leg tidak "
        "dipakai ulang. Stake flat hipotetis Rp100.000, settlement "
        "Asian exact half/push. Bukan rekomendasi taruhan; keputusan, "
        "threshold, dan stake produksi tidak berubah.")
    if not st.checkbox("Tampilkan Evaluator Parlay OU (berat)",
                       value=False, key="show_ou_parlay_evaluator"):
        st.info(
            "Evaluator parlay OU belum dihitung. Centang checkbox di "
            "atas untuk melihat Pending/settle parlay 3/4/5 leg, hit, "
            "ROI, profit, drawdown, streak, Brier leg, CLV, dan daftar "
            "parlay/leg lengkap.")
        return
    try:
        hist = storage.load_dataframe(ResourceRegistry.HISTORY)
    except Exception:
        hist = pd.DataFrame()
    try:
        pending_cc = storage.load_dataframe(ResourceRegistry.PENDING)
    except Exception:
        pending_cc = pd.DataFrame()
    try:
        dataset_cc = storage.load_dataframe(
            ResourceRegistry.DATASET_WITH_GOAL)
    except Exception:
        dataset_cc = pd.DataFrame()
    # Shadow pencatatan parlay OU prospektif: freeze tiap jam dari
    # snapshot exact Save Pending. Bukan rekomendasi taruhan.
    st.markdown("**Evaluator Parlay OU Shadow (prospektif)**")
    if evaluate_ou_parlay_shadow is None:
        st.info(
            "Modul shadow parlay OU belum tersedia pada deploy ini. "
            "Keputusan OU produksi tidak berubah.")
    else:
        _ou_parlay_cols = lambda df: [c for c in df.columns if str(c).startswith(
            ("ou_parlay_", "match_uid", "home_goals", "away_goals",
             "close_ou", "close_over", "close_under", "settlement",
             "kickoff", "home_team", "away_team", "league_name",
             "league_code"))]
        try:
            ou_parlay_eval = _cached_by_data(
                "ou_parlay_shadow_eval",
                [(hist, _ou_parlay_cols(hist)),
                 (pending_cc, _ou_parlay_cols(pending_cc)),
                 (dataset_cc, _ou_parlay_cols(dataset_cc))],
                lambda: evaluate_ou_parlay_shadow(
                    hist, pending_df=pending_cc, dataset_df=dataset_cc))
        except Exception as e:
            ou_parlay_eval = None
            st.info(
                "Evaluator shadow parlay OU belum dapat dihitung "
                f"pada deploy ini ({e}). Keputusan OU produksi "
                "tidak berubah.")
        if ou_parlay_eval is not None:
            if not ou_parlay_eval.get("total_snapshot_n"):
                st.info(
                    "Belum ada snapshot shadow parlay OU, jadi parlay "
                    "3/4/5 leg masih kosong. Snapshot mulai tersimpan "
                    "pada Save Pending berikutnya; shadow tidak "
                    "memengaruhi taruhan.")
            else:
                ou_parlay_rows = []
                for _size in (3, 4, 5):
                    _values = ou_parlay_eval.get("groups", {}).get(_size, {})
                    _roi = _values.get("roi")
                    _hit_rate = _values.get("hit_rate")
                    _clv_mean = _values.get("clv_mean")
                    _clv_positive = _values.get("clv_positive")
                    _single_roi = _values.get("single_leg_roi")
                    ou_parlay_rows.append({
                        "Parlay": f"{_size} leg",
                        "Pending": _values.get("pending_n"),
                        "Settle": _values.get("settled_n"),
                        "Hit": _values.get("hit_n"),
                        "Hit rate": (
                            f"{_hit_rate:.1%}"
                            if _hit_rate is not None else "-"),
                        "Profit flat": _values.get("profit"),
                        "ROI": (
                            f"{_roi:+.1%}" if _roi is not None else "-"),
                        "Drawdown maks": _values.get("max_drawdown"),
                        "Streak menang maks": _values.get("max_win_streak"),
                        "Streak kalah maks": _values.get("max_lose_streak"),
                        "Brier leg shadow": _values.get("brier_shadow"),
                        "Brier leg pasar": _values.get("brier_market"),
                        "CLV leg n": _values.get("clv_n"),
                        "CLV leg rata-rata": (
                            f"{_clv_mean:+.2%}"
                            if _clv_mean is not None else "-"),
                        "CLV leg positif": (
                            f"{_clv_positive:.1%}"
                            if _clv_positive is not None else "-"),
                        "ROI leg single": (
                            f"{_single_roi:+.1%}"
                            if _single_roi is not None else "-"),
                    })
                st.dataframe(style_outcome_table(pd.DataFrame(ou_parlay_rows)), hide_index=True)
                st.caption(
                    f"Snapshot complete exact sebelum kickoff: "
                    f"{ou_parlay_eval.get('complete_snapshot_n', 0)} · "
                    f"eligible {ou_parlay_eval.get('eligible_snapshot_n', 0)} · "
                    f"tidak masuk evaluator: "
                    f"{ou_parlay_eval.get('incomplete_n', 0)} incomplete · "
                    f"{ou_parlay_eval.get('after_kickoff_n', 0)} "
                    "after_kickoff/late. Freeze tiap jam UTC, pool "
                    "kickoff >30 menit-3,5 jam, confidence R&D "
                    ">=52%, EV shadow exact >0%, odds 1,70-2,10, "
                    "garis 2,00-3,50, ranking EV lalu confidence, "
                    "maksimum satu leg per liga, leg tidak dipakai "
                    "ulang, parlay 3/4/5 leg nested terpisah "
                    "(minimal 3 match, tidak ada parlay 2 leg). Legacy "
                    "confidence tidak dipakai. Stake flat hipotetis "
                    "Rp100.000, settlement Asian exact half/push. "
                    "Pending hanya dihitung/didaftar; profit, ROI, "
                    "drawdown, streak, Brier leg shadow vs pasar, "
                    "dan CLV same-line hanya dari parlay settle. "
                    "Bukan rekomendasi taruhan; keputusan/stake "
                    "produksi tidak berubah.")
                _ou_parlay_list = []
                _ou_parlay_leg_list = []
                for _size in (3, 4, 5):
                    _group = ou_parlay_eval.get("groups", {}).get(_size, {})
                    for _parlay in _group.get("parlays", []):
                        _ou_parlay_list.append({
                            "Freeze UTC": _parlay.get("freeze_at"),
                            "Parlay": f"{_size} leg",
                            "Status": _parlay.get("status"),
                            "Leg": " + ".join(_parlay.get("leg_labels", [])),
                            "Odds produk": _parlay.get("odds_product"),
                            "Produk shadow": _parlay.get("shadow_product"),
                            "Return": _parlay.get("return_multiplier"),
                            "Profit flat": _parlay.get("profit"),
                        })
                    for _leg in _group.get("legs", []):
                        _ou_parlay_leg_list.append({
                            "Freeze UTC": _leg.get("freeze_at"),
                            "Parlay": f"{_size} leg",
                            "Match": _leg.get("match"),
                            "Liga": _leg.get("league_name"),
                            "Kickoff UTC": _leg.get("kickoff_utc"),
                            "Snapshot UTC": _leg.get("snapshot_at"),
                            "Tips OU": (
                                f"{_leg.get('side')} {_leg.get('line'):g}"
                                if _leg.get("line") is not None else "-"),
                            "Odds": _leg.get("odds"),
                            "Confidence R&D": _leg.get("confidence_shadow"),
                            "EV shadow": _leg.get("ev_shadow"),
                            "Conf segmen": _leg.get("conf_segment"),
                            "Seg n": _leg.get("segment_n"),
                            "Fair A expected": _leg.get("fair_a_expected"),
                            "Fair A odds": _leg.get("fair_a_odds"),
                            "Fair A searah": _leg.get("fair_a_same_direction"),
                            "Fair B expected": _leg.get("fair_b_expected"),
                            "Fair B odds": _leg.get("fair_b_odds"),
                            "Fair B searah": _leg.get("fair_b_same_direction"),
                            "FT": (
                                f"{_leg.get('home_goals')}-{_leg.get('away_goals')}"
                                if _leg.get("home_goals") is not None else "-"),
                            "Hasil leg": _leg.get("result"),
                            "Multiplier": _leg.get("multiplier"),
                            "CLV": _leg.get("clv"),
                        })
                if _ou_parlay_list:
                    st.markdown("**Daftar parlay OU shadow**")
                    st.dataframe(
                        style_outcome_table(pd.DataFrame(_ou_parlay_list)),
                        hide_index=True)
                if _ou_parlay_leg_list:
                    st.markdown("**Daftar leg parlay OU shadow**")
                    st.dataframe(
                        style_outcome_table(pd.DataFrame(_ou_parlay_leg_list)),
                        hide_index=True)


def _durable_model_provenance(storage):
    """(provenance, model_bytes) dari storage database, else lokal.

    Model+meta lokal di working tree tidak durable: redeploy
    me-reset model.pkl tracked ke versi repo sedangkan
    model_meta.json untracked bertahan -> model_sha256_mismatch
    sesudah latih ulang produksi (temuan verifikasi 18 Des 2026).
    Sumber sah adalah pasangan bytes+meta di storage database
    (repo privat); lokal hanya cermin/fallback mode offline.
    """
    if validate_model_meta is not None and storage is not None:
        try:
            meta = storage.load_json(ResourceRegistry.MODEL_META)
            data = storage.load_raw(ResourceRegistry.MODEL)
            if meta and data:
                return validate_model_meta(meta, model_bytes=data), data
        except Exception:
            pass
    if load_model_provenance is not None:
        return load_model_provenance(BASE_DIR), None
    return None, None


def render_learning(session: SessionManager, storage: StorageProvider):
    # Tombol ZIP PALING ATAS tab Learning, sebelum subheader/Latih/
    # checkbox/storage apa pun, fail-open di dalam helper-nya: tab
    # menggantung di evaluator/storage tidak boleh menyembunyikan
    # tombol unduh semua. Evaluator berat tetap lazy per checkbox.
    render_learning_zip_download("dl_learning_zip_top", storage)
    st.subheader("🧠 Learning Center")
    try:
        _history_exists = storage.exists(ResourceRegistry.HISTORY)
    except Exception:
        _history_exists = True  # fail open: jangan blokir tab
    if not _history_exists:
        st.warning("History kosong.")

    _model_prov, _durable_bytes = _durable_model_provenance(storage)
    if _model_prov is not None and _model_prov.get("status") != "valid":
        st.warning(
            "Provenance model belum valid ("
            + ", ".join(_model_prov.get("errors") or [])
            + "); prediksi baru dicap invalid dan tidak masuk "
            "evaluator prospektif sampai model dilatih ulang "
            "dengan meta sah.")
    if st.button("🚀 Latih Ulang Model"):
        if retrain_blocked(_model_prov):
            st.error(
                "Model dibekukan selama jendela uji prospektif "
                "(meta valid + frozen); latih ulang ditolak agar "
                "trained_through tidak bergeser.")
            st.stop()
        with st.spinner("Melatih..."):
            from xgboost import XGBRegressor, XGBClassifier
            from sklearn.calibration import CalibratedClassifierCV
            hist = storage.load_dataframe(ResourceRegistry.HISTORY)
            if 'totalgol_ft' not in hist.columns:
                hist['totalgol_ft'] = hist['home_goals'] + hist['away_goals']
            feats = [c for c in EXPECTED_FEATURES if c in hist.columns]
            X = hist[feats].fillna(0)
            y = hist['totalgol_ft']
            model_ou = XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.05, objective='count:poisson', random_state=42)
            model_ou.fit(X, y)

            model_btts = None
            if 'home_goals' in hist.columns and 'away_goals' in hist.columns:
                y_btts = ((hist['home_goals'] > 0) & (hist['away_goals'] > 0)).astype(int)
                xgb_btts = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
                calibrated_btts = CalibratedClassifierCV(estimator=xgb_btts, method='isotonic', cv=5)
                calibrated_btts.fit(X, y_btts)
                # P1-2: model_btts SUDAH terkalibrasi (CalibratedClassifierCV).
                # Jangan lagi menyimpan kunci 'btts_calibrator' terpisah yang
                # menduplikasi objek yang sama (duplikasi dihapus).
                model_btts = calibrated_btts

            # P1-2: latih kalibrator OU (Platt) dari probabilitas mentah yang
            # tersimpan di history vs hasil aktual. Disimpan sebagai JSON
            # (koefisien) di ou_calibrator.json supaya bisa di-commit sebagai
            # teks — model.pkl biner tidak bisa di-push lewat konektor GitHub.
            ou_cal_path = BASE_DIR / "ou_calibrator.json"
            try:
                try:
                    from utils import split_quarter_line, settle_basic
                except Exception as _exc:
                    _record_local_import_error('utils', _exc, critical=True)
                    raise RuntimeError(
                        'utils belum tersedia selama redeploy') from _exc
                from sklearn.linear_model import LogisticRegression
                import json as _json
                _probs, _ys = [], []
                for _, _row in hist.iterrows():
                    if pd.isna(_row.get('prob_over')) or pd.isna(_row.get('totalgol_ft')) or pd.isna(_row.get('current_ou')):
                        continue
                    _line = float(_row['current_ou'])
                    _tot = int(_row['totalgol_ft'])
                    _frac = 0.0
                    _pushed = False
                    for _L, _w in split_quarter_line(_line):
                        _res = settle_basic(_tot, _L, "OVER")
                        if _res == "WIN":
                            _frac += _w
                        elif _res == "PUSH":
                            _pushed = True
                    if _pushed and _frac == 0.0:
                        continue  # push penuh bukan hasil Over/Under
                    _probs.append(float(_row['prob_over']))
                    _ys.append(_frac)
                if len(_probs) >= 50:
                    _lr = LogisticRegression(C=1.0)
                    _lr.fit(np.array(_probs).reshape(-1, 1), (np.array(_ys) >= 0.5).astype(int))
                    _json.dump({
                        'method': 'platt',
                        'coef': float(_lr.coef_[0][0]),
                        'intercept': float(_lr.intercept_[0]),
                        'trained_on': len(_probs),
                    }, open(ou_cal_path, 'w'), indent=2)
                    st.info(f"Kalibrator OU dilatih dari {len(_probs)} match dan disimpan ke ou_calibrator.json.")
            except Exception as _e:
                st.warning(f"Kalibrator OU gagal dilatih ({_e}); memakai probabilitas mentah.")

            bundle = {
                'model_ou': model_ou, 'feature_cols': feats,
                'model_btts': model_btts,
                'calibrator': None
            }
            # Simpan pasangan model+meta DURABLE di storage database
            # (repo privat), meta terakhir sebagai titik commit:
            # file lokal working tree ter-reset redeploy dan
            # menimbulkan sha256 mismatch. Hash dari bytes persis
            # yang disimpan; trained_through = kickoff maks latih.
            import io as _io
            import joblib as _joblib
            _buf = _io.BytesIO()
            _joblib.dump(bundle, _buf)
            _model_bytes = _buf.getvalue()
            _kick_col = next((c for c in (
                "kickoff_time", "kickoff_utc", "match_date")
                if c in hist.columns), None)
            _trained_through = (
                hist[_kick_col].max() if _kick_col else None)
            _meta = (build_model_meta_from_bytes(
                _model_bytes, _trained_through, len(hist), frozen=True)
                if build_model_meta_from_bytes is not None else None)
            _durable_ok = False
            try:
                storage.save_raw(ResourceRegistry.MODEL, _model_bytes)
                if _meta is not None:
                    storage.save_json(ResourceRegistry.MODEL_META, _meta)
                _durable_ok = _meta is not None
            except Exception as _save_exc:
                st.warning(
                    "Model gagal disimpan durable ke storage database "
                    f"({_save_exc}); provenance akan invalid sesudah "
                    "redeploy sampai latih ulang berhasil disimpan.")
            try:  # cermin lokal mode offline, bukan sumber sah
                (BASE_DIR / "model.pkl").write_bytes(_model_bytes)
                if _meta is not None and write_model_meta is not None:
                    write_model_meta(BASE_DIR, _meta)
            except Exception:
                pass
            if _durable_ok:
                st.info("Model + meta provenance tersimpan durable "
                        "di storage database.")
            st.cache_resource.clear()
            st.cache_data.clear()
            if "evaluate_model_cache" in st.session_state: del st.session_state["evaluate_model_cache"]
            st.success(f"Model dilatih dari {len(hist)} data! (OU + BTTS)")

    st.markdown("---")
    # Lazy: evaluator model + CLV berat hanya dihitung bila dibuka.
    # Membuka Learning saja tidak boleh membebani cold start/redeploy.
    if st.checkbox("Tampilkan Evaluator Model & CLV (berat)",
                   value=False, key="show_model_evaluator"):
        if evaluate_model is None:
            st.info(
                "Modul evaluator model belum tersedia pada deploy ini. "
                "Upload, Pending, dan settlement tidak terpengaruh.")
        else:
            st.subheader("📊 Evaluasi Model Saat Ini")
            try:
                hist = storage.load_dataframe(ResourceRegistry.HISTORY)
            except Exception:
                hist = pd.DataFrame()
            with st.spinner("Menghitung evaluator model & CLV..."):
                eval_result = _cached_by_data(
                "evaluate_model",
                    [(hist, ["match_uid", "home_goals", "away_goals", "expected_goal",
                             "current_ou", "prediction_ou", "prob_over", "prob_btts",
                             "prediction", "recommendation", "stake", "settlement_time"])],
                    lambda: evaluate_model(storage))
            if eval_result.get("error"): st.info(eval_result["error"]); return

            st.markdown("**Regresi (Prediksi Gol)**")
            c1, c2 = st.columns(2)
            c1.metric("📏 MAE", f"{eval_result['mae']:.2f}")
            c2.metric("📐 RMSE", f"{eval_result['rmse']:.2f}")

            st.markdown("**Klasifikasi Over/Under**")
            if eval_result['accuracy'] is not None:
                c1,c2,c3,c4 = st.columns(4)
                c1.metric("Akurasi", f"{eval_result['accuracy']:.2%}")
                c2.metric("Precision", f"{eval_result['precision']:.2%}")
                c3.metric("Recall", f"{eval_result['recall']:.2%}")
                c4.metric("F1‑Score", f"{eval_result['f1']:.2%}")
                if eval_result['cm'] is not None:
                    cm_df = pd.DataFrame(eval_result['cm'], index=['Actual Under','Actual Over'], columns=['Pred Under','Pred Over'])
                    st.table(cm_df)
            else: st.info("Data klasifikasi tidak mencukupi.")

            st.markdown("**Kalibrasi Probabilitas Over/Under**")
            if eval_result['brier'] is not None:
                c1, c2 = st.columns(2)
                c1.metric("Brier Score OU", f"{eval_result['brier']:.4f}")
                c2.metric("Log Loss OU", f"{eval_result['logloss']:.4f}")
            else: st.info("Data kalibrasi OU tidak tersedia.")

            st.markdown("**Evaluasi BTTS**")
            if eval_result.get('brier_btts') is not None:
                c1, c2 = st.columns(2)
                c1.metric("Brier Score BTTS", f"{eval_result['brier_btts']:.4f}")
                c2.metric("Log Loss BTTS", f"{eval_result['logloss_btts']:.4f}")
            else: st.info("Data evaluasi BTTS belum cukup.")

            st.markdown("**Finansial (hanya taruhan yang direkomendasikan)**")
            if eval_result['win_rate'] is not None:
                c1,c2,c3 = st.columns(3)
                c1.metric("Win Rate", f"{eval_result['win_rate']:.2f}%")
                c2.metric("ROI", f"{eval_result['roi']:.2f}%")
                c3.metric("Yield", f"{eval_result['yield_pct']:.2f}%")
                st.caption(f"Berdasarkan {eval_result['total_bets_fin']} taruhan, total profit Rp {eval_result['total_profit_fin']:+,.0f}")
            else: st.info("Belum ada taruhan yang dipasang.")

            # CLV OU/AH terpisah; hanya closing pada garis yang sama.
            st.markdown("**Closing Line Value (CLV)**")
            # hist sudah dimuat sekali di atas untuk evaluator; jangan baca ulang.
            if hist is None or hist.empty:
                st.info("Belum ada data CLV. Isi closing odds saat settlement untuk mulai melacak CLV.")
            else:
                clv_rows = []
                for label, col, fallback in (
                        ("OU", "clv_ou", "clv"), ("AH", "clv_ah", None)):
                    series_col = col if col in hist.columns else fallback
                    if not series_col or series_col not in hist.columns:
                        continue
                    values = pd.to_numeric(hist[series_col], errors='coerce').dropna()
                    if not values.empty:
                        clv_rows.append({
                            "Pasar": label,
                            "Taruhan dengan CLV": len(values),
                            "Rata-rata CLV": float(values.mean()),
                            "CLV positif": float((values > 0).mean()),
                        })
                if not clv_rows:
                    st.info("Belum ada taruhan dengan closing odds pada garis yang sama. Kosong berarti tidak ada data, bukan CLV 0.")
                else:
                    _learning_dl_df = pd.DataFrame(clv_rows)
                    st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV CLV", _learning_dl_df, "learning-clv.csv", "dl_learning_clv")
                    st.caption("CLV = odds taruhan / odds penutupan − 1, hanya bila garis closing sama dengan garis taruhan. Closing pada garis berbeda disimpan sebagai pergerakan pasar, bukan CLV.")
                if clv_adjusted is not None:
                    # Baris lama: close_*_record_at_utc kosong terbaca
                    # pandas sebagai NaN (truthy), sehingga fallback ke
                    # close_*_record_at di modul governance lama tidak
                    # pernah dipakai dan quality jatuh ke unknown
                    # (produksi OU n=1/AH n=0, unknown 2139/2140).
                    # Normalisasi di lapisan app.py agar evaluator utama
                    # tetap benar walau modul services belum ter-redeploy.
                    def _clean_close_ts(_rowd):
                        for _m in ("ou", "ah"):
                            _utc = _rowd.get(f"close_{_m}_record_at_utc")
                            if _utc is None or (isinstance(_utc, float)
                                                and _utc != _utc) or (
                                    isinstance(_utc, str) and _utc.strip()
                                    .lower() in ("", "nan", "none", "nat")):
                                _rowd[f"close_{_m}_record_at_utc"] = \
                                    _rowd.get(f"close_{_m}_record_at")
                        return _rowd
                    _adj_rows = []
                    for _market, _label in (("ou", "OU"), ("ah", "AH")):
                        _vals, _same, _base, _diff = [], [], [], []
                        _qualities = {}
                        _active_n = _active_valid_n = 0
                        for _, _row in hist.iterrows():
                            _rowd = _clean_close_ts(_row.to_dict())
                            _adj = clv_adjusted(_rowd)
                            _q = _adj.get(f"close_quality_{_market}")
                            _qualities[_q] = _qualities.get(_q, 0) + 1
                            if _market == "ou":
                                try:
                                    _stake = float(_rowd.get("stake") or 0)
                                except (TypeError, ValueError):
                                    _stake = 0.0
                                _rec = str(_rowd.get("recommendation") or "")
                                if _stake > 0 and "TARUHAN" in _rec.upper():
                                    _active_n += 1
                                    if _q == "valid":
                                        _active_valid_n += 1
                            # Metrik utama hanya close valid 1-30m sebelum
                            # kickoff; exact_kickoff stratum sensitivitas
                            # terpisah, setelah kickoff/stale dikeluarkan.
                            if _q == "valid":
                                if _adj.get(f"clv_adj_{_market}") is not None:
                                    _vals.append(_adj[f"clv_adj_{_market}"])
                                if _adj.get(f"clv_same_line_{_market}") is not None:
                                    _same.append(_adj[f"clv_same_line_{_market}"])
                                if _adj.get(
                                        f"clv_baseline_margin_{_market}") is not None:
                                    _base.append(
                                        _adj[f"clv_baseline_margin_{_market}"])
                                if _adj.get(
                                        f"clv_adj_minus_baseline_{_market}") is not None:
                                    _diff.append(
                                        _adj[f"clv_adj_minus_baseline_{_market}"])
                        def _mean(values):
                            return float(sum(values) / len(values)) if values else None
                        _adj_rows.append({
                            "Pasar": _label,
                            "CLV same-line n (valid)": len(_same),
                            "CLV same-line": _mean(_same),
                            "CLV disesuaikan garis n (valid)": len(_vals),
                            "CLV disesuaikan garis": _mean(_vals),
                            "Baseline margin n": len(_base),
                            "Baseline margin": _mean(_base),
                            "CLV adj - baseline": _mean(_diff),
                            "close_quality": str(_qualities),
                            "Target closing valid AKTIF OU": (
                                f"{_active_valid_n}/{_active_n} "
                                f"({(_active_valid_n / _active_n):.1%})"
                                if _market == "ou" and _active_n else None),
                        })
                    st.markdown(
                        "**CLV Same-Line + Disesuaikan Garis + Baseline Margin**")
                    _learning_dl_df = pd.DataFrame(_adj_rows)
                    st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV CLV disesuaikan garis", _learning_dl_df, "learning-clv-disesuaikan-garis.csv", "dl_learning_clv_adj")
                    st.caption(
                        "Ketiga CLV ditampilkan bersama agar tidak memilih yang "
                        "terlihat terbaik. Valid hanya record 1-30 menit sebelum "
                        "kickoff; exact_kickoff dipisah sebagai stratum "
                        "sensitivitas dan tidak masuk metrik utama; setelah "
                        "kickoff dikeluarkan; >60 menit stale_gt_60m. Target "
                        "pipeline: closing valid untuk semua AKTIF OU.")

    # Shadow market_anchor: dinilai prospektif dari snapshot Save Pending.
    # Lazy: evaluator shadow berat (market anchor, confidence, opposite,
    # fair odds, EV forward) hanya dihitung bila dibuka. Membuka tab
    # Learning tidak lagi memuat pending/dataset dan menghitung semua
    # evaluator + fingerprint sekaligus (crash Oh no 2026-12-13).
    if st.checkbox("Tampilkan Evaluator Shadow Learning (berat)",
                   value=False, key="show_shadow_evaluators"):
        # hist hanya dimuat blok evaluator model di atas; muat sendiri
        # bila blok itu tertutup (error local variable 'hist').
        if 'hist' not in locals() or not isinstance(hist, pd.DataFrame):
            try:
                hist = storage.load_dataframe(ResourceRegistry.HISTORY)
            except Exception:
                hist = pd.DataFrame()
        st.caption(OUTCOME_LEGEND)
        st.markdown("**Registri Shadow (tata kelola)**")
        st.caption(
            "Metrik utama semua shadow: selisih Brier fraksional "
            "berpasangan vs pasar (shadow - pasar; positif = shadow "
            "lebih buruk, negatif = shadow lebih baik). Gerbang sekunder wajib ROI stake flat dan "
            "CLV disesuaikan garis. Satu hipotesis primer "
            "xgb_shrink_anchor80 alpha 0,05 satu sisi Brier OU; "
            "sisanya eksploratori FDR q=0,05. Promosi primer hanya "
            "setelah n>=1300 + Brier + ROI flat + CLV lolos.")
        if SHADOW_REGISTRY:
            _learning_dl_df = pd.DataFrame([{
                "Shadow": r["shadow"],
                "Beku": r["freeze_date"],
                "Metrik utama": r["primary_metric"],
                "Gerbang sekunder": r["secondary_gates"],
                "Sampel minimum": r["min_sample"],
                "Hipotesis": r["hypotheses"],
                "Peran": r.get("role", "eksploratori"),
                "Multiplisitas": r.get("multiplicity", ""),
                "Holm alpha keluarga": r["holm_alpha_family"],
            } for r in SHADOW_REGISTRY])
            st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
            render_learning_csv_download(
                "⬇️ Unduh CSV registri shadow", _learning_dl_df, "learning-registri-shadow.csv", "dl_learning_registry")
            st.caption(
                f"Total hipotesis registri: {TOTAL_HYPOTHESES}. "
                f"Migrasi skema: {SCHEMA_MIGRATION_DESIGN.get('status')} "
                "— dual-write matches/odds_snapshots/predictions/"
                "shadows/results, rekonsiliasi paralel, belum cutover.")
        st.markdown("**Shadow Keputusan Probabilitas Menyusut 80/20**")
        if evaluate_shrunk_decision_shadow is None:
            st.info("Modul shadow keputusan menyusut belum tersedia.")
        else:
            try:
                _shrunk_pending = storage.load_dataframe(
                    ResourceRegistry.PENDING)
            except Exception:
                _shrunk_pending = pd.DataFrame()
            try:
                _shrunk_dataset = storage.load_dataframe(
                    ResourceRegistry.DATASET_WITH_GOAL)
            except Exception:
                _shrunk_dataset = pd.DataFrame()
            with st.spinner("Menghitung evaluator shadow..."):
                _shrunk_eval = _cached_by_data(
                    "shrunk_decision_eval",
                    [(hist, ["match_uid", "settlement_time",
                             "home_goals", "away_goals", "summary_json"]),
                     (_shrunk_pending, ["match_uid", "summary_json"]),
                     (_shrunk_dataset, ["match_uid", "summary_json"])],
                    lambda: evaluate_shrunk_decision_shadow(
                        hist, pending_df=_shrunk_pending,
                        dataset_df=_shrunk_dataset))
            if not _shrunk_eval.get("total_snapshot_n"):
                st.info(
                    "Belum ada snapshot shadow keputusan menyusut. "
                    "Snapshot mulai tersimpan pada Save Pending "
                    "berikutnya; aturan beku EV shadow >2%, stake "
                    "flat hipotetis Rp100.000.")
            else:
                _learning_dl_df = pd.DataFrame([{
                    "Pasar": _m.upper(),
                    "Pending": _shrunk_eval[_m]["pending_n"],
                    "Settle": _shrunk_eval[_m]["settled_n"],
                    "Taruhan shadow": _shrunk_eval[_m]["bets"],
                    "Brier shadow": _shrunk_eval[_m]["brier_shadow"],
                    "Brier pasar": _shrunk_eval[_m]["brier_market"],
                    "Selisih Brier shadow-pasar (utama)": (
                        _shrunk_eval[_m].get(
                            "brier_diff_shadow_minus_market")
                        if _shrunk_eval[_m].get(
                            "brier_diff_shadow_minus_market") is not None
                        else (-_shrunk_eval[_m][
                            "brier_diff_market_minus_shadow"]
                            if _shrunk_eval[_m].get(
                                "brier_diff_market_minus_shadow")
                            is not None else None)),
                    "ROI flat": _shrunk_eval[_m]["roi_flat"],
                    "CLV adj n": _shrunk_eval[_m]["clv_adj_n"],
                    "CLV adj rata-rata": _shrunk_eval[_m]["clv_adj_mean"],
                } for _m in ("ou", "ah")])
                st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                render_learning_csv_download(
                    "⬇️ Unduh CSV shadow keputusan menyusut", _learning_dl_df, "learning-shadow-keputusan-menyusut.csv", "dl_learning_shrunk")
        st.markdown("**AH V3 Residual Paper Shadow**")
        st.caption(
            "Satu kandidat beku: lambda xGA-aware AS+L5 + home "
            "advantage 0,35, Dixon-Coles, blend 80% pasar + 20% V3, "
            "EV blend >2%, paper flat Rp100.000 stake nyata Rp0. "
            "Metrik utama selisih Brier fraksional berpasangan vs "
            "pasar (perspektif home, semua paper complete); gerbang "
            "ROI flat dan CLV disesuaikan garis valid; menuju 700 "
            "paper settle. Bukan rekomendasi taruhan.")
        if evaluate_ah_v3_shadow is None:
            st.info("Modul AH V3 shadow belum tersedia.")
        else:
            _v3_eval = _cached_by_data(
                "ah_v3_eval",
                [(hist, ["match_uid", "settlement_time",
                         "home_goals", "away_goals", "summary_json"]),
                 (_shrunk_pending, ["match_uid", "summary_json"]),
                 (_shrunk_dataset, ["match_uid", "summary_json"])],
                lambda: evaluate_ah_v3_shadow(
                    hist, pending_df=_shrunk_pending,
                    dataset_df=_shrunk_dataset))
            if not _v3_eval.get("total_snapshot_n"):
                st.info(
                    "Belum ada snapshot AH V3 residual. Snapshot "
                    "mulai tersimpan pada Save Pending berikutnya.")
            else:
                _learning_dl_df = pd.DataFrame([{
                    "Snapshot": _v3_eval["total_snapshot_n"],
                    "Complete": _v3_eval["complete_n"],
                    "Incomplete": _v3_eval["incomplete_n"],
                    "After kickoff": _v3_eval["after_kickoff_n"],
                    "Pending": _v3_eval["pending_n"],
                    "Settle": _v3_eval["settled_n"],
                    "Paper BET": _v3_eval["bets"],
                    "NO BET": _v3_eval["no_bets"],
                    "W/P/L": (f"{_v3_eval['w']:.1f}/"
                              f"{_v3_eval['p']:.1f}/"
                              f"{_v3_eval['l']:.1f}"),
                    "Brier blend": _v3_eval["brier_blend"],
                    "Brier pasar": _v3_eval["brier_market"],
                    "Selisih Brier blend-pasar (utama)": (
                        _v3_eval.get("brier_diff_blend_minus_market")
                        if _v3_eval.get(
                            "brier_diff_blend_minus_market") is not None
                        else (-_v3_eval["brier_diff_market_minus_blend"]
                            if _v3_eval.get(
                                "brier_diff_market_minus_blend")
                            is not None else None)),
                    "Profit flat": _v3_eval["profit_flat"],
                    "ROI flat": _v3_eval["roi_flat"],
                    "CLV adj n": _v3_eval["clv_adj_n"],
                    "CLV adj rata-rata": _v3_eval["clv_adj_mean"],
                    "Pekan": _v3_eval["weeks_n"],
                    "Progres 700": _v3_eval["sample_progress"],
                }])
                st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                render_learning_csv_download(
                    "⬇️ Unduh CSV AH V3 shadow", _learning_dl_df, "learning-ah-v3-shadow.csv", "dl_learning_ah_v3")
                st.caption(
                    "Gerbang: " + ", ".join(
                        f"{_k}={'lulus' if _v else 'belum'}"
                        for _k, _v in _v3_eval["gates"].items())
                    + ". Promosi AH nyata hanya bila semua gerbang "
                      "lulus bersamaan.")
        st.markdown("**Shadow Market Anchor**")
        if evaluate_market_anchor_shadow is None:
            st.info("Modul shadow market_anchor belum tersedia.")
        else:
            ma_eval = _cached_by_data(
                "market_anchor_eval",
                [(hist, [c for c in hist.columns
                         if str(c).startswith(("ma_", "match_uid", "home_goals",
                                               "away_goals", "settlement"))])],
                lambda: evaluate_market_anchor_shadow(hist))
            if not ma_eval.get("n"):
                st.info(
                    "Belum ada match shadow market_anchor yang settle. "
                    "Snapshot mulai tersimpan pada Save Pending berikutnya.")
            else:
                labels = {
                    "market": "Pasar murni", "xg": "xG murni",
                    "prod": "Model produksi", "xg20": "Blend xG 20%",
                    "prod20": "Blend model 20%",
                }
                rows = []
                for variant, label in labels.items():
                    values = ma_eval["variants"].get(variant, {})
                    rows.append({
                        "Varian": label,
                        "Brier OU": values.get("ou_brier"),
                        "LogLoss OU": values.get("ou_logloss"),
                        "Brier AH": values.get("ah_brier"),
                        "LogLoss AH": values.get("ah_logloss"),
                        "Brier 1X2": values.get("x12_brier"),
                        "LogLoss 1X2": values.get("x12_logloss"),
                    })
                st.caption(
                    f"{ma_eval['n']} match settle. Brier/log-loss lebih kecil "
                    "berarti probabilitas lebih akurat.")
                _learning_dl_df = pd.DataFrame(rows)
                st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                render_learning_csv_download(
                    "⬇️ Unduh CSV market anchor", _learning_dl_df, "learning-market-anchor.csv", "dl_learning_market_anchor")
                for prefix, label in (("xg20", "Blend xG 20%"),
                                      ("prod20", "Blend model 20%")):
                    rec = ma_eval["recommendations"].get(prefix, {})
                    roi = rec.get("roi")
                    st.caption(
                        f"Rekomendasi shadow {label}: {rec.get('bets', 0)} "
                        f"taruhan, profit flat Rp100.000 "
                        f"Rp {rec.get('profit', 0):+,.0f}, ROI "
                        f"{roi:+.1%}" if roi is not None else
                        f"Rekomendasi shadow {label}: belum ada taruhan.")

        # Confidence R&D AH/OU terpisah (prospektif); legacy hanya
        # stratum pembanding internal evaluator.
        st.markdown("**Confidence R&D (AH dan OU terpisah)**")
        # Reuse pending/dataset blok shadow di atas; jangan load
        # storage (GitHub) berulang dalam satu rerun Learning.
        pending_cc = locals().get("_shrunk_pending")
        if not isinstance(pending_cc, pd.DataFrame):
            try:
                pending_cc = storage.load_dataframe(ResourceRegistry.PENDING)
            except Exception:
                pending_cc = pd.DataFrame()
        dataset_cc = locals().get("_shrunk_dataset")
        if not isinstance(dataset_cc, pd.DataFrame):
            try:
                dataset_cc = storage.load_dataframe(
                    ResourceRegistry.DATASET_WITH_GOAL)
            except Exception:
                dataset_cc = pd.DataFrame()
        _cc_cols = lambda df: [c for c in df.columns if str(c).startswith(
            ("cc_", "match_uid", "home_goals", "away_goals", "settlement",
             "kickoff", "home_team", "away_team"))]
        cc_eval = _cached_by_data(
            "confidence_eval",
            [(hist, _cc_cols(hist)), (pending_cc, _cc_cols(pending_cc)),
             (dataset_cc, _cc_cols(dataset_cc))],
            lambda: evaluate_confidence_calibration_shadow_compat(
                evaluate_confidence_calibration_shadow, hist,
                pending_df=pending_cc, dataset_df=dataset_cc))
        cc_total = sum(
            int(cc_eval.get(market, {}).get("total_n") or 0)
            for market in ("ah", "ou"))
        if not cc_total:
            st.info(
                "Belum ada snapshot confidence R&D. "
                "Snapshot mulai tersimpan pada Save Pending berikutnya; "
                "confidence tidak memengaruhi taruhan.")
        else:
            try:
                import hashlib as _hashlib
                _snap = hist[_cc_cols(hist)] if len(hist) else hist
                _hash = _hashlib.sha256(
                    _snap.to_csv(index=False).encode()).hexdigest()[:16]
                _period = ""
                if "kickoff_time" in hist.columns and len(hist):
                    _ko = hist["kickoff_time"].dropna().astype(str)
                    if len(_ko):
                        _period = f" · periode kickoff {_ko.min()} s.d. {_ko.max()}"
                st.caption(
                    f"Reproduksibilitas evaluator: hash snapshot {_hash} · "
                    f"versi confidence-rd-v1/range-cap60-v1{_period}.")
            except Exception:
                pass
            variant_labels = {
                "model_raw": "Model mentah",
                "market": "Pasar de-vig",
                "blend80_20": "Blend pasar 80/model 20",
                "shadow": "Blend pasar–model (belum terbukti)",
            }
            for market in ("ou", "ah"):
                market_eval = cc_eval.get(market, {})
                pending_n = int(market_eval.get("pending_n") or 0)
                settled_n = int(
                    market_eval.get("settled_n", market_eval.get("n", 0)) or 0)
                st.markdown(
                    f"**{market.upper()} — {pending_n} snapshot Pending "
                    f"menunggu settlement · {settled_n} snapshot settle**")
                st.caption(
                    f"Pending: {int(market_eval.get('pending_active') or 0)} aktif · "
                    f"{int(market_eval.get('pending_no_bet') or 0)} NO BET"
                    + (f" · {int(market_eval.get('pending_unknown') or 0)} "
                       "status tidak diketahui"
                       if market_eval.get("pending_unknown") else "")
                    + f". Settle: {int(market_eval.get('settled_active') or 0)} aktif · "
                    f"{int(market_eval.get('settled_no_bet') or 0)} NO BET"
                    + (f" · {int(market_eval.get('settled_unknown') or 0)} "
                       "status tidak diketahui"
                       if market_eval.get("settled_unknown") else "")
                    + ".")
                pending_matches = market_eval.get("pending_matches") or []
                if pending_matches:
                    pending_rows = []
                    for entry in pending_matches:
                        display_line = entry.get("display_line")
                        if market == "ah" and display_line is not None:
                            side_line = f"{entry.get('side')} {display_line:+.2f}"
                        elif entry.get("line") is not None:
                            side_line = f"{entry.get('side')} {entry['line']:.2f}"
                        else:
                            side_line = entry.get("side")
                        shadow = entry.get("confidence_shadow")
                        stake = entry.get("stake")
                        pending_rows.append({
                            "Match Pending": entry.get("match"),
                            "Kickoff": entry.get("kickoff_time"),
                            "Status": entry.get("status"),
                            "Sisi/garis": side_line,
                            "Blend pasar–model (belum terbukti)": (
                                confidence_display_range(shadow) or "-"),
                            "Stake": (
                                f"Rp{stake:,.0f}" if stake is not None else "-"),
                        })
                    _learning_dl_df = pd.DataFrame(pending_rows)
                    st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV confidence pending", _learning_dl_df, f"learning-confidence-pending-{market}.csv", f"dl_learning_conf_pending_{market}")
                if not settled_n:
                    st.info(
                        f"Metrik kalibrasi {market.upper()} menunggu settlement; "
                        "Brier, log-loss, ECE, dan calibration bins belum "
                        "dihitung dari snapshot Pending.")
                    continue
                rows = []
                for variant, label in variant_labels.items():
                    values = market_eval.get("variants", {}).get(variant, {})
                    rows.append({
                        "Varian": label,
                        "n": values.get("n"),
                        "Brier": values.get("brier"),
                        "Log loss": values.get("log_loss"),
                        "Mean confidence": values.get("mean_confidence"),
                        "Akurasi fraksional": values.get("accuracy"),
                        "ECE": values.get("ece"),
                    })
                _learning_dl_df = pd.DataFrame(rows)
                st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                render_learning_csv_download(
                    "⬇️ Unduh CSV confidence R&D", _learning_dl_df, f"learning-confidence-{market}.csv", f"dl_learning_conf_{market}")
                shadow_bins = (
                    market_eval.get("variants", {})
                    .get("shadow", {}).get("bins", []))
                if shadow_bins:
                    st.caption(
                        f"Calibration bins confidence R&D {market.upper()}: "
                        "mean confidence harus mendekati akurasi fraksional.")
                    bin_rows = []
                    for b in shadow_bins:
                        proof = (bin_proof(b.get("mean_confidence"),
                                           b.get("accuracy"), b.get("n"))
                                 if bin_proof else {})
                        ci = proof.get("ci90_pp")
                        bin_rows.append({
                            "Bin": b.get("label"), "n": b.get("n"),
                            "Mean confidence": b.get("mean_confidence"),
                            "Akurasi fraksional": b.get("accuracy"),
                            "Selisih pp": proof.get("diff_pp"),
                            "CI90 selisih pp": (
                                f"[{ci[0]:+.1f}, {ci[1]:+.1f}]" if ci else "-"),
                            "Terbukti (n≥300, |selisih|≤3pp)": (
                                "ya" if proof.get("proven") else "belum"),
                        })
                    _learning_dl_df = pd.DataFrame(bin_rows)
                    st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV bin confidence", _learning_dl_df, f"learning-confidence-bin-{market}.csv", f"dl_learning_conf_bin_{market}")
                    st.caption(
                        "Bin terbukti hanya bila n≥300 dan |klaim−nyata|≤3pp "
                        "dengan CI90 ditampilkan; cap tampil 60% tidak "
                        "mengubah exact tersimpan.")
                zone_roi = market_eval.get("zone_roi") or []
                if zone_roi:
                    st.caption(
                        f"ROI flat per zona confidence R&D {market.upper()} "
                        "(stake flat 1 unit, aktif + NO BET hipotetis): "
                        "ROI wajib dibaca bersama n dan SE.")
                    _learning_dl_df = pd.DataFrame([{
                        "Zona": z.get("label"), "n": z.get("n"),
                        "Aktif": z.get("active_n"),
                        "NO BET": z.get("no_bet_n"),
                        "Profit (unit)": z.get("profit_units"),
                        "ROI flat": (
                            f"{z['roi_flat']:+.1%}"
                            if z.get("roi_flat") is not None else "-"),
                        "SE ROI": (
                            f"{z['roi_se']:.1%}"
                            if z.get("roi_se") is not None else "-"),
                    } for z in zone_roi])
                    st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV ROI zona confidence", _learning_dl_df, f"learning-confidence-roi-zona-{market}.csv", f"dl_learning_conf_zone_{market}")
                    st.caption(
                        "SE = simpangan baku profit flat per match / "
                        "sqrt(n); n<2 SE kosong. Zona 60%+ exact "
                        "terpisah dari cap tampil 60%.")
            st.caption(
                "Snapshot Pending hanya dihitung sebagai menunggu settlement. "
                "Outcome garis kuarter fraksional (half win 0,75, push 0,5, "
                "half lose 0,25). Promosi hanya setelah sampel prospektif "
                "cukup dan R&D mengalahkan pasar/blend pada Brier, "
                "log-loss, bins/ECE, ROI flat, dan CLV.")

        # Opposite AH shadow prospektif (definisi dibekukan 2026-12-13).
        st.markdown("**Opposite AH Shadow (prospektif)**")
        if evaluate_opposite_ah_shadow is None:
            st.info(
                "Modul opposite AH shadow belum tersedia pada deploy ini. "
                "Keputusan AH produksi tidak berubah.")
        else:
            _opp_cols = lambda df: [c for c in df.columns if str(c).startswith(
                ("opp_", "match_uid", "home_goals", "away_goals",
                 "close_ah", "settlement"))]
            opp_eval = _cached_by_data(
                "opposite_ah_eval",
                [(hist, _opp_cols(hist)), (pending_cc, _opp_cols(pending_cc)),
                 (dataset_cc, _opp_cols(dataset_cc))],
                lambda: evaluate_opposite_ah_shadow(
                    hist, pending_df=pending_cc, dataset_df=dataset_cc))
            if not opp_eval.get("total_n"):
                st.info(
                    "Belum ada snapshot opposite AH shadow. Snapshot mulai "
                    "tersimpan pada Save Pending berikutnya; shadow tidak "
                    "memengaruhi taruhan.")
            else:
                opp_rows = []
                for group, label in (
                        ("active", "AH aktif (stake sama produksi)"),
                        ("no_bet_hypothetical",
                         "AH NO BET hipotetis (flat Rp100.000)")):
                    values = opp_eval.get(group, {})
                    roi = values.get("roi")
                    clv_mean = values.get("clv_mean")
                    clv_pos = values.get("clv_positive")
                    opp_rows.append({
                        "Kelompok": label,
                        "Pending": values.get("pending_n"),
                        "Settle": values.get("settled_n"),
                        "W": values.get("w"),
                        "P": values.get("p"),
                        "L": values.get("l"),
                        "Modal settle": values.get("modal"),
                        "Profit": values.get("profit"),
                        "ROI": f"{roi:+.1%}" if roi is not None else "-",
                        "CLV n": values.get("clv_n"),
                        "CLV rata-rata": (
                            f"{clv_mean:+.2%}" if clv_mean is not None else "-"),
                        "CLV positif": (
                            f"{clv_pos:.1%}" if clv_pos is not None else "-"),
                    })
                _learning_dl_df = pd.DataFrame(opp_rows)
                st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                render_learning_csv_download(
                    "⬇️ Unduh CSV opposite AH", _learning_dl_df, "learning-opposite-ah.csv", "dl_learning_opposite_ah")
                st.caption(
                    "Opposite sisi berlawanan AH produksi, garis display "
                    "berlawanan, odds exact snapshot. NO BET hipotetis "
                    "dipisah dari taruhan aktif. W/P/L fraksional "
                    "(half win W0,5+P0,5, half lose P0,5+L0,5). CLV hanya "
                    "bila closing pada garis internal yang sama. Shadow "
                    "tidak mengubah keputusan/stake AH produksi.")

        # Fair odds murni A/B: pencatatan saja, bukan shadow keputusan.
        st.markdown("**Fair Odds Murni Shadow A/B (prospektif)**")
        if evaluate_pure_fair_odds_shadow is None:
            st.info(
                "Modul fair odds murni belum tersedia pada deploy ini. "
                "Keputusan produksi tidak berubah.")
        else:
            _pfo_cols = lambda df: [c for c in df.columns if str(c).startswith(
                ("pfo_", "match_uid", "home_goals", "away_goals",
                 "close_", "settlement", "kickoff", "home_team",
                 "away_team"))]
            pfo_eval = _cached_by_data(
                "pure_fair_odds_eval",
                [(hist, _pfo_cols(hist)), (pending_cc, _pfo_cols(pending_cc)),
                 (dataset_cc, _pfo_cols(dataset_cc))],
                lambda: evaluate_pure_fair_odds_shadow(
                    hist, pending_df=pending_cc, dataset_df=dataset_cc))
            if not pfo_eval.get("total_n"):
                st.info(
                    "Belum ada snapshot fair odds murni komplit. Snapshot "
                    "A/B mulai tersimpan pada Save Pending match komplit "
                    "berikutnya; shadow tidak memengaruhi taruhan.")
            else:
                pfo_rows = []
                for cand, cand_label in (
                        ("a", "A dengan prob BeSoccer"),
                        ("b", "B tanpa prob BeSoccer")):
                    cand_eval = pfo_eval.get(cand, {})
                    for market_name, market_label in (
                            ("1x2", "1X2"), ("ah", "AH"),
                            ("ou", "OU"), ("cs", "Correct Score")):
                        values = cand_eval.get("markets", {}).get(
                            market_name, {})
                        model = values.get("model", {})
                        market = values.get("market", {})
                        sim2 = values.get("simulations", {}).get(
                            "ev_gt_2", {})
                        sim5 = values.get("simulations", {}).get(
                            "ev_gt_5", {})
                        pfo_rows.append({
                            "Kandidat": cand_label,
                            "Pasar": market_label,
                            "Pending": cand_eval.get("pending_n"),
                            "Settle": cand_eval.get("settled_n"),
                            "Brier model": model.get("brier"),
                            "Brier pasar": market.get("brier"),
                            "LogLoss model": model.get("log_loss"),
                            "LogLoss pasar": market.get("log_loss"),
                            "ECE model": model.get("ece"),
                            "ECE pasar": market.get("ece"),
                            "ROI EV>2%": sim2.get("roi"),
                            "Taruhan EV>2%": sim2.get("bets"),
                            "CLV EV>2%": sim2.get("clv_mean"),
                            "ROI EV>5%": sim5.get("roi"),
                            "Taruhan EV>5%": sim5.get("bets"),
                            "CLV EV>5%": sim5.get("clv_mean"),
                        })
                _learning_dl_df = pd.DataFrame(pfo_rows)
                st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                render_learning_csv_download(
                    "⬇️ Unduh CSV fair odds A/B", _learning_dl_df, "learning-fair-odds-ab.csv", "dl_learning_fair_odds")
                st.caption(
                    "A dan B dibekukan terpisah; jangan pilih pemenang dari "
                    "data lama. Lambda hanya fitur non-pasar. Odds pasar "
                    "snapshot hanya benchmark/value/CLV dan garis AH/OU "
                    "hanya titik evaluasi. Simulasi flat Rp100.000 satu "
                    "kandidat EV terbaik per pasar/match; bukan rekomendasi "
                    "atau stake. Metrik hanya dari snapshot settle.")


        # Forward test threshold EV OU: lima threshold paralel untuk EV
        # mentah dan EV shadow, dibekukan sebelum data prospektif masuk.
        st.markdown("**Forward Test Threshold EV OU (prospektif)**")
        if evaluate_ou_ev_threshold_forward is None:
            st.info(
                "Modul forward test threshold EV OU belum tersedia pada "
                "deploy ini. Keputusan OU produksi tidak berubah.")
        else:
            _ou_fwd_cols = lambda df: [c for c in df.columns if str(c).startswith(
                ("ou_ev_fwd_", "match_uid", "home_goals", "away_goals",
                 "close_ou", "close_over", "close_under", "settlement",
                 "kickoff", "home_team", "away_team"))]
            try:
                ou_fwd_eval = _cached_by_data(
                    "ou_ev_threshold_forward_eval",
                    [(hist, _ou_fwd_cols(hist)),
                     (pending_cc, _ou_fwd_cols(pending_cc)),
                     (dataset_cc, _ou_fwd_cols(dataset_cc))],
                    lambda: evaluate_ou_ev_threshold_forward(
                        hist, pending_df=pending_cc, dataset_df=dataset_cc))
            except Exception as e:
                ou_fwd_eval = None
                st.info(
                    "Evaluator forward test threshold EV OU belum dapat "
                    f"dihitung pada deploy ini ({e}). Keputusan OU "
                    "produksi tidak berubah.")
            if ou_fwd_eval is not None:
                if not ou_fwd_eval.get("total_snapshot_n"):
                    st.info(
                        "Belum ada snapshot forward test threshold EV OU. "
                        "Snapshot mulai tersimpan pada Save Pending "
                        "berikutnya; shadow tidak memengaruhi taruhan.")
                else:
                    ou_fwd_rows = []
                    for kind, kind_label in (
                            ("raw", "EV mentah model"),
                            ("shadow", "EV shadow")):
                        for threshold in ou_fwd_eval.get("thresholds", []):
                            label = f"gt_{int(threshold * 100)}"
                            values = ou_fwd_eval.get(kind, {}).get(label, {})
                            roi = values.get("roi")
                            win_rate = values.get("win_fractional_rate")
                            clv_mean = values.get("clv_mean")
                            clv_pos = values.get("clv_positive")
                            ou_fwd_rows.append({
                                "Jenis EV": kind_label,
                                "Threshold": f">{threshold:.0%}",
                                "Pending": values.get("pending_n"),
                                "Settle": values.get("settled_n"),
                                "Win fraksional": (
                                    f"{win_rate:.1%}"
                                    if win_rate is not None else "-"),
                                "W": values.get("w"),
                                "P": values.get("p"),
                                "L": values.get("l"),
                                "Profit flat": values.get("profit"),
                                "ROI": (
                                    f"{roi:+.1%}" if roi is not None else "-"),
                                "Brier model": values.get("brier_model"),
                                "Brier pasar": values.get("brier_market"),
                                "LogLoss model": values.get("log_loss_model"),
                                "LogLoss pasar": values.get("log_loss_market"),
                                "CLV n": values.get("clv_n"),
                                "CLV rata-rata": (
                                    f"{clv_mean:+.2%}"
                                    if clv_mean is not None else "-"),
                                "CLV positif": (
                                    f"{clv_pos:.1%}"
                                    if clv_pos is not None else "-"),
                                "Drawdown maks": values.get("max_drawdown"),
                                "Streak menang maks": values.get(
                                    "max_win_streak"),
                                "Streak kalah maks": values.get(
                                    "max_lose_streak"),
                                "Shadow exact settle": values.get(
                                    "settled_shadow_exact_n"),
                                "Shadow approx settle": values.get(
                                    "settled_shadow_approx_n"),
                            })
                    _learning_dl_df = pd.DataFrame(ou_fwd_rows)
                    st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV forward threshold EV OU", _learning_dl_df, "learning-forward-threshold-ev-ou.csv", "dl_learning_ou_forward")
                    st.caption(
                        f"Snapshot complete sebelum kickoff: "
                        f"{ou_fwd_eval.get('pending_snapshot_n', 0)} Pending "
                        f"menunggu settlement · "
                        f"{ou_fwd_eval.get('settled_snapshot_n', 0)} settle. "
                        f"Tidak masuk evaluator: "
                        f"{ou_fwd_eval.get('incomplete_n', 0)} incomplete · "
                        f"{ou_fwd_eval.get('after_kickoff_n', 0)} "
                        "after_kickoff. Threshold strict >0/2/5/8/10% "
                        "dijalankan paralel untuk EV mentah dan EV shadow; "
                        "jangan pilih pemenang dari hasil akhir. Profit "
                        "flat hipotetis Rp100.000 per match yang lolos, "
                        "half/push exact. Pending hanya dihitung; profit, "
                        "ROI, Brier/log-loss model vs pasar, CLV same-line, "
                        "drawdown, dan streak hanya dari snapshot settle. "
                        "EV shadow exact hanya bila kategori shadow "
                        "tersedia atau garis setengah tanpa push; selain "
                        "itu approx dari probabilitas fraksional dan "
                        "ditandai pada snapshot. Shadow tidak mengubah "
                        "keputusan, stake, atau threshold OU produksi.")
        # OU Line-Up Shadow v1: kandidat garis naik >=0,25 dari open.
        st.markdown("**OU Line-Up Shadow v1 (prospektif)**")
        if evaluate_ou_line_up_shadow is None:
            st.info(
                "Modul OU Line-Up Shadow belum tersedia pada deploy "
                "ini. Keputusan OU produksi tidak berubah.")
        else:
            _lu_cols = lambda df: [c for c in df.columns if str(c).startswith(
                ("ou_line_up_", "match_uid", "home_goals", "away_goals",
                 "close_ou", "close_over", "close_under", "kickoff",
                 "home_team", "away_team", "league_name"))]
            try:
                lu_eval = _cached_by_data(
                    "ou_line_up_shadow_eval",
                    [(hist, _lu_cols(hist)),
                     (pending_cc, _lu_cols(pending_cc)),
                     (dataset_cc, _lu_cols(dataset_cc))],
                    lambda: evaluate_ou_line_up_shadow(
                        hist, pending_df=pending_cc,
                        dataset_df=dataset_cc))
            except Exception as e:
                lu_eval = None
                st.info(
                    "Evaluator OU Line-Up Shadow belum dapat dihitung "
                    f"pada deploy ini ({e}). Keputusan OU produksi "
                    "tidak berubah.")
            if lu_eval is not None:
                if not lu_eval.get("total_snapshot_n"):
                    st.info(
                        "Belum ada snapshot OU Line-Up Shadow. Snapshot "
                        "mulai tersimpan pada Save Pending berikutnya; "
                        "kandidat garis current naik >=0,25 dari open, "
                        "sisi model, flat hipotetis Rp100.000.")
                else:
                    _lu_roi = lu_eval.get("roi")
                    _lu_clv = lu_eval.get("clv_adj_mean")
                    _learning_dl_df = pd.DataFrame([{
                        "Kandidat Pending": lu_eval.get(
                            "candidate_pending_n"),
                        "Kandidat settle": lu_eval.get(
                            "candidate_settled_n"),
                        "W": lu_eval.get("w"), "P": lu_eval.get("p"),
                        "L": lu_eval.get("l"),
                        "Profit flat": lu_eval.get("profit"),
                        "ROI flat": (f"{_lu_roi:+.1%}"
                                     if _lu_roi is not None else "-"),
                        "Brier R&D": lu_eval.get("brier_rd"),
                        "Brier pasar": lu_eval.get("brier_market"),
                        "Selisih Brier R&D-pasar (utama)": lu_eval.get(
                            "brier_diff_rd_minus_market"),
                        "CLV adj n": lu_eval.get("clv_adj_n"),
                        "CLV adj rata-rata": (
                            f"{_lu_clv:+.2%}"
                            if _lu_clv is not None else "-"),
                        "Pekan (ISO)": lu_eval.get("distinct_iso_weeks"),
                        "Gerbang sampel": (
                            "terpenuhi" if lu_eval.get("sample_gate_met")
                            else "belum"),
                    }])
                    st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV OU Line-Up", _learning_dl_df, "learning-ou-line-up.csv", "dl_learning_ou_lineup")
                    st.caption(
                        f"Snapshot complete {lu_eval.get('complete_n', 0)} "
                        f"(non-kandidat {lu_eval.get('noncandidate_n', 0)}), "
                        f"incomplete {lu_eval.get('incomplete_n', 0)}, "
                        f"after_kickoff "
                        f"{lu_eval.get('after_kickoff_n', 0)}. Metrik "
                        "utama selisih Brier fraksional berpasangan "
                        "R&D vs pasar pada kandidat settle; gerbang "
                        "sekunder ROI flat >0 dan CLV disesuaikan garis "
                        "close_quality valid >0. Minimum 200 kandidat "
                        "settle lintas >=4 pekan. Shadow tidak mengubah "
                        "keputusan, stake, atau threshold OU produksi.")
        # Shadow Other 3-<5 + UNDER: stratum preregistrasi, catat saja.
        st.markdown("**Shadow Other 3–<5 + UNDER (prospektif)**")
        if evaluate_other_shadow is None:
            st.info(
                "Modul Shadow Other belum tersedia pada deploy ini. "
                "Keputusan OU produksi tidak berubah.")
        else:
            _other_cols = lambda df: [c for c in df.columns if str(c).startswith(
                ("other_shadow_", "match_uid", "home_goals", "away_goals",
                 "close_ou", "close_over", "close_under", "kickoff",
                 "home_team", "away_team", "league_name"))]
            try:
                other_eval = _cached_by_data(
                    "other_shadow_eval_v1",
                    [(hist, _other_cols(hist)),
                     (pending_cc, _other_cols(pending_cc)),
                     (dataset_cc, _other_cols(dataset_cc))],
                    lambda: evaluate_other_shadow(
                        hist, pending_df=pending_cc,
                        dataset_df=dataset_cc))
            except Exception as e:
                other_eval = None
                st.info(
                    "Evaluator Shadow Other belum dapat dihitung "
                    f"pada deploy ini ({e}). Keputusan OU produksi "
                    "tidak berubah.")
            if other_eval is not None:
                if not other_eval.get("total_snapshot_n"):
                    st.info(
                        "Belum ada snapshot Shadow Other. Snapshot mulai "
                        "tersimpan pada Save Pending berikutnya; kandidat "
                        "odds Other 3–<5 dan arah OU UNDER, flat "
                        "hipotetis Rp100.000, veto shadow Rp0.")
                else:
                    _o_roi = other_eval.get("roi")
                    _o_se = other_eval.get("roi_se")
                    _o_clv = other_eval.get("clv_adj_mean")
                    _learning_dl_df = pd.DataFrame([{
                        "Kandidat Pending": other_eval.get("candidate_pending_n"),
                        "Kandidat settle": other_eval.get("candidate_settled_n"),
                        "Target": other_eval.get("min_settled"),
                        "W": other_eval.get("w"), "P": other_eval.get("p"),
                        "L": other_eval.get("l"),
                        "Profit flat": other_eval.get("profit"),
                        "ROI flat": (f"{_o_roi:+.1%}" if _o_roi is not None else "-"),
                        "SE ROI": (f"{_o_se:.1%}" if _o_se is not None else "-"),
                        "CI90 cluster bawah": other_eval.get("roi_ci90_cluster_low"),
                        "CI90 cluster atas": other_eval.get("roi_ci90_cluster_high"),
                        "Brier model": other_eval.get("brier_model"),
                        "Brier pasar": other_eval.get("brier_market"),
                        "Selisih Brier model-pasar": other_eval.get(
                            "brier_diff_model_minus_market"),
                        "CLV adj n": other_eval.get("clv_adj_n"),
                        "CLV adj rata-rata": (f"{_o_clv:+.2%}" if _o_clv is not None else "-"),
                        "AH flat n": other_eval.get("ah_n"),
                        "AH profit flat": other_eval.get("ah_profit_flat"),
                    }])
                    st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV Other 3-<5", _learning_dl_df, "learning-other-3-5.csv", "dl_learning_other")
                    st.caption(
                        f"Snapshot complete {other_eval.get('complete_n', 0)} "
                        f"(non-kandidat {other_eval.get('noncandidate_n', 0)}), "
                        f"incomplete {other_eval.get('incomplete_n', 0)}, "
                        f"after_kickoff {other_eval.get('after_kickoff_n', 0)}. "
                        "Metrik utama ROI flat UNDER dalam stratum + CI90 "
                        "bootstrap cluster liga; lihat pertama n=100, "
                        "keputusan paling cepat n=200. Shadow tidak "
                        "mengubah keputusan, stake, atau threshold produksi.")
        # Shadow XGB shrinkage + anchor 80/20: prospektif complete.
        st.markdown("**Shadow XGB Shrinkage + Anchor 80/20 (prospektif)**")
        if evaluate_xgb_shrink_anchor_shadow is None:
            st.info(
                "Modul Shadow XGB Shrinkage belum tersedia pada deploy "
                "ini. Keputusan OU produksi tidak berubah.")
        else:
            _xsa_cols = lambda df: [c for c in df.columns if str(c).startswith(
                ("xsa_", "match_uid", "home_goals", "away_goals",
                 "close_ou", "close_over", "close_under", "close_quality",
                 "kickoff", "home_team", "away_team"))]
            try:
                xsa_eval = _cached_by_data(
                    "xgb_shrink_anchor_eval_v4_provenance_status",
                    [(hist, _xsa_cols(hist)),
                     (pending_cc, _xsa_cols(pending_cc)),
                     (dataset_cc, _xsa_cols(dataset_cc))],
                    lambda: evaluate_xgb_shrink_anchor_shadow(
                        hist, pending_df=pending_cc,
                        dataset_df=dataset_cc))
            except Exception as e:
                xsa_eval = None
                st.info(
                    "Evaluator Shadow XGB Shrinkage belum dapat "
                    f"dihitung pada deploy ini ({e}). Keputusan OU "
                    "produksi tidak berubah.")
            if xsa_eval is not None:
                # Entrypoint menang evaluator lama (partial redeploy):
                # p primer/excluded selalu angka dari baris tersimpan.
                try:
                    _prov = _anchor80_primary_provenance_local(
                        hist, pending_cc, dataset_cc)
                    xsa_eval = {**xsa_eval, **_prov,
                                "settled_n": _prov["valid_settled_n"],
                                "complete_n": _prov["valid_settled_n"],
                                "sample_progress": f"{_prov['valid_settled_n']}/1300"}
                except Exception:
                    xsa_eval = {**xsa_eval, "primary_alpha": 0.05,
                                "primary_p_one_sided": 1.0,
                                "excluded_provenance_n": 0}
                if not xsa_eval.get("total_snapshot_n"):
                    st.info(
                        "Belum ada snapshot Shadow XGB Shrinkage + "
                        "Anchor 80/20. Snapshot mulai tersimpan pada "
                        "Save Pending berikutnya; target 1300 complete "
                        "prospektif settle, EV blend >2%, flat "
                        "hipotetis Rp100.000.")
                else:
                    _x_roi = xsa_eval.get("roi_flat")
                    _x_clv = xsa_eval.get("clv_adj_mean")
                    _learning_dl_df = pd.DataFrame([{
                        "Pending": xsa_eval.get("pending_n"),
                        "Complete settle": xsa_eval.get("settled_n"),
                        "Target": xsa_eval.get("target_n"),
                        "Taruhan shadow": xsa_eval.get("bets"),
                        "Brier blend": xsa_eval.get("brier_blend"),
                        "Brier pasar": xsa_eval.get("brier_market"),
                        "Selisih Brier blend-pasar (utama)": xsa_eval.get(
                            "brier_diff_blend_minus_market"),
                        "Profit flat": xsa_eval.get("profit_flat"),
                        "ROI flat": (f"{_x_roi:+.1%}"
                                     if _x_roi is not None else "-"),
                        "CLV adj n": xsa_eval.get("clv_adj_n"),
                        "CLV adj rata-rata": (
                            f"{_x_clv:+.2%}" if _x_clv is not None else "-"),
                        "p primer satu sisi": xsa_eval.get(
                            "primary_p_one_sided"),
                        "Excluded provenance": xsa_eval.get(
                            "excluded_provenance_n"),
                        "Progres": xsa_eval.get("sample_progress"),
                    }])
                    st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV XGB anchor80", _learning_dl_df, "learning-xgb-anchor80.csv", "dl_learning_xgb_anchor80")
                    st.caption(
                        f"Snapshot complete {xsa_eval.get('complete_n', 0)}, "
                        f"incomplete {xsa_eval.get('incomplete_n', 0)}, "
                        f"after_kickoff {xsa_eval.get('after_kickoff_n', 0)}. "
                        "Metrik utama selisih Brier fraksional "
                        "berpasangan blend - pasar (positif = blend "
                        "lebih buruk, negatif = blend lebih baik); "
                        "gerbang ROI flat >0 dan "
                        "CLV disesuaikan garis >0 pada n>=1300 complete "
                        "prospektif settle. Shadow tidak mengubah "
                        "keputusan, stake, atau threshold produksi.")
        # Panel e-process hipotesis primer anchor80: pemantauan
        # anytime-valid batch frac_quarter_v2, e mulai 1 sejak
        # dipasang, ambang e>=20 alpha 0,05. Bukan gerbang promosi.
        st.markdown("**Panel E-Process Primer Anchor80 (pemantauan)**")
        if evaluate_eprocess_panel is None:
            st.info(
                "Modul panel e-process belum tersedia pada deploy "
                "ini. Keputusan OU produksi tidak berubah.")
        else:
            _ep_cols = lambda df: [c for c in df.columns if str(c).startswith(
                ("ep_", "match_uid", "home_goals", "away_goals",
                 "home_team", "away_team"))]
            try:
                ep_eval = _cached_by_data(
                    "eprocess_panel_eval_v1",
                    [(hist, _ep_cols(hist)),
                     (pending_cc, _ep_cols(pending_cc)),
                     (dataset_cc, _ep_cols(dataset_cc))],
                    lambda: evaluate_eprocess_panel(
                        hist, pending_df=pending_cc,
                        dataset_df=dataset_cc))
            except Exception as e:
                ep_eval = None
                st.info(
                    "Panel e-process belum dapat dihitung pada "
                    f"deploy ini ({e}). Keputusan OU produksi "
                    "tidak berubah.")
            if ep_eval is not None:
                _learning_dl_df = pd.DataFrame([{
                    "e sekarang": ep_eval.get("e_value"),
                    "e puncak": ep_eval.get("e_peak"),
                    "Ambang alpha 0,05": ep_eval.get("threshold"),
                    "Tembus ambang": ep_eval.get("crossed_threshold"),
                    "Settle batch baru": ep_eval.get("settled_n"),
                    "Pending batch baru": ep_eval.get("pending_n"),
                    "Selisih Brier blend-pasar batch": ep_eval.get(
                        "brier_diff_blend_minus_market"),
                    "lambda terakhir": ep_eval.get("lambda_last"),
                }])
                st.dataframe(style_outcome_table(_learning_dl_df),
                             hide_index=True)
                render_learning_csv_download(
                    "⬇️ Unduh CSV panel e-process", _learning_dl_df,
                    "learning-eprocess-anchor80.csv",
                    "dl_learning_eprocess")
                _ep_settled = ep_eval.get("settled_matches") or []
                if _ep_settled:
                    _ep_df = pd.DataFrame([{
                        "Kickoff UTC": e.get("kickoff_utc"),
                        "Match": e.get("match"), "FT": e.get("ft"),
                        "Garis": e.get("line"), "Sisi": e.get("side"),
                        "Keputusan shadow": e.get("decision"),
                        "Hasil": e.get("hasil"),
                        "y fraksi Over": e.get("y_frac"),
                        "p blend Over": e.get("q_blend_over"),
                        "p pasar Over": e.get("m_market_over"),
                        "g": e.get("g"), "lambda": e.get("lambda_t"),
                        "e kumulatif": e.get("e_cum"),
                    } for e in _ep_settled])
                    st.dataframe(style_outcome_table(_ep_df),
                                 hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV match e-process", _ep_df,
                        "learning-eprocess-matches.csv",
                        "dl_learning_eprocess_matches")
                st.caption(
                    f"Snapshot batch baru complete "
                    f"{ep_eval.get('complete_n', 0)}, incomplete "
                    f"{ep_eval.get('incomplete_n', 0)}, excluded "
                    f"provenance {ep_eval.get('excluded_provenance_n', 0)}. "
                    "e mulai 1 sejak panel dipasang; data lama tidak "
                    "dihitung dan tidak di-backfill. e>=20 bukti kuat "
                    "anytime-valid alpha 0,05, tetapi bukan gerbang "
                    "promosi dan e<20 bukan bukti gagal. Gerbang "
                    "primer n>=1300 + Brier + ROI flat + CLV tetap; "
                    "Paper OU/AH stake nyata Rp0.")
        # Shadow anchor terbalik + DC xG anchor80 + line shopping:
        # prospektif complete, target 1300, Paper Rp0.
        for _title, _eval_fn, _prefix in (
                ("Shadow Anchor Bobot Terbalik per Garis (prospektif)",
                 evaluate_anchor_reverse_shadow, "avr_"),
                ("Shadow Dixon-Coles xG + Anchor 80/20 (prospektif)",
                 evaluate_dc_anchor_shadow, "dca_")):
            st.markdown(f"**{_title}**")
            if _eval_fn is None:
                st.info("Modul shadow belum tersedia pada deploy ini. "
                        "Keputusan OU produksi tidak berubah.")
                continue
            _cols = lambda df, _p=_prefix: [
                c for c in df.columns if str(c).startswith(
                    (_p, "match_uid", "home_goals", "away_goals",
                     "close_ou", "close_over", "close_under",
                     "close_quality", "kickoff", "home_team",
                     "away_team"))]
            try:
                _ev = _cached_by_data(
                    f"anchor_variants_{_prefix}eval_v1",
                    [(hist, _cols(hist)),
                     (pending_cc, _cols(pending_cc)),
                     (dataset_cc, _cols(dataset_cc))],
                    lambda _f=_eval_fn: _f(
                        hist, pending_df=pending_cc,
                        dataset_df=dataset_cc))
            except Exception as e:
                _ev = None
                st.info(f"Evaluator shadow belum dapat dihitung ({e}).")
            if _ev is not None:
                if not _ev.get("total_snapshot_n"):
                    st.info("Belum ada snapshot shadow ini. Snapshot "
                            "mulai tersimpan pada Save Pending "
                            "berikutnya; target 1300 complete "
                            "prospektif settle, EV blend >2%, flat "
                            "hipotetis Rp100.000, stake nyata Rp0.")
                else:
                    _roi = _ev.get("roi_flat")
                    _clv = _ev.get("clv_adj_mean")
                    _learning_dl_df = pd.DataFrame([{
                        "Pending": _ev.get("pending_n"),
                        "Complete settle": _ev.get("settled_n"),
                        "Target": _ev.get("target_n"),
                        "Taruhan shadow": _ev.get("bets"),
                        "Brier blend": _ev.get("brier_blend"),
                        "Brier pasar": _ev.get("brier_market"),
                        "Selisih Brier blend-pasar (utama)": _ev.get(
                            "brier_diff_blend_minus_market"),
                        "Profit flat": _ev.get("profit_flat"),
                        "ROI flat": (f"{_roi:+.1%}"
                                     if _roi is not None else "-"),
                        "CLV adj n": _ev.get("clv_adj_n"),
                        "CLV adj rata-rata": (
                            f"{_clv:+.2%}" if _clv is not None else "-"),
                        "Progres": _ev.get("sample_progress"),
                    }])
                    st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV shadow anchor variants", _learning_dl_df, f"learning-anchor-variants-{_prefix}.csv", f"dl_learning_anchor_variants_{_prefix}")
                    st.caption(
                        f"Snapshot complete {_ev.get('complete_n', 0)}, "
                        f"incomplete {_ev.get('incomplete_n', 0)}, "
                        f"after_kickoff {_ev.get('after_kickoff_n', 0)}. "
                        "Metrik utama selisih Brier blend - pasar "
                        "(positif = blend lebih buruk); gerbang ROI "
                        "flat >0 dan CLV disesuaikan garis >0 pada "
                        "n>=1300. Shadow tidak mengubah keputusan, "
                        "stake, threshold, atau gate produksi.")
        st.markdown("**Line Shopping Harga Terbaik (prospektif)**")
        if evaluate_line_shopping is None:
            st.info("Modul line shopping belum tersedia pada deploy "
                    "ini. Gate komplit tidak berubah.")
        else:
            _ls_cols = lambda df: [c for c in df.columns
                                   if str(c).startswith(
                                       ("ls_", "match_uid",
                                        "home_team", "away_team",
                                        "market_odds_1x2_"))]
            try:
                _ls = _cached_by_data(
                    "line_shopping_eval_v2",
                    [(hist, _ls_cols(hist)),
                     (pending_cc, _ls_cols(pending_cc)),
                     (dataset_cc, _ls_cols(dataset_cc))],
                    lambda: evaluate_line_shopping(
                        hist, pending_df=pending_cc,
                        dataset_df=dataset_cc))
            except Exception as e:
                _ls = None
                st.info(f"Evaluator line shopping belum dapat "
                        f"dihitung ({e}).")
            if _ls is not None:
                if not _ls.get("total_snapshot_n"):
                    st.info("Belum ada snapshot line shopping. "
                            "Kolektor mengisi harga Sbobet/Crown di "
                            "samping Bet365; kosong tidak menolak "
                            "upload dan tidak mengubah gate.")
                else:
                    def _pct(v):
                        return f"{v:+.2%}" if v is not None else "-"
                    _learning_dl_df = pd.DataFrame([{
                        "Snapshot": _ls.get("total_snapshot_n"),
                        "Complete": _ls.get("complete_n"),
                        "Incomplete": _ls.get("incomplete_n"),
                        "Gain OU pairwise": _pct(
                            _ls.get("gain_ou_pairwise_mean")),
                        "Gain OU garis-sama 3 bandar": _pct(
                            _ls.get("gain_ou_same_line_all3_mean")),
                        "Laga OU garis-sama": (
                            f"{_ls.get('ou_same_line_all3_n', 0)}/"
                            f"{_ls.get('target_same_line_n', 300)}"),
                        "Gain AH pairwise": _pct(
                            _ls.get("gain_ah_pairwise_mean")),
                        "Gain AH garis-sama 3 bandar": _pct(
                            _ls.get("gain_ah_same_line_all3_mean")),
                        "Laga AH garis-sama": (
                            f"{_ls.get('ah_same_line_all3_n', 0)}/"
                            f"{_ls.get('target_same_line_n', 300)}"),
                        "Rentang timestamp median (detik)":
                            _ls.get("timestamp_spread_median_seconds"),
                        "Target": _ls.get("target_n"),
                    }])
                    st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV line shopping", _learning_dl_df, "learning-line-shopping.csv", "dl_learning_line_shopping")
                    st.caption(
                        "Harga terbaik hanya garis sama dengan "
                        "Bet365 (AH sesudah normalisasi tanda dari "
                        "voor 1X2), snapshot sebelum kickoff, "
                        "timestamp per bandar rentang <=300 detik "
                        "untuk complete v2. Line shopping shadow "
                        "tidak mengubah keputusan atau stake.")
        st.markdown("**Shadow Faktor Kandang 1,240 Split Lambda "
                    "CS/AH (prospektif)**")
        if evaluate_home_factor_shadow is None:
            st.info("Modul shadow faktor kandang belum tersedia pada "
                    "deploy ini. Keputusan produksi tidak berubah.")
        else:
            _hf_cols = lambda df: [c for c in df.columns
                                   if str(c).startswith(
                                       ("hf_", "match_uid",
                                        "home_goals", "away_goals",
                                        "home_team", "away_team"))]
            try:
                _hf = _cached_by_data(
                    "home_factor_1240_eval_v1",
                    [(hist, _hf_cols(hist)),
                     (pending_cc, _hf_cols(pending_cc)),
                     (dataset_cc, _hf_cols(dataset_cc))],
                    lambda: evaluate_home_factor_shadow(
                        hist, pending_df=pending_cc,
                        dataset_df=dataset_cc))
            except Exception as e:
                _hf = None
                st.info(f"Evaluator shadow faktor kandang belum dapat "
                        f"dihitung ({e}).")
            if _hf is not None:
                if not _hf.get("total_snapshot_n"):
                    st.info("Belum ada snapshot shadow faktor kandang "
                            "1,240. Snapshot mulai tersimpan pada Save "
                            "Pending berikutnya; target 1300 complete "
                            "prospektif settle, stake nyata Rp0.")
                else:
                    _learning_dl_df = pd.DataFrame([{
                        "Pending": _hf.get("pending_n"),
                        "Complete settle": _hf.get("settled_n"),
                        "Target": _hf.get("target_n"),
                        "Logloss CS": _hf.get("logloss"),
                        "Logloss baseline": _hf.get(
                            "logloss_baseline"),
                        "Selisih logloss (utama)": _hf.get(
                            "logloss_diff_shadow_minus_baseline"),
                        "Brier CS": _hf.get("brier_cs"),
                        "Selisih Brier CS": _hf.get("brier_cs_diff"),
                        "Brier AH": _hf.get("brier_ah"),
                        "Selisih Brier AH": _hf.get("brier_ah_diff"),
                        "Brier AH n": _hf.get("brier_ah_n"),
                        "Top-1 1-1": _hf.get("top1_11_share"),
                        "Hit top-1": _hf.get("hit1"),
                        "Hit top-3": _hf.get("hit_top3"),
                        "Progres": _hf.get("sample_progress"),
                    }])
                    st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV shadow faktor kandang 1,240",
                        _learning_dl_df,
                        "learning-home-factor-1240.csv",
                        "dl_learning_home_factor_1240")
                    st.caption(
                        f"Snapshot complete {_hf.get('complete_n', 0)}, "
                        f"incomplete {_hf.get('incomplete_n', 0)}, "
                        f"after_kickoff "
                        f"{_hf.get('after_kickoff_n', 0)}. Metrik "
                        "utama selisih logloss CS shadow-baseline "
                        "(negatif = shadow lebih baik); sekunder "
                        "selisih Brier CS/AH. Shadow tidak mengubah "
                        "keputusan, stake, threshold, atau gate "
                        "produksi; Paper Rp0.")
        st.markdown("**Shadow Fair 1X2 Shin (prospektif)**")
        if evaluate_shin_1x2_shadow is None:
            st.info("Modul shadow fair 1X2 Shin belum tersedia pada "
                    "deploy ini. Keputusan produksi tidak berubah.")
        else:
            _shin_cols = lambda df: [c for c in df.columns
                                     if str(c).startswith(
                                         ("shin1x2_", "match_uid",
                                          "home_goals", "away_goals",
                                          "home_team", "away_team"))]
            try:
                _shin = _cached_by_data(
                    "shin_1x2_eval_v1",
                    [(hist, _shin_cols(hist)),
                     (pending_cc, _shin_cols(pending_cc)),
                     (dataset_cc, _shin_cols(dataset_cc))],
                    lambda: evaluate_shin_1x2_shadow(
                        hist, pending_df=pending_cc,
                        dataset_df=dataset_cc))
            except Exception as e:
                _shin = None
                st.info(f"Evaluator shadow fair 1X2 Shin belum dapat "
                        f"dihitung ({e}).")
            if _shin is not None:
                if not _shin.get("total_snapshot_n"):
                    st.info("Belum ada snapshot shadow fair 1X2 Shin. "
                            "Snapshot mulai tersimpan pada Save "
                            "Pending berikutnya; target 1300 complete "
                            "prospektif settle, stake nyata Rp0.")
                else:
                    _learning_dl_df = pd.DataFrame([{
                        "Pending": _shin.get("pending_n"),
                        "Complete settle": _shin.get("settled_n"),
                        "Target": _shin.get("target_n"),
                        "Brier Shin": _shin.get("brier"),
                        "Brier proporsional": _shin.get("brier_prop"),
                        "Selisih Brier (utama)": _shin.get(
                            "brier_diff_shin_minus_prop"),
                        "Logloss Shin": _shin.get("logloss"),
                        "Logloss proporsional": _shin.get(
                            "logloss_prop"),
                        "Selisih logloss": _shin.get(
                            "logloss_diff_shin_minus_prop"),
                        "Progres": _shin.get("sample_progress"),
                    }])
                    st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV shadow fair 1X2 Shin",
                        _learning_dl_df,
                        "learning-shin-1x2.csv",
                        "dl_learning_shin_1x2")
                    st.caption(
                        f"Snapshot complete {_shin.get('complete_n', 0)}, "
                        f"incomplete {_shin.get('incomplete_n', 0)}, "
                        f"after_kickoff "
                        f"{_shin.get('after_kickoff_n', 0)}. Metrik "
                        "utama selisih Brier 1X2 Shin-proporsional "
                        "(negatif = Shin lebih baik); sekunder "
                        "selisih logloss. Shadow tidak mengubah "
                        "keputusan, stake, threshold, atau gate "
                        "produksi; Paper Rp0.")
        st.markdown("**Shadow Bivariate Poisson c=0,05 + Faktor "
                    "Kandang 1,240 (prospektif)**")
        if evaluate_bivariate_poisson_shadow is None:
            st.info("Modul shadow bivariate Poisson belum tersedia "
                    "pada deploy ini. Keputusan produksi tidak berubah.")
        else:
            _bp_cols = lambda df: [c for c in df.columns
                                   if str(c).startswith(
                                       ("bp_", "match_uid",
                                        "home_goals", "away_goals",
                                        "home_team", "away_team"))]
            try:
                _bp = _cached_by_data(
                    "home1240_biv_c05_eval_v1",
                    [(hist, _bp_cols(hist)),
                     (pending_cc, _bp_cols(pending_cc)),
                     (dataset_cc, _bp_cols(dataset_cc))],
                    lambda: evaluate_bivariate_poisson_shadow(
                        hist, pending_df=pending_cc,
                        dataset_df=dataset_cc))
            except Exception as e:
                _bp = None
                st.info(f"Evaluator shadow bivariate Poisson belum "
                        f"dapat dihitung ({e}).")
            if _bp is not None:
                if not _bp.get("total_snapshot_n"):
                    st.info("Belum ada snapshot shadow bivariate "
                            "Poisson c=0,05. Snapshot mulai tersimpan "
                            "pada Save Pending berikutnya; target 1300 "
                            "complete prospektif settle, stake nyata "
                            "Rp0.")
                else:
                    _learning_dl_df = pd.DataFrame([{
                        "Pending": _bp.get("pending_n"),
                        "Complete settle": _bp.get("settled_n"),
                        "Target": _bp.get("target_n"),
                        "Logloss CS": _bp.get("logloss"),
                        "Logloss baseline": _bp.get(
                            "logloss_baseline"),
                        "Selisih logloss (utama)": _bp.get(
                            "logloss_diff_shadow_minus_baseline"),
                        "Brier CS": _bp.get("brier_cs"),
                        "Selisih Brier CS": _bp.get("brier_cs_diff"),
                        "Brier AH": _bp.get("brier_ah"),
                        "Selisih Brier AH": _bp.get("brier_ah_diff"),
                        "Brier AH n": _bp.get("brier_ah_n"),
                        "Brier OU": _bp.get("brier_ou"),
                        "Selisih Brier OU": _bp.get("brier_ou_diff"),
                        "Brier OU n": _bp.get("brier_ou_n"),
                        "Top-1 1-1": _bp.get("top1_11_share"),
                        "Hit top-1": _bp.get("hit1"),
                        "Hit top-3": _bp.get("hit_top3"),
                        "Progres": _bp.get("sample_progress"),
                    }])
                    st.dataframe(style_outcome_table(_learning_dl_df),
                                 hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV shadow bivariate Poisson c=0,05",
                        _learning_dl_df,
                        "learning-bivariate-poisson-c05.csv",
                        "dl_learning_bivariate_poisson_c05")
                    # Indikator warna hasil shadow (Ery 2026-12-17):
                    # walau shadow/Paper Rp0, hasil settle selalu
                    # berwarna FULL WIN hijau, HALF WIN hijau muda,
                    # PUSH kuning, HALF LOSE oranye, FULL LOSE
                    # merah, sama seperti History Paper.
                    _bp_settled = _bp.get("settled") or []
                    if _bp_settled:
                        _bp_rows = []
                        for _e in _bp_settled[-100:]:
                            _ou_r = _e.get("ou_result")
                            _ah_r = _e.get("ah_result")
                            _badge = lambda _r: (
                                f"<span style='background-color:"
                                f"{paper_history_bg(_r)}; color:"
                                f"{'black' if _r == 'PUSH' else 'white'};"
                                f" padding:2px 8px; border-radius:8px;'>"
                                f"{safe_html(_r or '-')}</span>")
                            st.markdown(
                                f"{safe_html(_e.get('match'))} "
                                f"FT {safe_html(_e.get('ft'))} · "
                                f"OU {safe_html(_e.get('ou_line'))} "
                                f"{_badge(_ou_r)} · "
                                f"AH HOME {safe_html(_e.get('ah_line'))} "
                                f"{_badge(_ah_r)}",
                                unsafe_allow_html=True)
                            _bp_rows.append({
                                "Match": _e.get("match"),
                                "Kickoff UTC": _e.get("kickoff_utc"),
                                "FT": _e.get("ft"),
                                "Top-1": _e.get("top1"),
                                "OU line": _e.get("ou_line"),
                                "Hasil OU (OVER)": _ou_r,
                                "AH line": _e.get("ah_line"),
                                "Hasil AH (HOME)": _ah_r,
                                "Logloss": _e.get("logloss"),
                                "Logloss baseline": _e.get(
                                    "logloss_baseline"),
                            })
                        render_learning_csv_download(
                            "⬇️ Unduh CSV hasil settle bivariate "
                            "Poisson",
                            pd.DataFrame(_bp_rows),
                            "learning-bivariate-poisson-settled.csv",
                            "dl_learning_bivariate_poisson_settled")
                    st.caption(
                        f"Snapshot complete {_bp.get('complete_n', 0)}, "
                        f"incomplete {_bp.get('incomplete_n', 0)}, "
                        f"after_kickoff "
                        f"{_bp.get('after_kickoff_n', 0)}. Metrik "
                        "utama selisih logloss CS shadow-baseline "
                        "(negatif = shadow lebih baik); sekunder "
                        "selisih Brier CS/AH/OU. Warna hasil sisi "
                        "OVER dan AH HOME pada garis snapshot, bukan "
                        "taruhan. Shadow tidak mengubah keputusan, "
                        "stake, threshold, atau gate produksi; "
                        "Paper Rp0.")
        st.markdown("**Shadow OU HT + BTTS Sharp OddsPapi "
                    "(prospektif)**")
        if evaluate_ht_btts_shadow is None:
            st.info("Modul shadow OU HT + BTTS belum tersedia pada "
                    "deploy ini. Keputusan produksi tidak berubah.")
        else:
            _hb_cols = lambda df: [c for c in df.columns
                                   if str(c).startswith(
                                       ("htbtts_", "match_uid",
                                        "home_ht_goals",
                                        "away_ht_goals",
                                        "home_goals", "away_goals",
                                        "home_team", "away_team"))]
            try:
                _hb = _cached_by_data(
                    "ht_btts_eval_v1",
                    [(hist, _hb_cols(hist)),
                     (pending_cc, _hb_cols(pending_cc)),
                     (dataset_cc, _hb_cols(dataset_cc))],
                    lambda: evaluate_ht_btts_shadow(
                        hist, pending_df=pending_cc,
                        dataset_df=dataset_cc))
            except Exception as e:
                _hb = None
                st.info(f"Evaluator shadow OU HT + BTTS belum dapat "
                        f"dihitung ({e}).")
            if _hb is not None:
                if not _hb.get("total_snapshot_n"):
                    st.info("Belum ada snapshot shadow OU HT + BTTS. "
                            "Snapshot mulai tersimpan pada Save "
                            "Pending berikutnya bila kolom op_* "
                            "OddsPapi ter-join; target 1300 complete "
                            "prospektif settle per pasar, stake "
                            "nyata Rp0.")
                else:
                    _learning_dl_df = pd.DataFrame([{
                        "Pending": _hb.get("pending_n"),
                        "OU HT settle": _hb.get("ou_ht_settled_n"),
                        "Brier fair OU HT": _hb.get(
                            "ou_ht_brier_fair"),
                        "Over 0,5 HT settle": _hb.get(
                            "ou_ht05_settled_n"),
                        "Brier fair Over 0,5 HT": _hb.get(
                            "ou_ht05_brier_fair"),
                        "BTTS settle": _hb.get("btts_settled_n"),
                        "Brier model BTTS": _hb.get(
                            "btts_brier_model"),
                        "Brier fair BTTS": _hb.get("btts_brier_fair"),
                        "Selisih Brier BTTS (utama)": _hb.get(
                            "btts_brier_diff_model_minus_fair"),
                        "Taruhan shadow BTTS": _hb.get("btts_bet_n"),
                        "Profit hipotetis BTTS": _hb.get(
                            "btts_profit_hypothetical"),
                        "ROI flat BTTS": _hb.get("btts_roi_flat"),
                        "Progres": _hb.get("sample_progress"),
                    }])
                    st.dataframe(style_outcome_table(_learning_dl_df),
                                 hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV shadow OU HT + BTTS",
                        _learning_dl_df,
                        "learning-ou-ht-btts-shadow.csv",
                        "dl_learning_ou_ht_btts")
                    _hb_settled = _hb.get("settled") or []
                    if _hb_settled:
                        _hb_rows = []
                        for _e in _hb_settled[-100:]:
                            _badge = lambda _r: (
                                f"<span style='background-color:"
                                f"{paper_history_bg(_r)}; color:"
                                f"{'black' if _r == 'PUSH' else 'white'};"
                                f" padding:2px 8px; border-radius:8px;'>"
                                f"{safe_html(_r or '-')}</span>")
                            st.markdown(
                                f"{safe_html(_e.get('match'))} "
                                f"HT {safe_html(_e.get('ht'))} "
                                f"FT {safe_html(_e.get('ft'))} · "
                                f"OU HT {safe_html(_e.get('ou_ht_line'))} "
                                f"{_badge(_e.get('ou_ht_outcome'))} · "
                                f"BTTS {safe_html(_e.get('btts_side') or 'NO BET')} "
                                f"{_badge(_e.get('btts_outcome'))}",
                                unsafe_allow_html=True)
                            _hb_rows.append({
                                "Match": _e.get("match"),
                                "Kickoff UTC": _e.get("kickoff_utc"),
                                "HT": _e.get("ht"),
                                "FT": _e.get("ft"),
                                "OU HT line": _e.get("ou_ht_line"),
                                "Hasil OU HT (OVER)": _e.get(
                                    "ou_ht_outcome"),
                                "Brier fair OU HT": _e.get(
                                    "ou_ht_brier_fair"),
                                "Sisi BTTS": _e.get("btts_side"),
                                "Hasil BTTS": _e.get("btts_outcome"),
                                "Brier model BTTS": _e.get(
                                    "btts_brier_model"),
                                "Brier fair BTTS": _e.get(
                                    "btts_brier_fair"),
                                "Profit hipotetis BTTS": _e.get(
                                    "btts_profit_hypothetical"),
                            })
                        render_learning_csv_download(
                            "⬇️ Unduh CSV hasil settle OU HT + BTTS",
                            pd.DataFrame(_hb_rows),
                            "learning-ou-ht-btts-settled.csv",
                            "dl_learning_ou_ht_btts_settled")
                    st.caption(
                        f"Snapshot complete {_hb.get('complete_n', 0)}, "
                        f"partial {_hb.get('partial_n', 0)}, "
                        f"incomplete {_hb.get('incomplete_n', 0)}, "
                        f"after_kickoff "
                        f"{_hb.get('after_kickoff_n', 0)}. Metrik "
                        "utama selisih Brier BTTS model-fair sharp "
                        "(negatif = model lebih baik) dan Brier fair "
                        "OU HT; sekunder ROI flat hipotetis "
                        "Rp100.000. Warna hasil wajib tampil walau "
                        "shadow. Shadow tidak mengubah keputusan, "
                        "stake, threshold, atau gate produksi; "
                        "Paper Rp0.")
        # Lazy: evaluator berat hanya dihitung bila dibuka, agar tab
        # Learning tidak membebani memori/cold start (Oh no 2026-12-13).
    if st.checkbox("Tampilkan Evaluator Forward Conf Segmen",
                   value=False, key="show_conf_segment_forward"):
        # Evaluator forward conf segmen: hanya snapshot exact yang
        # dibekukan saat Save Pending (source='save') sebelum kickoff.
        st.markdown("**Evaluator Forward Conf Segmen (prospektif)**")
        if evaluate_conf_segment_forward is None:
            st.info(
                "Modul evaluator forward conf segmen belum tersedia pada "
                "deploy ini. Keputusan dan confidence R&D tidak berubah.")
        else:
            # hist/pending_cc/dataset_cc kini hanya dimuat di blok
            # lazy di atas; muat sendiri bila blok itu tertutup
            # (error local variable 'hist' bila evaluator lain tertutup).
            if 'hist' not in locals() or not isinstance(hist, pd.DataFrame):
                try:
                    hist = storage.load_dataframe(ResourceRegistry.HISTORY)
                except Exception:
                    hist = pd.DataFrame()
            if 'pending_cc' not in locals():
                try:
                    pending_cc = storage.load_dataframe(ResourceRegistry.PENDING)
                except Exception:
                    pending_cc = pd.DataFrame()
            if 'dataset_cc' not in locals():
                try:
                    dataset_cc = storage.load_dataframe(
                        ResourceRegistry.DATASET_WITH_GOAL)
                except Exception:
                    dataset_cc = pd.DataFrame()
            _seg_cols = lambda df: [c for c in df.columns if str(c).startswith(
                ("segment_snapshot", "ah_segment", "ou_segment",
                 "ah_conf_segment", "ou_conf_segment",
                 "cc_ah_p_model_raw", "cc_ah_p_market_devig",
                 "cc_ou_p_model_raw", "cc_ou_p_market_devig",
                 "match_uid", "home_team", "away_team", "league_name",
                 "kickoff", "home_goals", "away_goals", "close_ah",
                 "close_ou", "close_over", "close_under", "settlement",
                 "prediction", "recommendation", "stake", "ah_line",
                 "ah_display_line", "ah_model_side", "ah_selected_odds",
                 "ah_home_odds", "ah_away_odds", "ah_p_cover", "ah_p_push",
                 "ou_model_direction", "ou_model_line", "ou_selected_odds",
                 "ou_over_odds", "ou_under_odds", "ou_prob_selected",
                 "current_ou", "current_over_odds", "current_under_odds"))]
            try:
                seg_eval = _cached_by_data(
                    "conf_segment_forward_eval",
                    [(hist, _seg_cols(hist)),
                     (pending_cc, _seg_cols(pending_cc)),
                     (dataset_cc, _seg_cols(dataset_cc))],
                    lambda: evaluate_conf_segment_forward(
                        hist, pending_df=pending_cc, dataset_df=dataset_cc))
            except Exception as e:
                seg_eval = None
                st.info(
                    "Evaluator forward conf segmen belum dapat dihitung "
                    f"pada deploy ini ({e}). Keputusan produksi tidak berubah.")
            if seg_eval is not None:
                if not seg_eval.get("total_n"):
                    st.info(
                        "Belum ada snapshot conf segmen exact source='save' "
                        "sebelum kickoff. Snapshot mulai dinilai dari Save "
                        "Pending berikutnya; shadow tidak memengaruhi taruhan.")
                else:
                    seg_rows = []
                    for market in ("ah", "ou"):
                        market_eval = seg_eval.get(market, {})
                        for status, status_label in (
                                ("active", "Aktif"),
                                ("no_bet", "NO BET hipotetis"),
                                ("all", "Aktif + NO BET")):
                            buckets = market_eval.get(
                                "statuses", {}).get(status, {})
                            for bucket, bucket_label in (
                                    ("lt20", "seg_n <20"),
                                    ("20_49", "seg_n 20-49"),
                                    ("ge50", "seg_n >=50"),
                                    ("all", "semua seg_n")):
                                values = buckets.get(bucket, {})
                                roi = values.get("roi")
                                outcome = values.get(
                                    "outcome_fractional_rate")
                                clv_mean = values.get("clv_mean")
                                clv_pos = values.get("clv_positive")
                                seg_rows.append({
                                    "Pasar": market.upper(),
                                    "Kelompok": status_label,
                                    "History segmen": bucket_label,
                                    "Pending": values.get("pending_n"),
                                    "Settle": values.get("settled_n"),
                                    "Outcome fraksional": (
                                        f"{outcome:.1%}"
                                        if outcome is not None else "-"),
                                    "W": values.get("w"),
                                    "P": values.get("p"),
                                    "L": values.get("l"),
                                    "Profit flat": values.get("profit"),
                                    "ROI": (
                                        f"{roi:+.1%}"
                                        if roi is not None else "-"),
                                    "Brier segmen": values.get("brier_segment"),
                                    "Brier model": values.get("brier_model"),
                                    "Brier pasar": values.get("brier_market"),
                                    "LogLoss segmen": values.get(
                                        "log_loss_segment"),
                                    "LogLoss model": values.get(
                                        "log_loss_model"),
                                    "LogLoss pasar": values.get(
                                        "log_loss_market"),
                                    "ECE segmen": values.get("ece_segment"),
                                    "ECE model": values.get("ece_model"),
                                    "ECE pasar": values.get("ece_market"),
                                    "CLV n": values.get("clv_n"),
                                    "CLV rata-rata": (
                                        f"{clv_mean:+.2%}"
                                        if clv_mean is not None else "-"),
                                    "CLV positif": (
                                        f"{clv_pos:.1%}"
                                        if clv_pos is not None else "-"),
                                })
                    _learning_dl_df = pd.DataFrame(seg_rows)
                    st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                    render_learning_csv_download(
                        "⬇️ Unduh CSV conf segmen", _learning_dl_df, "learning-conf-segmen.csv", "dl_learning_conf_segment")

                    block_rows = []
                    for market in ("ah", "ou"):
                        market_eval = seg_eval.get(market, {})
                        for status, status_label in (
                                ("active", "Aktif"),
                                ("no_bet", "NO BET hipotetis"),
                                ("all", "Aktif + NO BET")):
                            for block in market_eval.get(
                                    "chronological_blocks", {}).get(status, []):
                                roi = block.get("roi")
                                outcome = block.get(
                                    "outcome_fractional_rate")
                                block_rows.append({
                                    "Pasar": market.upper(),
                                    "Kelompok": status_label,
                                    "Blok 50": block.get("block"),
                                    "Urutan settle": (
                                        f"{block.get('start_index')}-"
                                        f"{block.get('end_index')}"),
                                    "Kickoff awal": block.get("kickoff_start"),
                                    "Kickoff akhir": block.get("kickoff_end"),
                                    "n": block.get("n"),
                                    "Outcome fraksional": (
                                        f"{outcome:.1%}"
                                        if outcome is not None else "-"),
                                    "Profit flat": block.get("profit"),
                                    "ROI": (
                                        f"{roi:+.1%}"
                                        if roi is not None else "-"),
                                    "Brier segmen": block.get("brier_segment"),
                                    "Brier model": block.get("brier_model"),
                                    "Brier pasar": block.get("brier_market"),
                                    "CLV n": block.get("clv_n"),
                                    "CLV rata-rata": block.get("clv_mean"),
                                })
                    if block_rows:
                        st.caption(
                            "Blok kronologis conf segmen per 50 match settle, "
                            "urut kickoff. Blok terakhir yang belum penuh "
                            "jangan dibaca sebagai tren.")
                        _learning_dl_df = pd.DataFrame(block_rows)
                        st.dataframe(style_outcome_table(_learning_dl_df), hide_index=True)
                        render_learning_csv_download(
                            "⬇️ Unduh CSV blok conf segmen", _learning_dl_df, "learning-conf-segmen-blok.csv", "dl_learning_conf_segment_blocks")
                    excluded = seg_eval.get("excluded", {})
                    st.caption(
                        "Hanya snapshot exact segment_snapshot_source='save' "
                        "dengan timestamp sebelum kickoff yang masuk. "
                        f"Tidak masuk: {excluded.get('non_save_source', 0)} "
                        "source bukan save/backfill · "
                        f"{excluded.get('after_kickoff', 0)} sesudah kickoff · "
                        f"{excluded.get('missing_time', 0)} waktu tidak terbaca · "
                        f"{excluded.get('incomplete_snapshot_rows', 0)} "
                        "snapshot tidak lengkap. AH/OU dan aktif/NO BET "
                        "dipisah; seg_n adalah W+P+L history segmen saat "
                        "snapshot. Profit flat hipotetis Rp100.000, "
                        "half/push exact. Pending hanya dihitung; outcome, "
                        "Brier/log-loss/ECE conf segmen vs model vs pasar "
                        "de-vig, ROI, CLV same-line, dan blok kronologis "
                        "hanya dari match settle. Promosi hanya bila conf "
                        "segmen mengalahkan pasar secara prospektif pada "
                        "sampel cukup lintas pekan/liga; shadow tidak "
                        "mengubah keputusan, stake, atau confidence R&D.")

    st.markdown("---")
    render_learning_zip_download("dl_learning_zip_bottom", storage)


def render_database(session: SessionManager, storage: StorageProvider):
    st.subheader("🗄️ Database Monitor")
    resources = [ResourceRegistry.PENDING, ResourceRegistry.HISTORY, ResourceRegistry.DATASET, ResourceRegistry.DATASET_WITH_GOAL]
    data = []
    for r in resources:
        try: data.append([r.id, len(storage.load_dataframe(r)), "Active"])
        except: data.append([r.id, "Error", "Error"])
    st.table(pd.DataFrame(data, columns=["Resource","Rows","Status"]))


def render_debug(session: SessionManager):
    st.subheader("🐞 Debug Center")
    trace = session.get_debug_trace()
    if not trace: st.info("No trace")
    else:
        for line in trace[-100:]: st.text(line)


def render_performance(session: SessionManager, app_storage, db_storage):
    st.subheader("📊 Performance Center")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Model","✅" if app_storage.exists(ResourceRegistry.MODEL) else "❌")
    c2.metric("Dataset","✅" if db_storage.exists(ResourceRegistry.DATASET) else "❌")
    c3.metric("History","✅" if db_storage.exists(ResourceRegistry.HISTORY) else "❌")
    c4.metric("Threshold","✅" if db_storage.exists(ResourceRegistry.THRESHOLD) else "❌")


# ============================================================
# MAIN APP
# ============================================================
def main():
    st.set_page_config(page_title=APP_TITLE, layout="wide", initial_sidebar_state="expanded")
    _critical_errors = _critical_local_import_errors()
    if _critical_errors:
        # Fallback aman saat redeploy sebagian: tampilkan halaman
        # pemulihan, jangan instansiasi storage dan jangan izinkan
        # upload/Save Pending/settlement dengan modul inti hilang.
        st.title(f"⚽ {APP_TITLE}")
        st.error(
            "Aplikasi sedang menyelesaikan redeploy dan modul inti "
            "belum lengkap. Upload, Save Pending, dan settlement "
            "ditahan sementara agar dataset tidak tertulis setengah jadi.")
        st.caption(
            "Modul inti yang belum tersedia: "
            + ", ".join(sorted(_critical_errors)))
        if st.button("🔄 Coba muat ulang", key="retry_local_imports"):
            st.rerun()
        return
    load_css()
    session = SessionManager()

    app_storage = LocalStorageProvider()

    @st.cache_resource
    def get_db_storage(owner, repo, branch, token):
        # P0-5: provider di-cache sebagai resource supaya instance-nya (beserta
        # TTL read-cache di GitHubStorageProvider) bertahan antar rerun
        # Streamlit. Tanpa ini, setiap rerun membuat provider baru dan cache
        # baca selalu kosong, sehingga ~8+ panggilan GitHub terulang.
        return GitHubStorageProvider(owner, repo, branch, token)

    token = os.getenv("GITHUB_TOKEN") or st.secrets.get("GITHUB_TOKEN")
    if token:
        repo_full = os.getenv("GITHUB_REPOSITORY") or st.secrets.get("GITHUB_REPOSITORY", "teknisiery/football-ai-db")
        owner, repo = repo_full.split("/") if "/" in repo_full else ("teknisiery", repo_full)
        branch = os.getenv("GITHUB_BRANCH") or st.secrets.get("GITHUB_BRANCH", "main")
        db_storage = get_db_storage(owner, repo, branch, token)
    else:
        db_storage = LocalStorageProvider()
        st.sidebar.warning("Mode Offline: GitHub token tidak ditemukan. Data hanya disimpan lokal.")

    @st.cache_resource
    def get_predictor():
        _prov, _bytes = _durable_model_provenance(db_storage)
        if _bytes:
            import io as _io
            import joblib as _joblib
            bundle = _joblib.load(_io.BytesIO(_bytes))
            try:
                league_profile = db_storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
            except:
                league_profile = pd.DataFrame()
            _predictor = Predictor(
                bundle, league_profile=league_profile)
            _predictor.model_provenance = _prov
            return _predictor
        if app_storage.exists(ResourceRegistry.MODEL):
            bundle = app_storage.load_pickle(ResourceRegistry.MODEL)
            try:
                league_profile = db_storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
            except:
                league_profile = pd.DataFrame()
            _predictor = Predictor(
                bundle, league_profile=league_profile)
            if load_model_provenance is not None:
                _predictor.model_provenance = load_model_provenance(
                    BASE_DIR)
            return _predictor
        return None

    predictor = get_predictor()

    with st.sidebar:
        st.markdown("<div style='text-align:center;font-size:3rem;'>⚽</div>", unsafe_allow_html=True)
        st.title(APP_TITLE)
        # Sentinel storage-shard: versi ini wajib tampil sebelum settlement
        # dilanjutkan sesudah push (history/dataset dibaca dari manifest part).
        st.caption(f"v{APP_VERSION}")

        ev_over, ev_under, thr_source = ThresholdService.get_thresholds_with_source(db_storage)
        st.metric("Threshold Over", f"{ev_over:.2f}")
        st.metric("Threshold Under", f"{ev_under:.2f}")
        if thr_source == 'default':
            # P0-7: beri tahu pengguna bila threshold berasal dari nilai default,
            # bukan dari ev_threshold.json — sebelumnya pergantian ini diam-diam.
            st.warning("⚠️ Threshold memakai nilai default (0.02/0.02) karena ev_threshold.json tidak ditemukan di storage.")

        new_over = st.number_input("Min EV Over", value=ev_over, step=0.01)
        new_under = st.number_input("Min EV Under", value=ev_under, step=0.01)
        if st.button("Simpan Threshold"):
            db_storage.save_json(ResourceRegistry.THRESHOLD, {'ev_over': new_over, 'ev_under': new_under})
            st.success("Threshold disimpan")

        st.markdown("---")
        # Lazy sidebar: profil liga + editor hanya dimuat bila dibuka,
        # supaya home tidak membayar baca profil tiap rerun.
        if st.checkbox("⚙️ Pengaturan & Statistik Liga", value=False,
                       key="show_league_settings"):
            st.markdown("---")
            st.subheader("🎯 Threshold BTTS")
            try:
                profil_league = db_storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE)
                # Dashboard Statistik Liga: alias lama tidak tampil
                # terpisah, satu entri kanonis per liga.
                _profil_tampil = dedupe_league_profile(profil_league)
                league_list = sorted(
                    (f"[{int(r['league_code'])}] "
                     f"{league_display_name(int(r['league_code']), r.get('league_name'))}"
                     for _, r in _profil_tampil.iterrows()),
                    key=lambda s: s.split('] ', 1)[-1].lower())
                selected_league = st.selectbox("Liga", league_list)
                selected_code = int(selected_league.split(']')[0].replace('[', ''))
                _idx, _thr_row = preferred_league_row(
                    profil_league, selected_code)
                current_btts_thr = (_thr_row['btts_threshold']
                                    if _thr_row is not None else 0.22)
                new_btts_thr = st.number_input("Threshold BTTS", min_value=0.1, max_value=0.6, value=float(current_btts_thr), step=0.01)
                if st.button("Simpan Threshold BTTS"):
                    profil_league.loc[league_code_mask(profil_league, selected_code), 'btts_threshold'] = new_btts_thr
                    db_storage.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, profil_league)
                    st.cache_resource.clear()
                    st.success("Threshold BTTS disimpan.")
                    st.rerun()
                if st.button("Reset ke 0.22"):
                    profil_league.loc[league_code_mask(profil_league, selected_code), 'btts_threshold'] = 0.22
                    db_storage.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, profil_league)
                    st.cache_resource.clear()
                    st.success("Threshold direset ke 0.22.")
                    st.rerun()
            except:
                st.info("File profil liga tidak tersedia.")

            # ---- Edit Statistik Liga (pindah ke ui/league_editor.py) ----
            render_league_editor(db_storage, session)

            # ---- Update Semua Statistik Liga (tugas harian 10:00-14:00 WIB) ----
            with st.expander("🔄 Update Semua Statistik Liga"):
                st.caption(
                    "Memperbarui statistik utama (makeyourstats), Correct Score "
                    "(futbol24), dan prev/last round avg goal "
                    "(makeyourstats/goaloo, fallback makeyourstats-mingguan "
                    "khusus MLS/South Africa/ACT/Australian Championship) "
                    "untuk SEMUA liga sekaligus. "
                    "Deadline total 45 menit dengan checkpoint laporan "
                    "parsial tiap batch; bila deadline tercapai, sisa liga "
                    "tercatat dan dilanjutkan pada run berikutnya. Satu liga "
                    "gagal tidak menghentikan liga lain.")
                if st.button("🔄 Update Semua Statistik Liga Sekarang"):
                    if refresh_all_league_profiles is None:
                        st.warning(
                            "Fitur update massal belum tersedia di deployment ini "
                            "(modul lama) — tunggu redeploy selesai lalu muat ulang.")
                    else:
                        _progress = st.progress(0.0, text="Memulai update semua liga...")

                        def _on_progress(done, total, name):
                            _progress.progress(
                                done / total if total else 1.0,
                                text=f"Mengupdate liga {done}/{total}: {name}")

                        with st.spinner("Mengupdate semua statistik liga..."):
                            _report = refresh_all_league_profiles(
                                db_storage, session, progress_callback=_on_progress)
                        _progress.empty()
                        st.session_state["bulk_league_refresh_report"] = _report
                _report = st.session_state.get("bulk_league_refresh_report")
                if _report:
                    _status = _report.get("status")
                    _total = _report.get("total", len(_report.get("results", [])))
                    _processed = _report.get(
                        "processed", len(_report.get("results", [])))
                    _remaining = _report.get(
                        "remaining", len(_report.get("remaining_codes", [])))
                    _summary = (
                        f"{_processed}/{_total} liga diproses — "
                        f"statistik utama terupdate "
                        f"{_report.get('main_updated', 0)} "
                        f"(sudah terbaru {_report.get('main_unchanged', 0)}), "
                        f"Correct Score terupdate "
                        f"{_report.get('cs_updated', 0)}, "
                        f"round avg terupdate "
                        f"{_report.get('round_updated', 0)}.")
                    if _status == "done":
                        st.success(f"✅ Selesai: {_summary}")
                    elif _status == "partial":
                        st.warning(
                            f"⏸️ Update parsial (belum selesai): {_summary} "
                            f"Sisa {_remaining} liga tercatat di checkpoint "
                            "dan akan dilanjutkan pada run berikutnya.")
                    else:
                        st.error(
                            f"Update semua liga gagal: "
                            f"{_report.get('detail') or _status}. {_summary} "
                            f"Sisa {_remaining} liga.")
                    _times = []
                    if _report.get("started_at"):
                        _times.append(f"mulai {_report['started_at']}")
                    if _report.get("finished_at"):
                        _times.append(f"selesai {_report['finished_at']}")
                    elif _report.get("updated_at"):
                        _times.append(f"checkpoint {_report['updated_at']}")
                    if _report.get("resumed"):
                        _times.append(
                            "resume sisa "
                            f"{_report.get('resumed_remaining', _remaining)} liga")
                    if _times:
                        st.caption("Waktu UTC: " + "; ".join(_times) + ".")
                    if _report.get("checkpoint_error"):
                        st.warning(
                            "Checkpoint laporan gagal disimpan: "
                            f"{_report['checkpoint_error']}")
                    if _report.get("failed"):
                        st.warning(
                            f"⚠️ {len(_report['failed'])} liga bermasalah / "
                            "belum terpetakan:")
                        for _r in _report["failed"]:
                            st.caption(
                                f"- {_r.get('league_name')} "
                                f"({_r.get('league_code')}): "
                                f"utama={_r.get('main')}, "
                                f"CS={_r.get('correct_score')}, "
                                f"round={_r.get('round_avg')}"
                                + (f" ({round_source_label(_r.get('round_avg_source'))})"
                                   if _r.get('round_avg_source') else "")
                                + (f" — {_r['detail']}"
                                   if _r.get("detail") else ""))
                    with st.expander("📋 Laporan per liga"):
                        for _r in _report.get("results", []):
                            st.caption(
                                f"{_r.get('league_name')} "
                                f"({_r.get('league_code')}): "
                                f"utama={_r.get('main')}"
                                + (f" {_r['total_matches']} match"
                                   if _r.get("total_matches") else "")
                                + f", CS={_r.get('correct_score')}, "
                                f"round={_r.get('round_avg')}"
                                + (f" ({round_source_label(_r.get('round_avg_source'))})"
                                   if _r.get('round_avg_source') else ""))

            with st.expander("➕ Tambah Liga Baru"):
                with st.form("form_add_league"):
                    new_code = st.number_input("Kode Liga", min_value=1, step=1)
                    new_name = st.text_input("Nama Liga")
                    col1, col2 = st.columns(2)
                    with col1:
                        new_teams = st.number_input("Jumlah Tim", min_value=2, step=1)
                    with col2:
                        new_match_per_round = st.number_input("Match per Round", min_value=1, step=1)
                    st.markdown("**Statistik Awal**")
                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        new_avg = st.number_input("Avg Goals", min_value=0.0, value=2.5, step=0.1)
                    with c2:
                        new_over25 = st.number_input("Over 2.5 %", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
                    with c3:
                        new_btts = st.number_input("BTTS %", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
                    with c4:
                        new_under35 = st.number_input("Under 3.5 %", min_value=0.0, max_value=1.0, value=0.7, step=0.01)
                    submitted = st.form_submit_button("✅ Tambahkan Liga")
                    if submitted:
                        if not new_name.strip():
                            st.error("Nama liga wajib diisi.")
                        else:
                            success, msg = add_new_league(
                                int(new_code), new_name.strip(), new_avg, new_over25, new_btts, new_under35,
                                int(new_teams), int(new_match_per_round),
                                db_storage, app_storage
                            )
                            if success:
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)

        if st.button("🔄 Refresh Data"):
            st.cache_data.clear()
            st.session_state.pop("_loading_opt_cache", None)
            st.rerun()

    st.title(f"⚽ {APP_TITLE}")

    # Home lengkap sejak aplikasi dibuka: semua tab langsung tersedia
    # tanpa upload CSV. Upload dan prediksi baru ada di tab pertama.
    summary = None
    tab_shadow, tab1, tab_excel, tab2, tab2_5, tab_ah, tab_ou, tab_parlay, tab2_6, tab_ou_ht, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
        "🆕 Prediksi Baru",
        "📋 Pending", "📊 Tabel Excel", "📝 Settlement", "🎯 1X2",
        "🎯 AH", "📈 OU", "🎯 Parlay OU",
        "🤝 BTTS", "⏱️ OU HT", "🎯 Correct Score", "📜 History", "🧠 Learning",
        "🗄️ Database", "📋 Trans Log", "🐞 Debug", "📊 Perf"
    ], on_change="rerun", key="main_tabs")

    if tab_shadow.open:
        with tab_shadow:
            if session.uploaded_file is None:
                render_upload_section(session)
            else:
                st.markdown(f"**📤 {safe_html(session.uploaded_file.name)}**")
                if st.button("🔄 Ganti File"):
                    for _key in ("_combined_odds_cache", "_combined_odds_sig",
                                 "_manual_btts_odds", "_manual_btts_yes",
                                 "_manual_btts_no"):
                        st.session_state.pop(_key, None)
                    session.reset_upload_and_prediction()
                    st.rerun()

                if predictor is None:
                    st.warning("Model tidak ditemukan. Silakan latih model di tab Learning atau pastikan model.pkl tersedia.")
                else:
                    if session.analysis_needed:
                        session.analysis_needed = False
                        with st.spinner("Menganalisis..."):
                            run_analysis(session, db_storage, predictor)
                        st.rerun()

                    if not session.get_prediction_state().processed:
                        if st.button("🚀 ANALYZE MATCH", type="primary"):
                            run_analysis(session, db_storage, predictor)
                            st.rerun()

                if session.get_prediction_state().processed:
                    st.markdown("---")
                    combined_file = st.file_uploader("📊 Upload Odds 1X2 & Correct Score (CSV)", type=["csv"], key="combined_odds")
                    combined = {}
                    combined_changed = False
                    if combined_file:
                        try:
                            combined_bytes = combined_file.getvalue()
                            combined_sig = (combined_file.name, len(combined_bytes), hash(combined_bytes))
                            combined_changed = st.session_state.get("_combined_odds_sig") != combined_sig
                            if combined_changed:
                                ps = session.get_prediction_state()
                                match_uid = (
                                    ps.prediction_dataframe.iloc[0]['match_uid']
                                    if ps.prediction_dataframe is not None and not ps.prediction_dataframe.empty
                                    else None
                                )
                                combined = process_combined_odds(combined_bytes, match_uid, db_storage)
                                st.session_state["_combined_odds_cache"] = combined
                                st.session_state["_combined_odds_sig"] = combined_sig
                            else:
                                combined = st.session_state.get("_combined_odds_cache", {})
                        except Exception as e:
                            st.error(f"Gagal membaca file odds: {e}")
                            combined = {}
                            st.session_state.pop("_combined_odds_cache", None)
                            st.session_state.pop("_combined_odds_sig", None)
                    elif st.session_state.get("_combined_odds_cache"):
                        # Widget upload tidak dirender saat tab lain dibuka;
                        # odds yang sudah diupload tetap dipakai dari cache
                        # sesi, bukan dihapus hanya karena pindah tab.
                        combined = st.session_state["_combined_odds_cache"]

                    if combined:
                        session.uploaded_open_1x2 = combined.get('open_1x2')
                        session.uploaded_odds_1x2 = combined.get('1x2')
                        if combined.get('1x2') and combined_changed:
                            st.success("Odds 1X2 berhasil diunggah.")
                        session.uploaded_odds = combined.get('cs')
                        if combined.get('cs') and combined_changed:
                            st.success("Odds Correct Score berhasil diunggah.")
                        session.ah_odds = combined.get('ah')
                        session.btts_odds = combined.get('btts')
                        if combined.get('btts'):
                            st.session_state.pop("_manual_btts_odds", None)
                    else:
                        session.uploaded_odds = None
                        session.uploaded_odds_1x2 = None
                        session.uploaded_open_1x2 = None
                        session.ah_odds = None
                        session.btts_odds = None

                    # Input manual odds BTTS (bila file CS tidak punya BTTS): user
                    # memasukkan odds Yes/No dari bursanya, agar EV BTTS bisa dihitung.
                    # Fair odds aplikasi (dari probabilitas model) ditampilkan sebagai
                    # pembanding — bila odds bursa > fair odds, EV positif.
                    # Blok ini jalan tiap rerun SETELAH odds dari file diterapkan,
                    # supaya input manual tidak tertimpa oleh penetapan file.
                    if not session.btts_odds:
                        _manual_btts = st.session_state.get("_manual_btts_odds")
                        if _manual_btts:
                            session.btts_odds = _manual_btts
                        _pr = session.get_prediction_state().prediction_result or {}
                        _pb = _pr.get('prob_btts')
                        if _pb and 0 < _pb < 1:
                            _fair_yes = 1.0 / _pb
                            _fair_no = 1.0 / (1.0 - _pb)
                            st.caption(
                                f"📊 BTTS tidak ada di file. Fair odds aplikasi (model, prob BTTS {_pb:.0%}): "
                                f"Yes {_fair_yes:.2f} / No {_fair_no:.2f}. "
                                f"Masukkan odds BTTS dari bursa Anda agar EV bisa dihitung."
                            )
                        else:
                            st.caption("📊 BTTS tidak ada di file. Masukkan odds BTTS dari bursa Anda agar EV bisa dihitung.")
                        _c_yes, _c_no = st.columns(2)
                        with _c_yes:
                            _man_yes = st.number_input(
                                "Odds BTTS Yes (bursa)", min_value=0.0,
                                value=float((_manual_btts or {}).get('current_yes', 0.0)),
                                step=0.01, key="_manual_btts_yes",
                            )
                        with _c_no:
                            _man_no = st.number_input(
                                "Odds BTTS No (bursa)", min_value=0.0,
                                value=float((_manual_btts or {}).get('current_no', 0.0)),
                                step=0.01, key="_manual_btts_no",
                            )
                        if _man_yes and _man_yes > 1 and _man_no and _man_no > 1:
                            session.btts_odds = {
                                'current_yes': float(_man_yes), 'current_no': float(_man_no),
                                'open_yes': float(_man_yes), 'open_no': float(_man_no),
                            }
                            st.session_state["_manual_btts_odds"] = session.btts_odds

                    summary = get_match_prediction_summary(session, db_storage, predictor)
                    if summary:
                        # Status auto-refresh statistik liga (makeyourstats).
                        _rs = session.state.league_refresh_status
                        if _rs:
                            _st = _rs.get("status")
                            _nm = _rs.get("league_name") or f"liga {_rs.get('league_code')}"
                            if _st in ("refreshed", "added"):
                                _verb = "ditambahkan" if _st == "added" else "diperbarui"
                                st.success(
                                    f"🔄 Statistik {_nm} {_verb} otomatis dari makeyourstats "
                                    f"({ _rs.get('total_matches')} match, avg gol "
                                    f"{_rs.get('league_avg_goals')}).")
                            elif _st == "unchanged":
                                st.caption(
                                    f"🔄 Statistik {_nm} sudah terbaru "
                                    f"({ _rs.get('total_matches')} match).")
                            elif _st == "no_mapping":
                                st.warning(
                                    "🔄 Liga ini belum terpetakan ke makeyourstats — "
                                    "prediksi memakai statistik liga tersimpan. "
                                    "Tambahkan pemetaannya di league_sources.json.")
                            elif _st == "fetch_failed":
                                st.warning(
                                    "🔄 Gagal mengambil statistik liga terbaru "
                                    f"({_rs.get('detail', 'error')}) — prediksi memakai "
                                    "statistik liga tersimpan.")
                            # Status statistik tambahan (Correct Score futbol24 +
                            # round avg goal) — gagal-aman, tidak blokir prediksi.
                            _xs = _rs.get("extra_stats") or {}
                            if _xs:
                                _cs = _xs.get("correct_score")
                                _ra = _xs.get("round_avg")
                                if _cs == "updated" and _ra == "updated":
                                    st.caption(
                                        "🔄 Correct Score diperbarui dari futbol24 "
                                        f"({_xs.get('cs_total')} match, teratas "
                                        f"{_xs.get('cs_top')}); round avg goal diperbarui "
                                        f"dari {round_source_label(_xs.get('round_avg_source'))} (last "
                                        f"{_xs.get('last_round_avg_goals')}, prev "
                                        f"{_xs.get('prev_round_avg_goals')}).")
                                elif _cs == "updated" or _ra == "updated":
                                    _parts = []
                                    if _cs == "updated":
                                        _parts.append(
                                            f"Correct Score diperbarui dari futbol24 "
                                            f"({_xs.get('cs_total')} match)")
                                    if _ra == "updated":
                                        _parts.append(
                                            f"round avg goal diperbarui dari "
                                            f"{round_source_label(_xs.get('round_avg_source'))} "
                                            f"(last {_xs.get('last_round_avg_goals')}, "
                                            f"prev {_xs.get('prev_round_avg_goals')})")
                                    st.caption("🔄 " + "; ".join(_parts) + ".")
                                    _missing = []
                                    if _cs == "no_mapping":
                                        _missing.append("Correct Score (futbol24)")
                                    elif _cs == "fetch_failed":
                                        _missing.append("Correct Score (gagal fetch)")
                                    if _ra == "no_mapping":
                                        _missing.append("round avg goal (makeyourstats/goaloo)")
                                    elif _ra == "fetch_failed":
                                        _missing.append("round avg goal (gagal fetch)")
                                    if _missing:
                                        st.caption(
                                            "ℹ️ Tidak diperbarui: "
                                            + ", ".join(_missing)
                                            + " — memakai nilai tersimpan.")
                                else:
                                    st.caption(
                                        "ℹ️ Correct Score & round avg goal tidak "
                                        "diperbarui (" + str(_xs.get("detail", "")) + ") "
                                        "— memakai nilai tersimpan.")
                        render_prediction_card(summary)
                        if st.button("💾 Save Pending"):
                            _prov_errors = _stats_provenance_errors(
                                session.uploaded_df)
                            if _prov_errors:
                                st.error(
                                    "Save Pending ditolak, provenance "
                                    "stats tidak valid: "
                                    + " ".join(_prov_errors))
                                st.stop()
                            ps = session.get_prediction_state()
                            row = ps.prediction_dataframe.iloc[0].to_dict()
                            prediction_payload = ps.prediction_result or {}
                            serialized = serialize_prediction(prediction_payload)
                            row.update(serialized)
                            # Confidence utama match baru = R&D;
                            # confidence_ou legacy dari serialize
                            # ditimpa, confidence_btts dikosongkan.
                            if apply_confidence_rd_to_row is not None:
                                apply_confidence_rd_to_row(row, summary)
                            # PPG dari file unggahan (opsional)
                            if 'home_ppg_all' in session.uploaded_df.columns:
                                row['home_ppg_all'] = session.uploaded_df.iloc[0].get('home_ppg_all')
                            if 'away_ppg_all' in session.uploaded_df.columns:
                                row['away_ppg_all'] = session.uploaded_df.iloc[0].get('away_ppg_all')
                            if 'home_ppg_last5' in session.uploaded_df.columns:
                                row['home_ppg_last5'] = session.uploaded_df.iloc[0].get('home_ppg_last5')
                            if 'away_ppg_last5' in session.uploaded_df.columns:
                                row['away_ppg_last5'] = session.uploaded_df.iloc[0].get('away_ppg_last5')
                            kickoff_raw = session.uploaded_df['kickoff_time'].iloc[0] if 'kickoff_time' in session.uploaded_df.columns else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            kickoff_clean = normalize_kickoff(kickoff_raw)
                            row['kickoff_time'] = kickoff_clean
                            row['match_uid'] = f"{summary['home']}|{summary['away']}|{kickoff_clean}"
                            row['prediction_status'] = 'PENDING'
                            row['home_team'] = summary['home']
                            row['away_team'] = summary['away']
                            row['prediction'] = f"{summary['ou_pred']} {summary['ou_line']}"
                            row['recommendation'] = summary['recommendation']
                            row['stake'] = summary['stake']
                            # Evaluasi OU NO BET tetap disimpan lengkap.
                            for _col in (
                                    'ou_model_direction', 'ou_model_line',
                                    'ou_over_odds', 'ou_under_odds',
                                    'ou_selected_odds', 'ou_ev_over',
                                    'ou_ev_under', 'ou_selected_ev',
                                    'ou_prob_over', 'ou_prob_under',
                                    'ou_prob_selected', 'ou_no_bet_reason',
                                    'ou_ev_threshold_over',
                                    'ou_ev_threshold_under'):
                                row[_col] = summary.get(_col)
                            for col in EXPECTED_FEATURES + ['league_name']:
                                if col not in row: row[col] = np.nan

                            cs_recs = summary.get('cs_recommendations')
                            _top3_prob = {(int(s[0]), int(s[1])): s[2]
                                          for s in (summary.get('top3_scores') or [])
                                          if len(s) >= 3 and s[2] is not None}
                            if cs_recs:
                                for i, rec in enumerate(cs_recs):
                                    row[f'cs_score_{i+1}'] = f"{rec[0]}:{rec[1]}"
                                    row[f'cs_odds_{i+1}'] = rec[2]
                                    # Probabilitas model skor ini — ditampilkan
                                    # sebagai persentase + EV di kartu Pending.
                                    row[f'cs_prob_{i+1}'] = _top3_prob.get(
                                        (int(rec[0]), int(rec[1])))
                                    odds = rec[2]
                                    # CS DIJEDA: skor + odds tetap disimpan sebagai
                                    # data pembelajaran, tapi stake = 0 (tanpa taruhan).
                                    row[f'cs_stake_{i+1}'] = (round_stake(200000.0 / (odds - 1)) if odds > 1 else 0) if CS_BETTING_ENABLED else 0.0
                                # R1 (2026-12-05): taruhan CS maksimal 2 skor.
                                # Slot ke-3 tetap diisi skor ketiga top-3
                                # sebagai INFO (stake 0) bila odds tersedia,
                                # supaya kartu Pending menampilkan top-3 utuh
                                # dengan odds/EV; tanpa odds slot dikosongkan
                                # eksplisit (probabilitas tampil dari
                                # top3_scores_json).
                                for i in range(len(cs_recs) + 1, 4):
                                    row[f'cs_score_{i}'] = None
                                    row[f'cs_odds_{i}'] = None
                                    row[f'cs_stake_{i}'] = None
                                    row[f'cs_prob_{i}'] = None
                                _cs_odds = summary.get('cs_odds_dict') or {}
                                _rec_scores = {(int(r[0]), int(r[1]))
                                               for r in cs_recs}
                                for _s in (summary.get('top3_scores') or []):
                                    if len(_s) < 2:
                                        continue
                                    _key = (int(_s[0]), int(_s[1]))
                                    if _key in _rec_scores:
                                        continue
                                    _odds3 = _cs_odds.get(
                                        f"{_key[0]}:{_key[1]}")
                                    if _odds3 is None:
                                        _odds3 = _cs_odds.get("OTHER")
                                    if _odds3 is not None:
                                        row['cs_score_3'] = (
                                            f"{_key[0]}:{_key[1]}")
                                        row['cs_odds_3'] = _odds3
                                        row['cs_prob_3'] = _top3_prob.get(_key)
                                        row['cs_stake_3'] = 0.0
                                    break
                            else:
                                for i in range(1, 4):
                                    row[f'cs_score_{i}'] = None
                                    row[f'cs_odds_{i}'] = None
                                    row[f'cs_stake_{i}'] = None
                                    row[f'cs_prob_{i}'] = None

                            # Simpan data 1X2
                            if summary.get('prob_1x2_model'):
                                row['prob_1x2_model_home'] = summary['prob_1x2_model'].get('home')
                                row['prob_1x2_model_draw'] = summary['prob_1x2_model'].get('draw')
                                row['prob_1x2_model_away'] = summary['prob_1x2_model'].get('away')
                            if summary.get('prob_1x2_league'):
                                row['prob_1x2_league_home'] = summary['prob_1x2_league'].get('home')
                                row['prob_1x2_league_draw'] = summary['prob_1x2_league'].get('draw')
                                row['prob_1x2_league_away'] = summary['prob_1x2_league'].get('away')
                            if summary.get('prob_1x2_hybrid_final') or summary.get('prob_1x2_hybrid'):
                                hybrid = summary['prob_1x2_hybrid_final'] or summary['prob_1x2_hybrid']
                                row['prob_1x2_hybrid_home'] = hybrid.get('home')
                                row['prob_1x2_hybrid_draw'] = hybrid.get('draw')
                                row['prob_1x2_hybrid_away'] = hybrid.get('away')
                            if summary.get('fair_odds_1x2'):
                                row['fair_odds_1x2_home'] = summary['fair_odds_1x2'].get('home')
                                row['fair_odds_1x2_draw'] = summary['fair_odds_1x2'].get('draw')
                                row['fair_odds_1x2_away'] = summary['fair_odds_1x2'].get('away')
                            if summary.get('market_odds_1x2'):
                                row['market_odds_1x2_home'] = summary['market_odds_1x2'].get('home')
                                row['market_odds_1x2_draw'] = summary['market_odds_1x2'].get('draw')
                                row['market_odds_1x2_away'] = summary['market_odds_1x2'].get('away')
                            if summary.get('open_odds_1x2'):
                                row['open_odds_1x2_home'] = summary['open_odds_1x2'].get('home')
                                row['open_odds_1x2_draw'] = summary['open_odds_1x2'].get('draw')
                                row['open_odds_1x2_away'] = summary['open_odds_1x2'].get('away')

                            row['ev_1x2_home'] = summary.get('ev_1x2_home')
                            row['ev_1x2_draw'] = summary.get('ev_1x2_draw')
                            row['ev_1x2_away'] = summary.get('ev_1x2_away')
                            row['prediction_1x2'] = summary.get('prediction_1x2')
                            row['stake_1x2'] = summary.get('stake_1x2', 0)
                            # Alasan veto coherence (mis. 1X2 vs top-3 CS) — disimpan
                            # agar Pending Manager bisa menampilkan keterangan.
                            row['coherence_reason'] = summary.get('coherence_reason')
                            # Asian Handicap — pasar sisi pengganti 1X2.
                            row['prediction_ah'] = summary.get('prediction_ah')
                            row['stake_ah'] = summary.get('stake_ah', 0)
                            row['ah_line'] = summary.get('ah_line')
                            row['ah_voor'] = summary.get('ah_voor')
                            row['ev_ah_home'] = summary.get('ev_ah_home')
                            row['ev_ah_away'] = summary.get('ev_ah_away')
                            row['ah_home_odds'] = summary.get('ah_home_odds')
                            row['ah_away_odds'] = summary.get('ah_away_odds')
                            # Evaluasi AH NO BET: sisi model terbaik,
                            # garis tampil, odds/EV/probabilitas, alasan.
                            for _col in (
                                    'ah_model_side', 'ah_display_line',
                                    'ah_selected_odds', 'ah_selected_ev',
                                    'ah_p_home_cover', 'ah_p_away_cover',
                                    'ah_p_cover', 'ah_p_push', 'ah_p_lose',
                                    'ah_no_bet_reason', 'ah_ev_threshold'):
                                row[_col] = summary.get(_col)
                            # Kartu prediksi lengkap (JSON) — agar Pending Manager bisa
                            # menampilkan kartu yang sama seperti saat upload.
                            row['summary_json'] = summary_to_json(summary)

                            # Simpan data BTTS
                            row['prob_btts'] = summary.get('prob_btts')
                            row['recommendation_btts'] = summary.get('recommendation_btts')
                            row['stake_btts'] = summary.get('stake_btts', 0)
                            row['market_odds_btts_yes'] = summary.get('market_odds_btts_yes')
                            row['market_odds_btts_no'] = summary.get('market_odds_btts_no')
                            row['fair_odds_btts_yes'] = summary.get('fair_odds_btts_yes')
                            row['fair_odds_btts_no'] = summary.get('fair_odds_btts_no')
                            row['ev_btts_yes'] = summary.get('ev_btts_yes')
                            row['ev_btts_no'] = summary.get('ev_btts_no')
                            row['recommendation_btts_raw'] = row.get('recommendation_btts')
                            row['stake_btts_raw'] = row.get('stake_btts', 0)
                            row['btts_filter_version'] = summary.get('btts_filter_version', BTTS_FILTER_VERSION)
                            row['btts_filter_reason'] = summary.get('btts_filter_reason')
                            row['btts_filtered'] = summary.get('btts_filtered', False)
                            row = normalize_btts_record(row)

                            # BTTS odds
                            if session.btts_odds:
                                row['open_btts_yes'] = session.btts_odds.get('open_yes')
                                row['open_btts_no'] = session.btts_odds.get('open_no')
                                row['current_btts_yes'] = session.btts_odds.get('current_yes')
                                row['current_btts_no'] = session.btts_odds.get('current_no')
                            # AH odds
                            if session.ah_odds:
                                row['open_ah_line'] = session.ah_odds.get('open_line')
                                row['open_ah_home'] = session.ah_odds.get('open_home')
                                row['open_ah_away'] = session.ah_odds.get('open_away')
                                row['current_ah_line'] = session.ah_odds.get('current_line')
                                row['current_ah_home'] = session.ah_odds.get('current_home')
                                row['current_ah_away'] = session.ah_odds.get('current_away')
                                # Flag audit parser garis split negatif
                                # (2026-12-14); match lama tidak diubah.
                                row['open_ah_line_raw'] = session.ah_odds.get('open_line_raw')
                                row['current_ah_line_raw'] = session.ah_odds.get('current_line_raw')
                                row['ah_line_parse_flag'] = session.ah_odds.get('line_parse_flag', '')
                            # Movements
                            btts_mv = summary.get('btts_movement', {})
                            row['btts_movement_yes'] = btts_mv.get('yes', 0.0)
                            row['btts_movement_no'] = btts_mv.get('no', 0.0)
                            ah_mv = summary.get('ah_movement', {})
                            row['ah_movement_line'] = ah_mv.get('line', 0.0)
                            row['ah_movement_home'] = ah_mv.get('home', 0.0)
                            row['ah_movement_away'] = ah_mv.get('away', 0.0)

                            # --- Shadow prediction data ---
                            shadow_data = summary.get('shadow_prediction', {})
                            if shadow_data and 'error' not in shadow_data:
                                row['shadow_prob_over'] = shadow_data.get('shadow_prob_over')
                                row['shadow_prob_under'] = shadow_data.get('shadow_prob_under')
                                row['shadow_prob_home'] = shadow_data.get('shadow_prob_home')
                                row['shadow_prob_draw'] = shadow_data.get('shadow_prob_draw')
                                row['shadow_prob_away'] = shadow_data.get('shadow_prob_away')
                                row['shadow_prob_btts'] = shadow_data.get('shadow_prob_btts')
                                goal_diff = shadow_data.get('shadow_goal_diff_distribution')
                                if goal_diff:
                                    row['shadow_goal_diff_distribution'] = json.dumps(goal_diff) if isinstance(goal_diff, dict) else str(goal_diff)
                                row['shadow_prob_1x2_home'] = shadow_data.get('shadow_prob_1x2_home')
                                row['shadow_prob_1x2_draw'] = shadow_data.get('shadow_prob_1x2_draw')
                                row['shadow_prob_1x2_away'] = shadow_data.get('shadow_prob_1x2_away')
                                row['shadow_prob_btts_yes'] = shadow_data.get('shadow_prob_btts_yes')
                                row['shadow_prob_btts_no'] = shadow_data.get('shadow_prob_btts_no')
                                goal_diff_exact = shadow_data.get('shadow_goal_diff_exact')
                                if goal_diff_exact:
                                    row['shadow_goal_diff_exact'] = json.dumps(goal_diff_exact) if isinstance(goal_diff_exact, dict) else str(goal_diff_exact)
                                fusion_weights = shadow_data.get('fusion_weights')
                                if fusion_weights:
                                    row['fusion_weights'] = json.dumps(fusion_weights) if isinstance(fusion_weights, list) else str(fusion_weights)
                                row['fusion_version'] = shadow_data.get('fusion_version', '')

                            # Snapshot shadow market_anchor dibekukan saat
                            # Save Pending untuk evaluasi setelah settle.
                            ma_data = summary.get('market_anchor_shadow') or {}
                            if ma_data and 'error' not in ma_data:
                                for _col in MARKET_ANCHOR_COLUMNS:
                                    row[_col] = ma_data.get(_col)

                            # Snapshot kalibrasi confidence shadow AH/OU
                            # dibekukan saat Save Pending.
                            cc_data = summary.get(
                                'confidence_calibration_shadow') or {}
                            if cc_data and 'error' not in cc_data:
                                for _col in CONFIDENCE_CALIBRATION_COLUMNS:
                                    row[_col] = cc_data.get(_col)

                            # Snapshot opposite AH shadow dibekukan saat
                            # Save Pending; tidak memengaruhi taruhan.
                            opp_data = summary.get(
                                'opposite_ah_shadow') or {}
                            if opp_data and 'error' not in opp_data:
                                for _col in OPPOSITE_AH_COLUMNS:
                                    row[_col] = opp_data.get(_col)

                            # Snapshot fair odds murni A/B dibekukan saat
                            # Save Pending; bukan rekomendasi/stake.
                            pfo_data = summary.get(
                                'pure_fair_odds_shadow') or {}
                            if pfo_data and 'error' not in pfo_data:
                                for _col in PURE_FAIR_ODDS_COLUMNS:
                                    row[_col] = pfo_data.get(_col)

                            # Snapshot forward test threshold EV OU
                            # dibekukan ulang tepat saat Save Pending,
                            # supaya timestamp/status before-after
                            # kickoff adalah waktu simpan sebenarnya.
                            # Hanya pencatatan paralel; taruhan produksi
                            # tidak berubah.
                            if compute_ou_ev_threshold_forward is not None:
                                try:
                                    summary["ou_ev_threshold_forward"] = (
                                        compute_ou_ev_threshold_forward(
                                            summary,
                                            kickoff_time=row.get(
                                                'kickoff_time')))
                                except Exception as e:
                                    summary["ou_ev_threshold_forward"] = {
                                        'error': str(e)}
                            ou_fwd_data = summary.get(
                                'ou_ev_threshold_forward') or {}
                            if ou_fwd_data and 'error' not in ou_fwd_data:
                                for _col in OU_EV_FORWARD_COLUMNS:
                                    row[_col] = ou_fwd_data.get(_col)
                                row['summary_json'] = summary_to_json(summary)

                            # Paper AH + shadow keputusan menyusut
                            # dibekukan saat Save Pending. Stake AH
                            # nyata Rp0; OU tidak berubah.
                            for _col in GOVERNANCE_COLUMNS:
                                if _col in summary:
                                    row[_col] = summary.get(_col)
                            _shrunk_data = summary.get(
                                'shrunk_decision_shadow') or {}
                            if _shrunk_data and 'error' not in _shrunk_data:
                                for _col in GOVERNANCE_COLUMNS:
                                    if _col in _shrunk_data:
                                        row[_col] = _shrunk_data.get(_col)
                            # Snapshot AH V3 residual dibekukan ulang
                            # tepat saat Save Pending agar timestamp/
                            # status before-after kickoff exact waktu
                            # simpan. Paper saja; stake nyata Rp0 dan
                            # rekomendasi Paper AH tidak berubah.
                            if compute_ah_v3_shadow is not None:
                                try:
                                    _v3_prev = summary.get(
                                        'ah_v3_shadow') or {}
                                    _v3_feature = {
                                        **row,
                                        **(_v3_prev if isinstance(
                                            _v3_prev, dict) else {})}
                                    summary["ah_v3_shadow"] = (
                                        compute_ah_v3_shadow(
                                            _v3_feature, summary=summary,
                                            kickoff_time=row.get(
                                                'kickoff_time')))
                                except Exception as e:
                                    summary["ah_v3_shadow"] = {
                                        'error': str(e)}
                            _v3_data = summary.get('ah_v3_shadow') or {}
                            if _v3_data and 'error' not in _v3_data:
                                for _col in AH_V3_COLUMNS:
                                    row[_col] = _v3_data.get(_col)
                                row['summary_json'] = summary_to_json(summary)
                            if clv_adjusted is not None:
                                row.update(clv_adjusted(row))
                            if utc_fields is not None:
                                row.update(utc_fields(row))
                            # Provenance dibekukan saat Save Pending:
                            # waktu prediksi presisi, sumber/waktu odds
                            # dari CSV bila ada, status statistik liga.
                            if build_prediction_provenance is not None:
                                _uploaded_prov = getattr(
                                    session, "uploaded_df", None)
                                _raw_prov = {}
                                if (_uploaded_prov is not None
                                        and not _uploaded_prov.empty):
                                    _raw_prov = _uploaded_prov.iloc[0].to_dict()
                                # CSV mentah adalah sumber provenance
                                # open/current exact; field prediksi row
                                # tetap menang untuk keputusan/stake.
                                _prov_row = {**_raw_prov, **row}
                                for _key, _value in _raw_prov.items():
                                    if (_key.startswith(("ou_open_", "open_ou_"))
                                            or _key in (
                                                "open_ou", "open_over_odds",
                                                "open_under_odds",
                                                "odds_source",
                                                "odds_bookmaker",
                                                "odds_snapshot_at")):
                                        _prov_row[_key] = _value
                                row.update(build_prediction_provenance(
                                    _prov_row,
                                    league_refresh_status=(
                                        session.state.league_refresh_status),
                                    league_refresh_at=(
                                        session.state.league_refresh_at)))
                            if utc_fields is not None:
                                row.update(utc_fields(row))

                            db = DatabaseManager(db_storage)
                            existing_hist = db.load_history()
                            # Snapshot shadow segmen dibekukan dari history saat
                            # match disimpan, sebelum match ini masuk Pending.
                            _ah_wpl, _ou_wpl = compute_segment_wpl(existing_hist)
                            _ah_model_prob = summary.get('ah_p_cover')
                            row.update(build_segment_snapshot(
                                row, _ah_wpl, _ou_wpl,
                                score_probs=(
                                    prediction_payload.get('score_probs')
                                    if isinstance(prediction_payload, dict)
                                    else getattr(prediction_payload, 'score_probs', None)),
                                ah_model_prob=_ah_model_prob,
                                source='save'))
                            # Lengkapi segmen pada snapshot kalibrasi dari
                            # snapshot segmen yang baru dibekukan. Segmen
                            # AH snapshot lama hanya untuk AH aktif; untuk
                            # NO BET segment_key kalibrasi tetap tersimpan.
                            for _market in ('ah', 'ou'):
                                _seg_key = row.get(f'{_market}_segment_key')
                                if _seg_key:
                                    row[f'cc_{_market}_segment_key'] = _seg_key
                                row[f'cc_{_market}_segment_rate'] = row.get(
                                    f'{_market}_segment_rate')
                                row[f'cc_{_market}_conf_segment'] = row.get(
                                    f'{_market}_conf_segment')
                            _cc_summary = summary.get(
                                'confidence_calibration_shadow')
                            if isinstance(_cc_summary, dict) and 'error' not in _cc_summary:
                                for _col in CONFIDENCE_CALIBRATION_COLUMNS:
                                    if _col in row:
                                        _cc_summary[_col] = row.get(_col)
                                row['summary_json'] = summary_to_json(summary)
                            # Snapshot OU Line-Up dibekukan ulang tepat
                            # saat Save Pending sesudah conf segmen exact,
                            # supaya timestamp/status dan provenance
                            # adalah waktu simpan sebenarnya.
                            if compute_ou_line_up_shadow is not None:
                                try:
                                    summary["ou_line_up_shadow"] = (
                                        compute_ou_line_up_shadow(
                                            summary, row=row,
                                            kickoff_time=row.get(
                                                'kickoff_time')))
                                except Exception as e:
                                    summary["ou_line_up_shadow"] = {
                                        'error': str(e)}
                            ou_line_up_data = summary.get(
                                'ou_line_up_shadow') or {}
                            if ou_line_up_data and 'error' not in ou_line_up_data:
                                for _col in OU_LINE_UP_COLUMNS:
                                    row[_col] = ou_line_up_data.get(_col)
                                row['summary_json'] = summary_to_json(summary)
                            # Snapshot shadow parlay OU dibekukan tepat
                            # saat Save Pending, sesudah conf segmen
                            # exact source='save' dan fair odds A/B.
                            # Legacy confidence tidak dipakai seleksi;
                            # keputusan/stake produksi tidak berubah.
                            if compute_ou_parlay_shadow is not None:
                                try:
                                    summary["ou_parlay_shadow"] = (
                                        compute_ou_parlay_shadow(
                                            summary, row=row,
                                            kickoff_time=row.get(
                                                'kickoff_time')))
                                except Exception as e:
                                    summary["ou_parlay_shadow"] = {
                                        'error': str(e)}
                            ou_parlay_data = summary.get(
                                'ou_parlay_shadow') or {}
                            if ou_parlay_data and 'error' not in ou_parlay_data:
                                for _col in OU_PARLAY_COLUMNS:
                                    row[_col] = ou_parlay_data.get(_col)
                                row['summary_json'] = summary_to_json(summary)
                            # Snapshot Other 3-<5 + UNDER dibekukan ulang
                            # tepat saat Save Pending; odds Other exact
                            # dari file CS, veto shadow stake Rp0.
                            if compute_other_shadow is not None:
                                try:
                                    summary["other_shadow"] = (
                                        compute_other_shadow(
                                            summary, row=row,
                                            cs_odds=getattr(
                                                session, "uploaded_odds", None),
                                            kickoff_time=row.get(
                                                'kickoff_time')))
                                except Exception as e:
                                    summary["other_shadow"] = {
                                        'error': str(e)}
                            other_data = summary.get('other_shadow') or {}
                            if other_data and 'error' not in other_data:
                                for _col in OTHER_SHADOW_COLUMNS:
                                    row[_col] = other_data.get(_col)
                                row['summary_json'] = summary_to_json(summary)
                            # Snapshot XGB shrinkage + anchor 80/20
                            # dibekukan ulang tepat saat Save Pending.
                            if compute_xgb_shrink_anchor_shadow is not None:
                                try:
                                    _raw_xsa_save = {}
                                    _uploaded_xsa_save = getattr(
                                        session, "uploaded_df", None)
                                    if (_uploaded_xsa_save is not None
                                            and not _uploaded_xsa_save.empty):
                                        _raw_xsa_save = (
                                            _uploaded_xsa_save.iloc[0]
                                            .to_dict())
                                    summary["xgb_shrink_anchor_shadow"] = (
                                        compute_xgb_shrink_anchor_shadow(
                                            summary,
                                            row={**_raw_xsa_save, **row},
                                            kickoff_time=row.get(
                                                'kickoff_time')))
                                except Exception as e:
                                    summary["xgb_shrink_anchor_shadow"] = {
                                        'error': str(e)}
                            xsa_data = summary.get(
                                'xgb_shrink_anchor_shadow') or {}
                            if xsa_data and 'error' not in xsa_data:
                                for _col in XGB_SHRINK_ANCHOR_COLUMNS:
                                    row[_col] = xsa_data.get(_col)
                                row['summary_json'] = summary_to_json(summary)
                            # Snapshot anchor terbalik + DC anchor80 +
                            # line shopping dibekukan ulang tepat Save
                            # Pending sesudah xsa (p_model XGB final).
                            if compute_anchor_variants_shadow is not None:
                                try:
                                    _raw_av_save = {}
                                    _uploaded_av_save = getattr(
                                        session, "uploaded_df", None)
                                    if (_uploaded_av_save is not None
                                            and not _uploaded_av_save.empty):
                                        _raw_av_save = (
                                            _uploaded_av_save.iloc[0]
                                            .to_dict())
                                    summary["anchor_variants_shadow"] = (
                                        compute_anchor_variants_shadow(
                                            summary,
                                            row={**_raw_av_save, **row},
                                            kickoff_time=row.get(
                                                'kickoff_time')))
                                except Exception as e:
                                    summary["anchor_variants_shadow"] = {
                                        'error': str(e)}
                            av_data = summary.get(
                                'anchor_variants_shadow') or {}
                            if av_data and 'error' not in av_data:
                                for _col in ANCHOR_VARIANTS_COLUMNS:
                                    row[_col] = av_data.get(_col)
                                row['summary_json'] = summary_to_json(summary)
                            # Snapshot faktor kandang 1,240 dibekukan
                            # ulang tepat Save Pending dari score_probs
                            # final; Paper Rp0, keputusan tidak berubah.
                            if compute_home_factor_shadow is not None:
                                try:
                                    _raw_hf_save = {}
                                    _uploaded_hf_save = getattr(
                                        session, "uploaded_df", None)
                                    if (_uploaded_hf_save is not None
                                            and not _uploaded_hf_save.empty):
                                        _raw_hf_save = (
                                            _uploaded_hf_save.iloc[0]
                                            .to_dict())
                                    summary["home_factor_shadow"] = (
                                        compute_home_factor_shadow(
                                            summary,
                                            row={**_raw_hf_save, **row},
                                            kickoff_time=row.get(
                                                'kickoff_time')))
                                except Exception as e:
                                    summary["home_factor_shadow"] = {
                                        'error': str(e)}
                            hf_data = summary.get(
                                'home_factor_shadow') or {}
                            if hf_data and 'error' not in hf_data:
                                for _col in HOME_FACTOR_COLUMNS:
                                    row[_col] = hf_data.get(_col)
                                row['summary_json'] = summary_to_json(summary)
                            # Snapshot fair 1X2 Shin dibekukan ulang
                            # tepat Save Pending; Paper Rp0.
                            if compute_shin_1x2_shadow is not None:
                                try:
                                    _raw_shin_save = {}
                                    _uploaded_shin_save = getattr(
                                        session, "uploaded_df", None)
                                    if (_uploaded_shin_save is not None
                                            and not _uploaded_shin_save.empty):
                                        _raw_shin_save = (
                                            _uploaded_shin_save.iloc[0]
                                            .to_dict())
                                    summary["shin_1x2_shadow"] = (
                                        compute_shin_1x2_shadow(
                                            summary,
                                            row={**_raw_shin_save, **row},
                                            kickoff_time=row.get(
                                                'kickoff_time')))
                                except Exception as e:
                                    summary["shin_1x2_shadow"] = {
                                        'error': str(e)}
                            shin_data = summary.get(
                                'shin_1x2_shadow') or {}
                            if shin_data and 'error' not in shin_data:
                                for _col in SHIN_1X2_COLUMNS:
                                    row[_col] = shin_data.get(_col)
                                row['summary_json'] = summary_to_json(summary)
                            # Snapshot bivariate Poisson c=0,05
                            # dibekukan ulang tepat Save Pending dari
                            # score_probs final; Paper Rp0, keputusan
                            # tidak berubah.
                            if compute_bivariate_poisson_shadow is not None:
                                try:
                                    _raw_bp_save = {}
                                    _uploaded_bp_save = getattr(
                                        session, "uploaded_df", None)
                                    if (_uploaded_bp_save is not None
                                            and not _uploaded_bp_save.empty):
                                        _raw_bp_save = (
                                            _uploaded_bp_save.iloc[0]
                                            .to_dict())
                                    summary["bivariate_poisson_shadow"] = (
                                        compute_bivariate_poisson_shadow(
                                            summary,
                                            row={**_raw_bp_save, **row},
                                            kickoff_time=row.get(
                                                'kickoff_time')))
                                except Exception as e:
                                    summary["bivariate_poisson_shadow"] = {
                                        'error': str(e)}
                            bp_data = summary.get(
                                'bivariate_poisson_shadow') or {}
                            if bp_data and 'error' not in bp_data:
                                for _col in BIVARIATE_POISSON_COLUMNS:
                                    row[_col] = bp_data.get(_col)
                                row['summary_json'] = summary_to_json(summary)
                            # Snapshot OU HT + BTTS sharp dibekukan
                            # ulang tepat Save Pending; kolom op_*
                            # kosong = incomplete shadow, Paper Rp0,
                            # keputusan/gate tidak berubah.
                            if compute_ht_btts_shadow is not None:
                                try:
                                    _raw_hb_save = {}
                                    _uploaded_hb_save = getattr(
                                        session, "uploaded_df", None)
                                    if (_uploaded_hb_save is not None
                                            and not _uploaded_hb_save.empty):
                                        _raw_hb_save = (
                                            _uploaded_hb_save.iloc[0]
                                            .to_dict())
                                    summary["ht_btts_shadow"] = (
                                        compute_ht_btts_shadow(
                                            summary,
                                            row={**_raw_hb_save, **row},
                                            kickoff_time=row.get(
                                                'kickoff_time')))
                                except Exception as e:
                                    summary["ht_btts_shadow"] = {
                                        'error': str(e)}
                            hb_data = summary.get(
                                'ht_btts_shadow') or {}
                            if hb_data and 'error' not in hb_data:
                                for _col in HT_BTTS_COLUMNS:
                                    row[_col] = hb_data.get(_col)
                                row['summary_json'] = summary_to_json(summary)
                            # Cap provenance model per prediksi:
                            # hash + trained_through wajib tersimpan.
                            if stamp_prediction_provenance is not None:
                                stamp_prediction_provenance(
                                    row, {
                                        "model_sha256": summary.get(
                                            "model_sha256"),
                                        "trained_through_utc": summary.get(
                                            "model_trained_through_utc"),
                                        "n_train": summary.get(
                                            "model_n_train"),
                                        "status": summary.get(
                                            "model_provenance_status",
                                            "invalid")})
                            else:
                                for _col in MODEL_PROVENANCE_COLUMNS:
                                    row.setdefault(_col, summary.get(_col))
                                row["model_provenance_status"] = "invalid"
                            # Snapshot panel e-process primer dibekukan
                            # tepat Save Pending dari xsa final +
                            # provenance final. Gagal = panel kosong
                            # (fail closed inklusi), Save Pending dan
                            # Paper Rp0 tidak terblokir.
                            if compute_eprocess_snapshot is not None:
                                try:
                                    _ep_data = compute_eprocess_snapshot(row)
                                    for _col in EPROCESS_COLUMNS:
                                        row[_col] = _ep_data.get(_col)
                                except Exception:
                                    pass
                            if not existing_hist.empty and 'match_uid' in existing_hist.columns:
                                if row['match_uid'] in existing_hist['match_uid'].values:
                                    st.warning("Pertandingan ini sudah ada di History.")
                                    st.stop()

                            pend = db.load_pending()
                            if not pend.empty and row['match_uid'] in pend['match_uid'].values:
                                st.warning("Pertandingan sudah ada di Pending.")
                            else:
                                _new_row = pd.DataFrame([row])
                                pend = (pd.concat([pend, _new_row], ignore_index=True)
                                        if not pend.empty else _new_row)
                                pend = prioritize_columns(pend)
                                db.save_pending(pend)
                                st.success("Disimpan ke Pending!")
                            st.rerun()

            if summary:
                st.markdown("---")
                render_shadow_prediction(summary)
                render_market_anchor_shadow(summary)
            elif not session.get_prediction_state().processed:
                st.caption(
                    "Upload file CSV stats untuk membuat prediksi baru. "
                    "Tab Pending, Settlement, History, dan tab lain "
                    "tetap bisa dibuka tanpa upload.")
    if tab1.open:
        with tab1: render_pending(session, db_storage, predictor)
    if tab_excel.open:
        with tab_excel: render_excel_table(session, db_storage)
    if tab2.open:
        with tab2: render_settlement(session, db_storage)
    if tab2_5.open:
        with tab2_5: render_1x2_history(session, db_storage)
    if tab_ah.open:
        with tab_ah: render_ah_history(session, db_storage)
    if tab_ou.open:
        with tab_ou: render_ou_history(session, db_storage)
    if tab_parlay.open:
        with tab_parlay: render_ou_parlay(session, db_storage)
    if tab2_6.open:
        with tab2_6: render_btts_history(session, db_storage)
    if tab_ou_ht.open:
        with tab_ou_ht: render_ou_ht_history(session, db_storage)
    if tab3.open:
        with tab3: render_cs_history(session, db_storage)
    if tab4.open:
        with tab4: render_history(session, db_storage)
    if tab5.open:
        with tab5: render_learning(session, db_storage)
    if tab6.open:
        with tab6: render_database(session, db_storage)
    if tab7.open:
        with tab7: st.info("Transaction Log")
    if tab8.open:
        with tab8: render_debug(session)
    if tab9.open:
        with tab9: render_performance(session, app_storage, db_storage)

    if session.get_debug_trace():
        with st.expander("📜 Raw Debug Trace"):
            for line in session.get_debug_trace()[-100:]:
                st.text(line)


if __name__ == "__main__":
    main()
