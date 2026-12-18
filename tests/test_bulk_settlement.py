"""Bulk settlement: satu CSV, anti-duplikat match_uid, simpan sekali.

Antrean akhir pekan (59 kickoff bersamaan Sabtu 22:00 WIB) tidak
bisa dikejar Save Score satu-satu yang menulis ulang History,
dataset, Pending, dan profil liga per match. Bulk harus memberi
hasil record yang identik dengan settlement satu-satu, menolak
baris tidak valid tanpa membatalkan baris valid, dan tidak pernah
menduplikasi History.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.bulk_settlement import (
    build_bulk_template, plan_bulk_settlement)
import services.pending_service as pending_service
from services.pending_service import PendingService


def _pending_row(uid, home, away, league_code=999):
    return {
        'match_uid': uid, 'home_team': home, 'away_team': away,
        'league_name': 'Test League', 'league_code': league_code,
        'kickoff_time': '2026-12-19 22:00:00',
        'prediction': 'OVER 2.5', 'recommendation': 'NO BET', 'stake': 0.0,
        'current_ou': 2.5, 'current_over_odds': 1.80,
        'current_under_odds': 2.00,
        'prediction_ah': 'NO BET', 'stake_ah': 0.0, 'ah_line': -0.5,
    }


class _FakeStorage:
    def __init__(self, pending, history=None, dataset=None):
        self.data = {'pending': pending}
        if history is not None:
            self.data['history'] = history
        if dataset is not None:
            self.data['dataset_with_goal'] = dataset
        self.saves = []

    def exists(self, resource):
        return resource.id in self.data

    def load_dataframe(self, resource):
        return self.data.get(resource.id, pd.DataFrame()).copy()

    def save_dataframe(self, resource, df):
        self.saves.append(resource.id)
        self.data[resource.id] = df.copy()


def _upload(rows):
    return pd.DataFrame(rows, dtype=str).fillna('')


def test_template_berisi_match_uid_pending():
    pending = pd.DataFrame([
        _pending_row('A|B|2026-12-19 22:00:00', 'A', 'B'),
        _pending_row('C|D|2026-12-19 22:00:00', 'C', 'D'),
    ])
    template = build_bulk_template(pending)
    assert list(template['match_uid']) == [
        'A|B|2026-12-19 22:00:00', 'C|D|2026-12-19 22:00:00']
    assert 'ht_home_goals' in template.columns
    assert 'close_ou_record_at_raw' in template.columns


def test_plan_validasi_per_baris_tanpa_membatalkan_yang_valid():
    pending = pd.DataFrame([
        _pending_row('A|B|2026-12-19 22:00:00', 'A', 'B'),
        _pending_row('C|D|2026-12-19 22:00:00', 'C', 'D'),
        _pending_row('E|F|2026-12-19 22:00:00', 'E', 'F'),
        _pending_row('G|H|2026-12-19 22:00:00', 'G', 'H'),
    ])
    history = pd.DataFrame([_pending_row('G|H|2026-12-19 22:00:00', 'G', 'H')])
    upload = _upload([
        {'match_uid': 'A|B|2026-12-19 22:00:00',
         'ht_home_goals': '1', 'ht_away_goals': '0',
         'ft_home_goals': '2', 'ft_away_goals': '1',
         'close_ou_line': '2.5', 'close_over_odds': '1.90',
         'close_under_odds': '1.90'},
        # Belum diisi: dilewati, bukan error.
        {'match_uid': 'C|D|2026-12-19 22:00:00'},
        # HT melebihi FT: error baris ini saja.
        {'match_uid': 'E|F|2026-12-19 22:00:00',
         'ht_home_goals': '2', 'ht_away_goals': '0',
         'ft_home_goals': '1', 'ft_away_goals': '0'},
        # Sudah di History.
        {'match_uid': 'G|H|2026-12-19 22:00:00',
         'ht_home_goals': '0', 'ht_away_goals': '0',
         'ft_home_goals': '1', 'ft_away_goals': '0'},
        # Tidak dikenal.
        {'match_uid': 'X|Y|2026-12-19 22:00:00',
         'ht_home_goals': '0', 'ht_away_goals': '0',
         'ft_home_goals': '0', 'ft_away_goals': '0'},
        # Duplikat UID valid di file.
        {'match_uid': 'A|B|2026-12-19 22:00:00',
         'ht_home_goals': '0', 'ht_away_goals': '0',
         'ft_home_goals': '0', 'ft_away_goals': '0'},
        # Odds closing tanpa garis: ditolak.
        {'match_uid': 'C|D|2026-12-19 22:00:00',
         'ht_home_goals': '0', 'ht_away_goals': '0',
         'ft_home_goals': '1', 'ft_away_goals': '1',
         'close_over_odds': '1.90'},
    ])
    # Baris C|D kedua adalah duplikat UID di file (yang pertama
    # belum diisi), jadi statusnya DUPLIKAT, bukan SIAP.
    plan = plan_bulk_settlement(upload, pending, history)
    statuses = list(plan['preview']['status'])
    assert statuses[0] == 'SIAP'
    assert statuses[1] == 'BELUM DIISI'
    assert statuses[2].startswith('ERROR')
    assert statuses[3] == 'SUDAH DI HISTORY'
    assert statuses[4] == 'TIDAK DI PENDING'
    assert statuses[5] == 'DUPLIKAT DI FILE'
    assert statuses[6] == 'DUPLIKAT DI FILE'
    assert len(plan['entries']) == 1
    assert plan['entries'][0]['ft_home_goals'] == 2


def test_plan_odds_tanpa_garis_dan_alias_skor():
    pending = pd.DataFrame([
        _pending_row('A|B|2026-12-19 22:00:00', 'A', 'B')])
    upload = _upload([{
        'match_uid': 'A|B|2026-12-19 22:00:00',
        'home_ht_goals': '0', 'away_ht_goals': '0',
        'home_goals': '1', 'away_goals': '0',
        'close_over_odds': '1.90'}])
    plan = plan_bulk_settlement(upload, pending)
    assert plan['entries'] == []
    assert 'close_ou_line kosong' in plan['preview'].iloc[0]['status']


def test_bulk_simpan_sekali_dan_anti_duplikat(monkeypatch):
    monkeypatch.setattr(
        pending_service, 'update_league_profiles_bulk',
        lambda *a, **k: 0)
    rows = [
        _pending_row('A|B|2026-12-19 22:00:00', 'A', 'B'),
        _pending_row('C|D|2026-12-19 22:00:00', 'C', 'D'),
        _pending_row('E|F|2026-12-19 22:00:00', 'E', 'F'),
    ]
    pending = pd.DataFrame(rows)
    # E|F sudah ada di History tetapi masih nyangkut di Pending.
    history = pd.DataFrame([rows[2]])
    storage = _FakeStorage(pending, history=history)
    upload = _upload([
        {'match_uid': 'A|B|2026-12-19 22:00:00',
         'ht_home_goals': '1', 'ht_away_goals': '0',
         'ft_home_goals': '2', 'ft_away_goals': '1',
         'close_ou_line': '2.5', 'close_over_odds': '1.90',
         'close_under_odds': '1.90',
         'close_ah_line_internal': '0.5',
         'close_ah_home_odds': '1.95', 'close_ah_away_odds': '1.85',
         'close_1x2_home_odds': '2.10', 'close_1x2_draw_odds': '3.30',
         'close_1x2_away_odds': '3.40',
         'closing_source': 'goaloo Bet365 cid 8'},
        {'match_uid': 'C|D|2026-12-19 22:00:00',
         'ht_home_goals': '0', 'ht_away_goals': '0',
         'ft_home_goals': '0', 'ft_away_goals': '0'},
        {'match_uid': 'E|F|2026-12-19 22:00:00',
         'ht_home_goals': '0', 'ht_away_goals': '1',
         'ft_home_goals': '0', 'ft_away_goals': '2'},
    ])
    plan = plan_bulk_settlement(upload, pending, history)
    # E|F tidak masuk entries karena sudah di History; tambahkan
    # manual untuk membuktikan eksekusi menegakkan ulang anti-
    # duplikat dari storage segar walau pratinjau dilewati.
    entries = plan['entries'] + [{
        'row_dict': rows[2], 'ht_home_goals': 0, 'ht_away_goals': 1,
        'ft_home_goals': 0, 'ft_away_goals': 2, 'closing_odds': {}}]
    outcome = PendingService.process_bulk_settlement(entries, storage)

    assert outcome['settled'] == [
        'A|B|2026-12-19 22:00:00', 'C|D|2026-12-19 22:00:00']
    assert outcome['already_history'] == ['E|F|2026-12-19 22:00:00']
    saved_history = storage.data['history']
    assert len(saved_history) == 3  # 1 lama + 2 baru, tanpa duplikat
    assert saved_history['match_uid'].is_unique
    assert storage.data['pending'].empty
    assert len(storage.data['dataset_with_goal']) == 2
    # Satu kali simpan per file untuk seluruh batch.
    assert storage.saves.count('history') == 1
    assert storage.saves.count('dataset_with_goal') == 1
    assert storage.saves.count('pending') == 1
    record_a = saved_history[
        saved_history['match_uid'] == 'A|B|2026-12-19 22:00:00'].iloc[0]
    assert record_a['home_goals'] == 2 and record_a['away_goals'] == 1
    assert float(record_a['close_over_odds']) == 1.90
    assert record_a['prediction_status'] == 'VALIDATED'

    # Jalankan batch yang sama lagi: tidak ada duplikat baru.
    outcome2 = PendingService.process_bulk_settlement(entries, storage)
    assert outcome2['settled'] == []
    assert len(storage.data['history']) == 3


def test_bulk_record_identik_settlement_satu_satu(monkeypatch):
    monkeypatch.setattr(
        pending_service, 'update_league_profile', lambda *a, **k: None)
    monkeypatch.setattr(
        pending_service, 'update_league_profiles_bulk',
        lambda *a, **k: 0)
    row = _pending_row('A|B|2026-12-19 22:00:00', 'A', 'B')
    closing = {
        'close_ou_line': 2.5, 'close_over_odds': 1.90,
        'close_under_odds': 1.90, 'closing_source': 'goaloo Bet365 cid 8'}
    single_storage = _FakeStorage(pd.DataFrame([row]))
    ok, _msg, single = PendingService.process_settlement(
        dict(row), 1, 0, 2, 1, single_storage, closing_odds=dict(closing))
    assert ok

    bulk_storage = _FakeStorage(pd.DataFrame([row]))
    outcome = PendingService.process_bulk_settlement([{
        'row_dict': dict(row), 'ht_home_goals': 1, 'ht_away_goals': 0,
        'ft_home_goals': 2, 'ft_away_goals': 1,
        'closing_odds': dict(closing)}], bulk_storage)
    bulk = outcome['records'][0]
    for col in ('match_uid', 'home_ht_goals', 'away_ht_goals',
                'home_goals', 'away_goals', 'totalgol_ft',
                'close_ou_line', 'close_over_odds', 'close_under_odds',
                'prediction_status'):
        assert bulk[col] == single[col], col
    for col in single:
        if col == 'settlement_time':
            continue
        assert col in bulk, f'bulk kehilangan {col}'


def test_pending_kosong_template_dan_pratinjau_aman():
    # Keadaan default Ery: Pending kosong. Template tetap terunduh
    # (header saja) dan CSV terisi tidak menghasilkan entri simpan.
    template = build_bulk_template(pd.DataFrame())
    assert template.empty
    assert 'match_uid' in template.columns
    plan = plan_bulk_settlement(_upload([{
        'match_uid': 'A|B|2026-12-19 22:00:00',
        'ht_home_goals': '1', 'ht_away_goals': '0',
        'ft_home_goals': '2', 'ft_away_goals': '1',
    }]), pd.DataFrame(), pd.DataFrame())
    assert plan['entries'] == []
    assert plan['counts'].get('TIDAK DI PENDING') == 1


def test_render_pending_merender_bulk_sebelum_return_kosong():
    # Regresi sentinel 18 Des 2026: return "Belum ada data." saat
    # Pending kosong mendahului render_bulk_settlement, sehingga
    # expander bulk tidak pernah tampil di keadaan default.
    import ast
    app_path = Path(__file__).resolve().parents[1] / 'app.py'
    tree = ast.parse(app_path.read_text(encoding='utf-8'))
    funcs = {node.name: node for node in tree.body
             if isinstance(node, ast.FunctionDef)}
    render_pending = funcs['render_pending']
    bulk_lines = [node.lineno for node in ast.walk(render_pending)
                  if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Name)
                  and node.func.id == 'render_bulk_settlement']
    empty_info_lines = [
        node.lineno for node in ast.walk(render_pending)
        if isinstance(node, ast.Constant)
        and node.value == 'Belum ada data.']
    assert bulk_lines and empty_info_lines
    assert min(bulk_lines) < min(empty_info_lines)
    # Expander sentinel dirender sebelum cek modul bulk None
    # (partial redeploy tidak menyembunyikan kontrolnya).
    render_bulk = funcs['render_bulk_settlement']
    expander_lines = [node.lineno for node in ast.walk(render_bulk)
                      if isinstance(node, ast.Constant)
                      and isinstance(node.value, str)
                      and 'Bulk Settlement (satu CSV' in node.value]
    none_check_lines = [
        node.lineno for node in ast.walk(render_bulk)
        if isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Name)
        and node.left.id == 'build_bulk_template']
    assert expander_lines and none_check_lines
    assert min(expander_lines) < min(none_check_lines)
