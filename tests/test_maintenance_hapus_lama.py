import pathlib

import pytest

from services import maintenance_hapus_lama as m
from services.resource_registry import ResourceRegistry

ARSIP = pathlib.Path(
    "/home/hatch/workspace/goals/football-ai-app-optimization/hidden_files/"
    "hapus_data_lama_20261222/arsip_sebelum_hapus")
PUSH = ARSIP.parent / "push"


class FakeStorage:
    def __init__(self, files):
        self.files = dict(files)
        self.writes = []

    def load_raw(self, resource):
        return self.files[resource.default_filename]

    def save_raw(self, resource, data):
        self.writes.append(resource.default_filename)
        self.files[resource.default_filename] = bytes(data)


def _files(folder):
    return {r.default_filename: (folder / r.default_filename).read_bytes()
            for r, _b, _a in m.EXPECTED}


@pytest.mark.skipif(not ARSIP.exists(), reason="arsip lokal tidak ada")
def test_run_matches_plan_and_filtered_files():
    storage = FakeStorage(_files(ARSIP))
    result = m.run_maintenance(storage)
    assert result["status"] == "done"
    assert result["candidates"] == 1327
    assert len(storage.writes) == 4
    for resource, before, after in m.EXPECTED:
        assert result["counts"][resource.default_filename] == (before, after)
        assert storage.files[resource.default_filename] == (
            PUSH / resource.default_filename).read_bytes()


@pytest.mark.skipif(not ARSIP.exists(), reason="arsip lokal tidak ada")
def test_idempotent_second_run_writes_nothing():
    storage = FakeStorage(_files(PUSH))
    result = m.run_maintenance(storage)
    assert result["status"] == "already_done"
    assert storage.writes == []


@pytest.mark.skipif(not ARSIP.exists(), reason="arsip lokal tidak ada")
def test_guard_abort_on_changed_repo_writes_nothing():
    files = _files(ARSIP)
    # Satu baris seragam baru masuk: hitungan berubah -> abort.
    hist = files["history_ou.csv"].decode()
    lines = hist.split("\n")
    files["history_ou.csv"] = (
        hist + lines[1].replace("2026-08", "2026-12") + "\n").encode()
    storage = FakeStorage(files)
    with pytest.raises(m.MaintenanceAbort):
        m.run_maintenance(storage)
    assert storage.writes == []
