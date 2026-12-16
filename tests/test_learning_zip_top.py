"""Tombol ZIP paling atas Learning, fail-open, evaluator lazy."""
import pathlib

APP = (pathlib.Path(__file__).resolve().parents[1] / "app.py").read_text()


def _learning_body():
    start = APP.index("def render_learning(")
    end = APP.index("\ndef render_database(", start)
    return APP[start:end]


def test_zip_button_first_before_subheader_latih_checkbox_storage():
    body = _learning_body()
    zip_at = body.index('render_learning_zip_download("dl_learning_zip_top"')
    assert zip_at < body.index('st.subheader("🧠 Learning Center")')
    assert zip_at < body.index('st.button("🚀 Latih Ulang Model")')
    assert zip_at < body.index("Tampilkan Evaluator Model & CLV")
    assert zip_at < body.index("storage.exists")


def test_history_exists_fail_open_no_early_return():
    body = _learning_body()
    assert "_history_exists = True  # fail open" in body
    assert 'if not storage.exists(ResourceRegistry.HISTORY): st.warning("History kosong."); return' not in body


def test_heavy_evaluators_lazy_behind_checkboxes():
    body = _learning_body()
    for label in ("Tampilkan Evaluator Model & CLV (berat)",
                  "Tampilkan Evaluator Shadow Learning (berat)",
                  "Tampilkan Evaluator Forward Conf Segmen"):
        assert label in body
    # ZIP top tidak memanggil evaluator berat
    top = body[:body.index('st.button("🚀 Latih Ulang Model")')]
    assert "evaluate_" not in top


def test_shrunk_and_ah_v3_cached_and_confidence_reuses_loads():
    body = _learning_body()
    assert '"shrunk_decision_eval"' in body
    assert '"ah_v3_eval"' in body
    assert 'locals().get("_shrunk_pending")' in body
    assert 'locals().get("_shrunk_dataset")' in body


def test_zip_helper_fail_open():
    start = APP.index("def render_learning_zip_download(")
    helper = APP[start:APP.index("\n\ndef ", start + 10)]
    assert "except Exception:" in helper
    assert "belum tersedia pada deploy ini" in helper
