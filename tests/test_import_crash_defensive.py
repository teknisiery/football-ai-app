"""Regresi crash import Streamlit 2026-12-14.

Log produksi menunjukkan KeyError (bukan ImportError) untuk modul
lokal config/utils/services/ui saat redeploy sebagian. Semua import
lokal di app.py harus berada di bawah ``except Exception``; modul
inti yang gagal harus menghentikan main() sebelum storage/upload/
settlement, dan evaluator berat harus lazy.
"""

import ast
from pathlib import Path


APP = Path(__file__).resolve().parents[1] / "app.py"
SOURCE = APP.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)
LOCAL_ROOTS = {"config", "utils", "services", "ui"}


def _parents():
    result = {}
    for node in ast.walk(TREE):
        for child in ast.iter_child_nodes(node):
            result[child] = node
    return result


PARENTS = _parents()


def _ancestors(node):
    while node in PARENTS:
        node = PARENTS[node]
        yield node


def test_all_local_imports_guarded_by_except_exception():
    unguarded = []
    for node in ast.walk(TREE):
        if not isinstance(node, ast.ImportFrom):
            continue
        if not node.module or node.module.split(".")[0] not in LOCAL_ROOTS:
            continue
        guarded = any(
            isinstance(parent, ast.Try)
            and any(
                handler.type is not None
                and ast.unparse(handler.type) == "Exception"
                for handler in parent.handlers
            )
            for parent in _ancestors(node)
        )
        if not guarded:
            unguarded.append((node.lineno, node.module))
    assert unguarded == []


def test_no_sys_modules_purge_or_reload():
    forbidden = []
    for node in ast.walk(TREE):
        if isinstance(node, ast.Attribute) and node.attr == "modules":
            # Membaca sys.modules tidak dilarang; yang dilarang adalah
            # menghapus/mengganti isinya. App saat ini tidak perlu
            # menyentuhnya sama sekali.
            forbidden.append((node.lineno, "sys.modules"))
        if isinstance(node, ast.Call):
            func = ast.unparse(node.func)
            if func in {"importlib.reload", "importlib.invalidate_caches"}:
                forbidden.append((node.lineno, func))
    assert forbidden == []


def test_critical_import_guard_before_storage_or_session():
    main = next(
        node for node in TREE.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    segment = ast.get_source_segment(SOURCE, main)
    guard = segment.index("_critical_local_import_errors()")
    assert guard < segment.index("SessionManager()")
    assert guard < segment.index("LocalStorageProvider()")
    assert "Upload, Save Pending, dan settlement" in segment
    assert "ditahan sementara" in segment


def test_model_evaluator_is_lazy_and_none_guarded():
    calls = [
        node for node in ast.walk(TREE)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "evaluate_model"
    ]
    assert calls, "panggilan evaluate_model tidak ditemukan"
    for call in calls:
        assert any(
            isinstance(parent, ast.If)
            and "show_model_evaluator" in ast.unparse(parent.test)
            for parent in _ancestors(call)
        )
    assert "Tampilkan Evaluator Model & CLV (berat)" in SOURCE
    assert "if evaluate_model is None:" in SOURCE


def test_import_error_helpers_record_critical_and_optional():
    wanted = {
        "_record_local_import_error",
        "_unavailable_local",
        "_critical_local_import_errors",
    }
    nodes = [
        node for node in TREE.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    namespace = {
        "_LOCAL_IMPORT_ERRORS": {},
        "_CRITICAL_LOCAL_IMPORTS": set(),
    }
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), str(APP), "exec"),
        namespace,
    )
    namespace["_record_local_import_error"](
        "config", KeyError("config"), critical=True)
    namespace["_record_local_import_error"](
        "services.ou_line_up_shadow",
        KeyError("services.ou_line_up_shadow"))
    assert namespace["_critical_local_import_errors"]() == {
        "config": "KeyError: 'config'"
    }
    unavailable = namespace["_unavailable_local"]("services.storage")
    try:
        unavailable()
    except RuntimeError as exc:
        assert "belum tersedia" in str(exc)
    else:
        raise AssertionError("fallback inti harus gagal eksplisit")
