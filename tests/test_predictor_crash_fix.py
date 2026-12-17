import ast, pathlib
src = pathlib.Path(__file__).resolve().parents[1].joinpath('app.py').read_text()
tree = ast.parse(src)
funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
for name in ('get_match_prediction_summary', 'render_pending'):
    args = [a.arg for a in funcs[name].args.args]
    assert 'predictor' in args, (name, args)
    # default None so old callers / partial redeploy never NameError
    assert funcs[name].args.defaults, name
# no bare predictor load in any top-level function lacking predictor param/local
for name, fn in funcs.items():
    params = {a.arg for a in fn.args.args} | {a.arg for a in fn.args.kwonlyargs}
    assigned = {t.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) for t in [n]}
    loads = [n for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == 'predictor' and isinstance(n.ctx, ast.Load)]
    if loads:
        assert 'predictor' in params or 'predictor' in assigned, name
assert 'get_match_prediction_summary(session, db_storage, predictor)' in src
assert 'render_pending(session, db_storage, predictor)' in src
print('predictor crash fix: 4/4 lulus')
