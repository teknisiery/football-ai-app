# services/league_alias.py
"""Alias kode liga lama -> kode kanonis (registry Ery 2026-12-14).

Satu liga satu kode kanonis. Kode sementara lama 90001-90007 terlanjur
tersimpan di match/profil lama; data lama TIDAK ditulis ulang. Modul ini
hanya menyatukan pembacaan: filter, evaluator/threshold per liga, dan
dashboard Statistik Liga memperlakukan alias dan kanonis sebagai liga
yang sama (mis. Poland I Liga 90003 = Poland 1. Liga 229).

Sumber: workspace/review/sample_collection_20261206/
league_code_registry.json (alias_of). Alias jangan dipakai ulang untuk
liga lain; liga baru memakai kode kanonisnya.
"""
import math
import re
import unicodedata

LEAGUE_CODE_ALIASES = {
    90001: 247,   # Bulgaria Parva Liga
    90002: 491,   # Germany 3. Liga
    90003: 229,   # Poland 1. Liga
    90004: 171,   # Cyprus 1. Division
    90005: 187,   # Hungary NB I
    90006: 266,   # Israel Ligat ha'Al
    90007: 629,   # Malta Premier League
}

CANONICAL_LEAGUE_NAMES = {
    247: "Bulgaria Parva Liga",
    491: "Germany 3. Liga",
    229: "Poland 1. Liga",
    171: "Cyprus 1. Division",
    187: "Hungary NB I",
    266: "Israel Ligat ha'Al",
    629: "Malta Premier League",
}

# Nama lama di profil/match lama -> kode kanonis, untuk baris tanpa
# league_code yang bisa dibaca. Hanya nama yang tidak ambigu di dataset
# kita; "Premier League" sengaja TIDAK dipetakan dari nama saja.
_LEAGUE_NAME_ALIASES = {
    "parva liga": 247,
    "bulgaria parva liga": 247,
    "3 liga": 491,
    "germany 3 liga": 491,
    "i liga": 229,
    "poland i liga": 229,
    "poland 1 liga": 229,
    "1 division": 171,
    "cyprus 1 division": 171,
    "nb i": 187,
    "hungary nb i": 187,
    "ligat ha al": 266,
    "israel ligat ha al": 266,
    "malta premier league": 629,
}


def _norm_name(name) -> str:
    text = unicodedata.normalize("NFKD", str(name or ""))
    text = text.encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def canonical_league_code(value, default=None):
    """Kode kanonis dari kode apa pun (90003 -> 229); gagal -> default."""
    if value is None:
        return default
    try:
        if isinstance(value, float) and math.isnan(value):
            return default
        code = int(float(value)) if isinstance(value, str) and \
            re.fullmatch(r"\d+(\.0+)?", value.strip()) else int(value)
    except (TypeError, ValueError):
        return default
    return LEAGUE_CODE_ALIASES.get(code, code)


def equivalent_league_codes(value) -> tuple:
    """Semua kode yang berarti liga yang sama dengan ``value``."""
    canonical = canonical_league_code(value)
    if canonical is None:
        return ()
    codes = [canonical]
    codes += [alias for alias, target in LEAGUE_CODE_ALIASES.items()
              if target == canonical]
    return tuple(codes)


def is_league_alias(value) -> bool:
    try:
        return int(value) in LEAGUE_CODE_ALIASES
    except (TypeError, ValueError):
        return False


def canonical_league_name(code=None, name=None):
    """Nama kanonis bila liga dikenal alias/kanonis; selain itu nama apa adanya."""
    canonical = canonical_league_code(code)
    if canonical in CANONICAL_LEAGUE_NAMES:
        return CANONICAL_LEAGUE_NAMES[canonical]
    if canonical is None:
        by_name = _LEAGUE_NAME_ALIASES.get(_norm_name(name))
        if by_name in CANONICAL_LEAGUE_NAMES:
            return CANONICAL_LEAGUE_NAMES[by_name]
    text = str(name or "").strip()
    return text or None


def league_group_key(code=None, name=None) -> str:
    """Kunci pengelompokan liga: kode kanonis, fallback nama ternormalisasi."""
    canonical = canonical_league_code(code)
    if canonical is not None:
        return f"code:{canonical}"
    by_name = _LEAGUE_NAME_ALIASES.get(_norm_name(name))
    if by_name is not None:
        return f"code:{by_name}"
    return f"name:{_norm_name(name)}"


def league_row_key(row) -> str:
    """Kunci liga dari dict/Series baris match atau profil."""
    def _get(key):
        try:
            return row.get(key)
        except AttributeError:
            return None
    return league_group_key(_get("league_code"), _get("league_name"))


def league_code_mask(df, code, column="league_code"):
    """Mask boolean baris liga yang sama (alias + kanonis) di DataFrame."""
    import pandas as pd
    if df is None or column not in getattr(df, "columns", []):
        return pd.Series(False, index=getattr(df, "index", []))
    codes = equivalent_league_codes(code)
    if not codes:
        return pd.Series(False, index=df.index)
    numeric = pd.to_numeric(df[column], errors="coerce")
    return numeric.isin(codes)


def preferred_league_row(df, code, column="league_code"):
    """Baris profil pilihan untuk satu liga: kanonis dulu, lalu alias.

    Mengembalikan (index, row) atau (None, None). Data tidak diubah.
    """
    mask = league_code_mask(df, code, column)
    if not mask.any():
        return None, None
    canonical = canonical_league_code(code)
    numeric = df[column].apply(lambda v: canonical_league_code(v))
    exact = mask & (df[column].apply(
        lambda v: canonical_league_code(v) == canonical
        and not is_league_alias(v)))
    chosen = exact if exact.any() else mask
    idx = df[chosen].index[0]
    return idx, df.loc[idx]


def dedupe_league_profile(df, column="league_code"):
    """Salinan profil satu baris per liga kanonis untuk tampilan.

    Baris kanonis dipilih bila ada, selain itu baris alias ditampilkan
    dengan kode/nama kanonis. Kolom ``_source_league_codes`` mencatat
    kode asal agar simpan/editor tetap mengenai baris lama. DataFrame
    asal tidak diubah.
    """
    import pandas as pd
    if df is None or getattr(df, "empty", True) or \
            column not in getattr(df, "columns", []):
        return df.copy() if df is not None else pd.DataFrame()
    out = df.copy()
    out["_canonical_league_code"] = out[column].apply(
        lambda v: canonical_league_code(v))
    out["_is_alias_row"] = out[column].apply(is_league_alias)
    # Kanonis (False) sebelum alias (True); urutan asal dipertahankan.
    out["_orig_order"] = range(len(out))
    out = out.sort_values(
        ["_is_alias_row", "_orig_order"], kind="stable")
    sources = {}
    for _, row in out.iterrows():
        key = row["_canonical_league_code"]
        try:
            sources.setdefault(key, []).append(int(row[column]))
        except (TypeError, ValueError):
            continue
    deduped = out.drop_duplicates(
        subset=["_canonical_league_code"], keep="first")
    deduped = deduped.sort_values("_orig_order", kind="stable").copy()
    deduped["_source_league_codes"] = deduped[
        "_canonical_league_code"].map(sources)
    known = deduped["_canonical_league_code"].isin(CANONICAL_LEAGUE_NAMES)
    deduped.loc[known, column] = deduped.loc[known, "_canonical_league_code"]
    if "league_name" in deduped.columns:
        deduped.loc[known, "league_name"] = deduped.loc[
            known, "_canonical_league_code"].map(CANONICAL_LEAGUE_NAMES)
    return deduped.drop(columns=["_is_alias_row", "_orig_order"])


def canonicalize_league_columns(df, code_column="league_code",
                                name_column="league_name"):
    """Salinan DataFrame dengan kode/nama liga kanonis (asal tidak diubah)."""
    if df is None:
        return df
    out = df.copy()
    if code_column in out.columns:
        out[code_column] = out[code_column].apply(
            lambda v: canonical_league_code(v, default=v))
    if name_column in out.columns:
        codes = out[code_column] if code_column in out.columns else [None] * len(out)
        out[name_column] = [
            canonical_league_name(code, name) or name
            for code, name in zip(codes, out[name_column])]
    return out


def league_search_terms(code=None, name=None) -> list:
    """Semua istilah pencarian satu liga: kanonis + alias + kode.

    Baris lama alias (90003 "I Liga") dan baris kanonis (229
    "Poland 1. Liga") harus sama-sama ketemu dicari dengan nama
    mana pun, tanpa mengubah data tersimpan. Istilah ternormalisasi
    (tanpa tanda baca) ikut disertakan agar "Poland 1 Liga" dan
    "Poland 1. Liga" sama-sama cocok.
    """
    terms = []

    def _add(term):
        text = str(term or "").strip()
        if text and text.lower() not in [t.lower() for t in terms]:
            terms.append(text)

    canonical = canonical_league_code(code)
    if canonical is None:
        canonical = _LEAGUE_NAME_ALIASES.get(_norm_name(name))
    _add(canonical_league_name(code, name))
    _add(name)
    if canonical in CANONICAL_LEAGUE_NAMES:
        _add(CANONICAL_LEAGUE_NAMES[canonical])
        for alias_name, target in _LEAGUE_NAME_ALIASES.items():
            if target == canonical:
                _add(alias_name)
        for equiv in equivalent_league_codes(canonical):
            _add(str(equiv))
    for term in list(terms):
        _add(_norm_name(term))
    return terms
