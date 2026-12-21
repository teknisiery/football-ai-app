"""Alias kode liga lama -> kode kanonis Sofascore (registry Ery).

Satu liga satu kode kanonis. Kode sementara 90001-90068 (kecuali
90062/90064 skip permanen xG kosong) terlanjur tersimpan di
match/profil lama; data lama TIDAK ditulis ulang. Modul ini hanya
menyatukan pembacaan: filter, pencarian Tabel Excel,
evaluator/threshold per liga, parlay, dan dashboard Statistik Liga
memperlakukan alias dan kanonis sebagai liga yang sama (mis.
Poland I Liga 90003 = Poland 1. Liga 229; India I-League
90008 = 848; El Salvador Apertura 11537, Guatemala Apertura
11619, Georgia play-offs 90067 digabung ke 704; Spain
Primera Division RFEF Group 1 90068 = 17073).
Spain Primera Division RFEF Group 2 tidak punya kode Sofascore
khusus grup (17073 turnamen dua grup, khusus Group 1 di aplikasi),
jadi 90069 adalah kode kanonisnya sendiri: bukan alias, tidak
boleh digabung ke 17073.

Sumber: workspace/review/sample_collection_20261206/
league_code_registry.json (alias_of, audit kode Sofascore
2026-12-15). Alias jangan dipakai ulang untuk liga lain; liga
baru memakai kode kanonisnya.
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
    90008: 848,   # India I-League
    90009: 173,   # England National League
    90010: 24,   # England League One
    90011: 25,   # England League Two
    90012: 1900,   # India Indian Super League
    90013: 202,   # Poland Ekstraklasa
    90014: 808,   # Egypt Premier League
    90015: 38,   # Belgium Pro League
    90016: 215,   # Switzerland Super League
    90017: 98,   # Turkey 1. Lig
    90018: 1000,   # Malaysia Super League
    90019: 929,   # Jordan Premier League
    90020: 24040,   # Iraq Stars League
    90021: 846,   # Bahrain Premier League
    90022: 131,   # Netherlands Eerste Divisie
    90023: 720,   # Albania Superliga
    90024: 135,   # Austria 2. Liga
    90025: 736,   # Azerbaijan Birinci Dasta
    90026: 9,   # Belgium Challenger Pro League
    90027: 222,   # Bosnia and Herzegovina Premier Liga
    90028: 170,   # Croatia 1. HNL
    90029: 692,   # Cyprus 2. Division
    90030: 172,   # Czech Republic Chance Liga
    90031: 183,   # France Ligue 3
    90032: 185,   # Greece Super League
    90033: 727,   # Israel Liga Leumit
    90034: 630,   # Malta Challenge League
    90035: 200,   # Northern Ireland Premiership
    90036: 239,   # Portugal Liga Portugal 2
    90037: 152,   # Romania Superliga
    90038: 206,   # Scotland Championship
    90039: 207,   # Scotland League One
    90040: 209,   # Scotland League Two
    90041: 721,   # Serbia Prva Liga
    90042: 211,   # Slovakia Niké Liga
    90043: 216,   # Switzerland Challenge League
    90044: 254,   # Wales Premier League
    90045: 703,   # Argentina Primera B Nacional
    90046: 11537,   # El Salvador Primera Division
    90047: 11619,   # Guatemala Liga Nacional
    90048: 1892,   # Jamaica Premier League
    90049: 10533,   # Nicaragua Primera Division
    90050: 231,   # Venezuela Primera Division
    90051: 1191,   # Ghana Premier League
    90052: 937,   # Morocco Botola Pro
    90053: 742,   # Andorra Primera División
    90054: 2120,   # Saudi Arabia Division 1
    90055: 13331,   # Bangladesh Premier League
    90056: 947,   # Hong Kong Premier League
    90057: 2293,   # Japan J3-League
    90058: 10511,   # Thailand Thai League Two
    90059: 626,   # Vietnam V-League
    90060: 10741,   # Cambodia C-League
    90061: 9413,   # Kosovo Superliga
    90063: 594,   # New Zealand National League
    90065: 186,   # Greece Super League 2
    90066: 1032,   # Thailand Thai Premier League
    90067: 704,   # Georgia Crystalbet Erovnuli Liga
    90068: 17073,   # Spain Primera Division RFEF Group 1
}

CANONICAL_LEAGUE_NAMES = {
    247: 'Bulgaria Parva Liga',
    491: 'Germany 3. Liga',
    229: 'Poland 1. Liga',
    171: 'Cyprus 1. Division',
    187: 'Hungary NB I',
    266: "Israel Ligat ha'Al",
    629: 'Malta Premier League',
    848: 'India I-League',
    173: 'England National League',
    24: 'England League One',
    25: 'England League Two',
    1900: 'India Indian Super League',
    202: 'Poland Ekstraklasa',
    808: 'Egypt Premier League',
    38: 'Belgium Pro League',
    215: 'Switzerland Super League',
    98: 'Turkey 1. Lig',
    1000: 'Malaysia Super League',
    929: 'Jordan Premier League',
    24040: 'Iraq Stars League',
    846: 'Bahrain Premier League',
    131: 'Netherlands Eerste Divisie',
    720: 'Albania Superliga',
    135: 'Austria 2. Liga',
    736: 'Azerbaijan Birinci Dasta',
    9: 'Belgium Challenger Pro League',
    222: 'Bosnia and Herzegovina Premier Liga',
    170: 'Croatia 1. HNL',
    692: 'Cyprus 2. Division',
    172: 'Czech Republic Chance Liga',
    183: 'France Ligue 3',
    185: 'Greece Super League',
    727: 'Israel Liga Leumit',
    630: 'Malta Challenge League',
    200: 'Northern Ireland Premiership',
    239: 'Portugal Liga Portugal 2',
    152: 'Romania Superliga',
    206: 'Scotland Championship',
    207: 'Scotland League One',
    209: 'Scotland League Two',
    721: 'Serbia Prva Liga',
    211: 'Slovakia Niké Liga',
    216: 'Switzerland Challenge League',
    254: 'Wales Premier League',
    703: 'Argentina Primera B Nacional',
    11537: 'El Salvador Primera Division',
    11619: 'Guatemala Liga Nacional',
    1892: 'Jamaica Premier League',
    10533: 'Nicaragua Primera Division',
    231: 'Venezuela Primera Division',
    1191: 'Ghana Premier League',
    937: 'Morocco Botola Pro',
    742: 'Andorra Primera División',
    2120: 'Saudi Arabia Division 1',
    13331: 'Bangladesh Premier League',
    947: 'Hong Kong Premier League',
    2293: 'Japan J3-League',
    10511: 'Thailand Thai League Two',
    626: 'Vietnam V-League',
    10741: 'Cambodia C-League',
    9413: 'Kosovo Superliga',
    594: 'New Zealand National League',
    186: 'Greece Super League 2',
    1032: 'Thailand Thai Premier League',
    704: 'Georgia Crystalbet Erovnuli Liga',
    17073: 'Spain Primera Division RFEF Group 1',
    # Bukan kode Sofascore: kode kanonis sendiri Group 2 (lihat docstring).
    90069: 'Spain Primera Division RFEF Group 2',
}

# Nama lama di profil/match lama -> kode kanonis, untuk baris tanpa
# league_code yang bisa dibaca. Hanya nama yang tidak ambigu di
# registry; nama generik seperti "Premier League" sengaja TIDAK
# dipetakan dari nama saja.
_LEAGUE_NAME_ALIASES = {
    'parva liga': 247,
    'bulgaria parva liga': 247,
    '3 liga': 491,
    'germany 3 liga': 491,
    'i liga': 229,
    'poland i liga': 229,
    'poland 1 liga': 229,
    '1 division': 171,
    'cyprus 1 division': 171,
    'nb i': 187,
    'hungary nb i': 187,
    'ligat ha al': 266,
    'israel ligat ha al': 266,
    'malta premier league': 629,
    'india i league': 848,
    'england national league': 173,
    'england league one': 24,
    'england league two': 25,
    'india indian super league': 1900,
    'indian super league': 1900,
    'poland ekstraklasa': 202,
    'egypt premier league': 808,
    'belgium pro league': 38,
    'switzerland super league': 215,
    'turkey 1 lig': 98,
    'malaysia super league': 1000,
    'jordan premier league': 929,
    'iraq stars league': 24040,
    'bahrain premier league': 846,
    'netherlands eerste divisie': 131,
    'eerste divisie': 131,
    'albania superliga': 720,
    'austria 2 liga': 135,
    '2 liga': 135,
    'azerbaijan birinci dasta': 736,
    'birinci dasta': 736,
    'belgium challenger pro league': 9,
    'challenger pro league': 9,
    'bosnia and herzegovina premier liga': 222,
    'premier liga': 222,
    'croatia 1 hnl': 170,
    '1 hnl': 170,
    'cyprus 2 division': 692,
    '2 division': 692,
    'czech republic chance liga': 172,
    'chance liga': 172,
    'france ligue 3': 183,
    'ligue 3': 183,
    'greece super league': 185,
    'israel liga leumit': 727,
    'liga leumit': 727,
    'malta challenge league': 630,
    'northern ireland premiership': 200,
    'portugal liga portugal 2': 239,
    'liga portugal 2': 239,
    'romania superliga': 152,
    'scotland championship': 206,
    'scotland league one': 207,
    'league one': 207,
    'scotland league two': 209,
    'league two': 209,
    'serbia prva liga': 721,
    'prva liga': 721,
    'slovakia nike liga': 211,
    'nike liga': 211,
    'switzerland challenge league': 216,
    'wales premier league': 254,
    'argentina primera b nacional': 703,
    'primera b nacional': 703,
    'el salvador primera division': 11537,
    'guatemala liga nacional': 11619,
    'liga nacional': 11619,
    'jamaica premier league': 1892,
    'nicaragua primera division': 10533,
    'venezuela primera division': 231,
    'ghana premier league': 1191,
    'morocco botola pro': 937,
    'botola pro': 937,
    'andorra primera division': 742,
    'saudi arabia division 1': 2120,
    'division 1': 2120,
    'bangladesh premier league': 13331,
    'hong kong premier league': 947,
    'japan j3 league': 2293,
    'j3 league': 2293,
    'thailand thai league two': 10511,
    'thai league two': 10511,
    'vietnam v league': 626,
    'v league': 626,
    'cambodia c league': 10741,
    'c league': 10741,
    'kosovo superliga': 9413,
    'new zealand national league': 594,
    'national league': 594,
    'greece super league 2': 186,
    'super league 2': 186,
    'thailand thai premier league': 1032,
    'thai premier league': 1032,
    'georgia crystalbet erovnuli liga': 704,
    'play offs 1 2': 704,
    'spain primera division rfef group 1': 17073,
    'primera division rfef group 1': 17073,
    'primera federacion group 1': 17073,
    'spain primera division rfef group 2': 90069,
    'primera division rfef group 2': 90069,
    'primera federacion group 2': 90069,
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
