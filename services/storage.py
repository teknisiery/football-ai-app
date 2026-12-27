# services/storage.py
"""
Penyimpanan dan manajemen database untuk Football AI V2.
Mendukung penyimpanan lokal (filesystem) dan remote (GitHub API).
"""
import pandas as pd
import json
import os
import base64
import copy
import requests
import joblib
import time
import hashlib
from io import BytesIO
from abc import ABC, abstractmethod
from typing import Any
from dataclasses import dataclass
from pathlib import Path

# P0-5: batas waktu tiap panggilan GitHub API (detik). Sebelumnya tidak ada
# timeout sama sekali, sehingga satu request yang hang menggantung aplikasi
# selamanya. 30 detik cukup untuk file besar sekalipun di koneksi normal.
GITHUB_REQUEST_TIMEOUT = 30

from config import BASE_DIR
from services.resource_registry import Resource, ResourceRegistry, OPTIONAL_RESOURCES


@dataclass(frozen=True)
class DataFrameReadResult:
    """Hasil pembacaan DataFrame dengan status eksplisit agar error tidak dianggap data kosong."""
    status: str
    data: pd.DataFrame
    error: str | None = None


class StorageProvider(ABC):
    # Git Data API menolak payload JSON sekitar 40 MiB (422). CSV 41,9 MB
    # menjadi base64 55,9 MB, jadi dataframe besar dipecah menjadi part
    # CSV <=12 MB + manifest. Manifest adalah sumber kebenaran; file
    # legacy <nama>.csv tidak disentuh sesudah shard pertama (snapshot
    # kompatibilitas beku, bukan data terbaru).
    SHARD_THRESHOLD_BYTES = 8_000_000
    SHARD_MAX_PART_BYTES = 12_000_000
    SHARD_ROWS_PER_PART = 250

    @abstractmethod
    def _read_named(self, filename) -> bytes | None: ...
    @abstractmethod
    def _write_many(self, files: dict, deletes=()): ...
    @abstractmethod
    def _exists_named(self, filename) -> bool: ...
    @abstractmethod
    def load_json(self, resource: Resource) -> dict: ...
    @abstractmethod
    def save_json(self, resource: Resource, data: dict): ...
    @abstractmethod
    def load_pickle(self, resource: Resource) -> Any: ...
    @abstractmethod
    def save_pickle(self, resource: Resource, obj: Any): ...

    @staticmethod
    def _manifest_name(r):
        stem = r.default_filename[:-4] if r.default_filename.endswith(".csv") else r.default_filename
        return f"{stem}.parts.json"

    @staticmethod
    def _part_name(r, index):
        stem = r.default_filename[:-4] if r.default_filename.endswith(".csv") else r.default_filename
        return f"{stem}.part{index:03d}.csv"

    def _read_manifest(self, r):
        raw = self._read_named(self._manifest_name(r))
        if raw is None:
            return None
        manifest = json.loads(raw.decode())
        if manifest.get("version") != 1 or not isinstance(manifest.get("parts"), list):
            raise RuntimeError(f"Manifest shard {r.default_filename} tidak valid")
        return manifest

    def load_dataframe(self, r):
        manifest = self._read_manifest(r)
        if manifest is None:
            raw = self._read_named(r.default_filename)
            if raw is None:
                if r.id in OPTIONAL_RESOURCES:
                    return pd.DataFrame()
                raise FileNotFoundError(f"Resource {r.id} not found")
            return pd.read_csv(BytesIO(raw), low_memory=False) if raw.strip() else pd.DataFrame()
        frames = []
        for part in manifest["parts"]:
            raw = self._read_named(part["file"])
            if raw is None:
                raise RuntimeError(f"Part shard hilang: {part['file']}")
            if hashlib.sha256(raw).hexdigest() != part.get("sha256"):
                raise RuntimeError(f"Checksum part shard tidak cocok: {part['file']}")
            frame = pd.read_csv(BytesIO(raw), low_memory=False)
            if len(frame) != part.get("rows"):
                raise RuntimeError(f"Jumlah baris part shard tidak cocok: {part['file']}")
            frames.append(frame)
        result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if len(result) != manifest.get("rows"):
            raise RuntimeError(f"Jumlah baris manifest shard tidak cocok: {r.default_filename}")
        return result

    def _shard_frames(self, df):
        if df.empty:
            return [(df, df.to_csv(index=False).encode())]
        slices = [df.iloc[i:i + self.SHARD_ROWS_PER_PART]
                  for i in range(0, len(df), self.SHARD_ROWS_PER_PART)]
        out = []
        while slices:
            frame = slices.pop(0)
            data = frame.to_csv(index=False).encode()
            if len(data) > self.SHARD_MAX_PART_BYTES and len(frame) > 1:
                mid = len(frame) // 2
                slices = [frame.iloc[:mid], frame.iloc[mid:]] + slices
            else:
                out.append((frame, data))
        return out

    def save_dataframe(self, r, df):
        data = df.to_csv(index=False).encode()
        old_manifest = self._read_manifest(r)
        if old_manifest is None and len(data) <= self.SHARD_THRESHOLD_BYTES:
            self._write_many({r.default_filename: data})
            return
        files, parts = {}, []
        for index, (frame, part_data) in enumerate(self._shard_frames(df), 1):
            name = self._part_name(r, index)
            digest = hashlib.sha256(part_data).hexdigest()
            parts.append({"file": name, "rows": int(len(frame)),
                          "bytes": len(part_data), "sha256": digest})
            files[name] = part_data
        manifest = {"version": 1, "resource": r.id,
                    "legacy_file": r.default_filename,
                    "rows": int(len(df)), "columns": [str(c) for c in df.columns],
                    "parts": parts}
        # Hanya part berubah yang diunggah; manifest selalu terakhir
        # dalam commit yang sama (GitHub) / ditulis terakhir (lokal).
        old_hashes = {p["file"]: p.get("sha256")
                      for p in (old_manifest or {}).get("parts", [])}
        changed = {name: blob for name, blob in files.items()
                   if old_hashes.get(name) != hashlib.sha256(blob).hexdigest()}
        changed[self._manifest_name(r)] = json.dumps(
            manifest, ensure_ascii=False, indent=2).encode()
        deletes = [name for name in old_hashes if name not in files]
        self._write_many(changed, deletes)

    def exists(self, r):
        return (self._exists_named(self._manifest_name(r))
                or self._exists_named(r.default_filename))

    def delete(self, r):
        manifest = self._read_manifest(r)
        names = [p["file"] for p in (manifest or {}).get("parts", [])]
        names += [self._manifest_name(r), r.default_filename]
        self._write_many({}, [n for n in names if self._exists_named(n)])


class LocalStorageProvider(StorageProvider):
    def __init__(self, base_dir=BASE_DIR):
        self.base_dir = Path(base_dir)

    def _path(self, r):
        return self.base_dir / r.default_filename

    def _named_path(self, filename):
        if Path(filename).name != filename:
            raise ValueError(f"Nama file tidak valid: {filename}")
        return self.base_dir / filename

    def _read_named(self, filename):
        path = self._named_path(filename)
        return path.read_bytes() if path.exists() else None

    def _write_many(self, files, deletes=()):
        # Manifest ditulis terakhir agar pembaca tidak melihat manifest
        # baru sebelum part-nya lengkap di disk.
        names = sorted(files, key=lambda n: n.endswith(".parts.json"))
        for name in names:
            path = self._named_path(name)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(files[name])
            tmp.replace(path)
        for name in deletes:
            self._named_path(name).unlink(missing_ok=True)

    def _exists_named(self, filename):
        return self._named_path(filename).exists()

    def load_json(self, r):
        p = self._path(r)
        if not p.exists():
            if r.id in OPTIONAL_RESOURCES:
                return {}
            raise FileNotFoundError(f"Resource {r.id} not found at {p}")
        with open(p) as f:
            return json.load(f)

    def save_json(self, r, d):
        with open(self._path(r), 'w') as f:
            json.dump(d, f, indent=2)

    def load_pickle(self, r):
        return joblib.load(self._path(r))

    def save_pickle(self, r, o):
        joblib.dump(o, self._path(r))

    def load_raw(self, r) -> bytes:
        return self._path(r).read_bytes()

    def save_raw(self, r, data: bytes):
        self._path(r).write_bytes(bytes(data))


class GitHubStorageProvider(StorageProvider):
    LARGE_FILE_THRESHOLD = 1_000_000  # 1 MB
    # P0-5: TTL cache baca (detik). Tanpa ini, setiap rerun Streamlit memanggil
    # GitHub ~8+ kali untuk resource yang sama (threshold, profil liga, pending,
    # dataset, ...). TTL pendek + invalidasi saat tulis menjaga data tetap segar.
    # load_pickle sengaja TIDAK di-cache di sini: model sudah di-cache sebagai
    # st.cache_resource di app.py (get_predictor).
    _READ_CACHE_TTL = 60

    def __init__(self, owner, repo, branch, token):
        self.owner = owner
        self.repo = repo
        self.api = f"https://api.github.com/repos/{owner}/{repo}/contents"
        self.branch = branch
        self.token = token
        # (kind, resource_id) -> (timestamp, value). kind: 'df' | 'json' | 'exists'.
        self._read_cache = {}

    def _cache_get(self, kind, resource_id):
        entry = self._read_cache.get((kind, resource_id))
        if entry is None:
            return None, False
        ts, value = entry
        if time.time() - ts > self._READ_CACHE_TTL:
            del self._read_cache[(kind, resource_id)]
            return None, False
        return value, True

    def _cache_put(self, kind, resource_id, value):
        self._read_cache[(kind, resource_id)] = (time.time(), value)

    def _invalidate_read_cache(self, resource_id=None):
        """Hapus cache baca. Dipanggil di awal setiap tulis/hapus supaya data
        yang dibaca setelahnya selalu segar, walau tulisnya gagal."""
        if resource_id is None:
            self._read_cache.clear()
            return
        for key in [k for k in self._read_cache if k[1] == resource_id]:
            del self._read_cache[key]

    def _headers(self):
        return {
            "Authorization": f"token {self.token}",
            "Accept": "application/vnd.github.v3+json",
        }

    @property
    def _repo_base_url(self):
        # https://api.github.com/repos/{owner}/{repo}
        return self.api.rsplit("/contents", 1)[0]

    def _get_sha(self, r):
        url = f"{self.api}/{r.default_filename}?ref={self.branch}"
        resp = requests.get(url, headers=self._headers(), timeout=GITHUB_REQUEST_TIMEOUT)
        return resp.json().get("sha") if resp.status_code == 200 else None

    def _crud(self, method, r, data=None):
        url = f"{self.api}/{r.default_filename}"
        sha = self._get_sha(r)
        payload = {"message": f"Update {r.id}", "branch": self.branch}
        if sha:
            payload["sha"] = sha
        if method == "put" and data:
            payload["content"] = base64.b64encode(data).decode()
        resp = requests.request(method, url, headers=self._headers(), json=payload, timeout=GITHUB_REQUEST_TIMEOUT)
        if resp.status_code == 409:
            sha = self._get_sha(r)
            if sha:
                payload["sha"] = sha
                resp = requests.request(method, url, headers=self._headers(), json=payload, timeout=GITHUB_REQUEST_TIMEOUT)
                resp.raise_for_status()
            else:
                raise RuntimeError("Conflict: file tidak ditemukan setelah konflik")
        else:
            resp.raise_for_status()

    def _get_raw_content(self, r) -> bytes:
        """Ambil konten raw file dari repository private menggunakan Contents API.

        Menggunakan Accept: application/vnd.github.raw+json agar GitHub
        mengembalikan isi file mentah, bukan metadata base64.
        """
        url = f"{self.api}/{r.default_filename}?ref={self.branch}"
        headers = {
            **self._headers(),
            "Accept": "application/vnd.github.raw+json",
        }
        resp = requests.get(url, headers=headers, timeout=GITHUB_REQUEST_TIMEOUT)
        if resp.status_code != 200:
            raise RuntimeError(
                f"Gagal mengambil raw file {r.default_filename}: "
                f"HTTP {resp.status_code} - {resp.text[:300]}"
            )
        return resp.content

    def _read_named(self, filename):
        url = f"{self.api}/{filename}?ref={self.branch}"
        headers = {**self._headers(), "Accept": "application/vnd.github.raw+json"}
        last_exc = None
        for attempt in range(2):
            try:
                resp = requests.get(url, headers=headers,
                                    timeout=GITHUB_REQUEST_TIMEOUT)
                if resp.status_code >= 500 and attempt == 0:
                    continue
                break
            except requests.RequestException as exc:
                last_exc = exc
                if attempt == 1:
                    raise
        else:  # pragma: no cover
            raise last_exc
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            raise RuntimeError(
                f"Gagal mengambil {filename}: HTTP {resp.status_code} - {resp.text[:300]}")
        return resp.content

    def _exists_named(self, filename):
        url = f"{self.api}/{filename}?ref={self.branch}"
        return requests.get(url, headers=self._headers(),
                            timeout=GITHUB_REQUEST_TIMEOUT).status_code == 200

    def _write_many(self, files, deletes=()):
        self._invalidate_read_cache()
        if not files and not deletes:
            return
        # File kecil tunggal tetap lewat Contents API seperti sebelumnya.
        if len(files) == 1 and not deletes:
            (name, data), = files.items()
            if len(data) <= self.LARGE_FILE_THRESHOLD:
                resource = Resource(name, "dataframe", "csv", name)
                self._crud("put", resource, data)
                return
        last_exc = None
        for attempt in range(1, 4):
            try:
                self._do_write_many(files, deletes)
                return
            except Exception as exc:
                last_exc = exc
                if attempt == 3:
                    raise
                time.sleep(2 * attempt)
        raise last_exc  # pragma: no cover

    def _do_write_many(self, files, deletes=()):
        """Tulis banyak file dalam satu commit Git Data API (atomik)."""
        headers = self._headers()
        base_url = self._repo_base_url

        def _ensure_ok(resp, action):
            if resp.status_code not in (200, 201, 204):
                raise RuntimeError(
                    f"Git Data API error {resp.status_code} saat {action}: {resp.text}")

        ref_url = f"{base_url}/git/refs/heads/{self.branch}"
        resp = requests.get(ref_url, headers=headers, timeout=GITHUB_REQUEST_TIMEOUT)
        _ensure_ok(resp, "GET ref")
        base_commit_sha = resp.json()["object"]["sha"]
        resp = requests.get(f"{base_url}/git/commits/{base_commit_sha}",
                            headers=headers, timeout=GITHUB_REQUEST_TIMEOUT)
        _ensure_ok(resp, "GET commit")
        base_tree_sha = resp.json()["tree"]["sha"]

        tree_entries = []
        for name, data in files.items():
            if len(data) > 20_000_000:
                raise RuntimeError(
                    f"File {name} {len(data)} byte melewati batas aman blob API")
            resp = requests.post(
                f"{base_url}/git/blobs", headers=headers,
                json={"content": base64.b64encode(data).decode(),
                      "encoding": "base64"},
                timeout=GITHUB_REQUEST_TIMEOUT)
            _ensure_ok(resp, f"POST blob {name}")
            tree_entries.append({"path": name, "mode": "100644",
                                 "type": "blob", "sha": resp.json()["sha"]})
        for name in deletes:
            tree_entries.append({"path": name, "mode": "100644",
                                 "type": "blob", "sha": None})
        resp = requests.post(
            f"{base_url}/git/trees", headers=headers,
            json={"base_tree": base_tree_sha, "tree": tree_entries},
            timeout=GITHUB_REQUEST_TIMEOUT)
        _ensure_ok(resp, "POST tree")
        resp = requests.post(
            f"{base_url}/git/commits", headers=headers,
            json={"message": "Update storage shards via Git Data API",
                  "tree": resp.json()["sha"], "parents": [base_commit_sha]},
            timeout=GITHUB_REQUEST_TIMEOUT)
        _ensure_ok(resp, "POST commit")
        resp = requests.patch(
            ref_url, headers=headers,
            json={"sha": resp.json()["sha"], "force": False},
            timeout=GITHUB_REQUEST_TIMEOUT)
        _ensure_ok(resp, "PATCH ref")

    def _save_large_file(self, r, data):
        self._write_many({r.default_filename: data})

    def load_dataframe(self, r):
        cached, hit = self._cache_get("df", r.id)
        if hit:
            return cached.copy()
        result = super().load_dataframe(r)
        if not result.empty:
            self._cache_put("df", r.id, result.copy())
        return result

    def save_dataframe(self, r, df):
        self._invalidate_read_cache(r.id)
        super().save_dataframe(r, df)

    def load_json(self, r):
        cached, hit = self._cache_get("json", r.id)
        if hit:
            return copy.deepcopy(cached)
        url = f"{self.api}/{r.default_filename}?ref={self.branch}"
        resp = requests.get(url, headers=self._headers(), timeout=GITHUB_REQUEST_TIMEOUT)
        if resp.status_code == 404:
            if r.id in OPTIONAL_RESOURCES:
                result = {}
            else:
                raise FileNotFoundError(f"Resource {r.id} not found in GitHub")
        else:
            resp.raise_for_status()
            metadata = resp.json()
            content_b64 = metadata.get("content") or ""
            if content_b64.strip():
                result = json.loads(base64.b64decode(content_b64))
            else:
                # Raw fallback untuk file besar
                content = self._get_raw_content(r)
                result = json.loads(content)
        self._cache_put("json", r.id, copy.deepcopy(result))
        return result

    def save_json(self, r, d):
        self._invalidate_read_cache(r.id)
        data = json.dumps(d, indent=2).encode()
        if len(data) > self.LARGE_FILE_THRESHOLD:
            try:
                self._save_large_file(r, data)
            except Exception as exc:
                raise RuntimeError(
                    f"Gagal menyimpan file besar {r.default_filename}: {exc}"
                )
        else:
            self._crud("put", r, data)

    def load_pickle(self, r):
        url = f"{self.api}/{r.default_filename}?ref={self.branch}"
        resp = requests.get(url, headers=self._headers(), timeout=GITHUB_REQUEST_TIMEOUT)
        if resp.status_code == 404:
            raise FileNotFoundError
        resp.raise_for_status()

        metadata = resp.json()
        content_b64 = metadata.get("content") or ""
        if content_b64.strip():
            return joblib.load(BytesIO(base64.b64decode(content_b64)))

        # Raw fallback untuk file besar
        content = self._get_raw_content(r)
        return joblib.load(BytesIO(content))

    def save_pickle(self, r, o):
        self._invalidate_read_cache(r.id)
        buf = BytesIO()
        joblib.dump(o, buf)
        data = buf.getvalue()
        if len(data) > self.LARGE_FILE_THRESHOLD:
            try:
                self._save_large_file(r, data)
            except Exception as exc:
                raise RuntimeError(
                    f"Gagal menyimpan file besar {r.default_filename}: {exc}"
                )
        else:
            self._crud("put", r, data)

    def load_raw(self, r) -> bytes:
        return self._get_raw_content(r)

    def save_raw(self, r, data: bytes):
        self._invalidate_read_cache(r.id)
        data = bytes(data)
        if len(data) > self.LARGE_FILE_THRESHOLD:
            try:
                self._save_large_file(r, data)
            except Exception as exc:
                raise RuntimeError(
                    f"Gagal menyimpan file besar {r.default_filename}: {exc}")
        else:
            self._crud("put", r, data)

class DatabaseManager:
    def __init__(self, storage):
        self.storage = storage

    def safe_load_dataframe(self, resource: Resource) -> DataFrameReadResult:
        """Bedakan resource hilang, benar-benar kosong, berhasil dibaca, dan error."""
        try:
            data = self.storage.load_dataframe(resource)
        except FileNotFoundError as exc:
            return DataFrameReadResult("MISSING", pd.DataFrame(), str(exc))
        except Exception as exc:
            return DataFrameReadResult("ERROR", pd.DataFrame(), str(exc))

        if data is None or data.empty:
            return DataFrameReadResult("EMPTY", pd.DataFrame() if data is None else data, None)
        return DataFrameReadResult("OK", data, None)

    def load_history(self):
        return self.storage.load_dataframe(ResourceRegistry.HISTORY)

    def save_history(self, df):
        self.storage.save_dataframe(ResourceRegistry.HISTORY, df)

    def load_dataset(self):
        return self.storage.load_dataframe(ResourceRegistry.DATASET)

    def save_dataset(self, df):
        self.storage.save_dataframe(ResourceRegistry.DATASET, df)

    def load_dataset_with_goal(self):
        return self.storage.load_dataframe(ResourceRegistry.DATASET_WITH_GOAL)

    def save_dataset_with_goal(self, df):
        self.storage.save_dataframe(ResourceRegistry.DATASET_WITH_GOAL, df)

    def load_pending(self):
        return self.storage.load_dataframe(ResourceRegistry.PENDING)

    def save_pending(self, df):
        self.storage.save_dataframe(ResourceRegistry.PENDING, df)

    def load_model(self):
        return self.storage.load_pickle(ResourceRegistry.MODEL)

    def save_model(self, b):
        self.storage.save_pickle(ResourceRegistry.MODEL, b)

    def load_threshold(self):
        return self.storage.load_json(ResourceRegistry.THRESHOLD) if self.storage.exists(ResourceRegistry.THRESHOLD) else {}

    def save_threshold(self, d):
        self.storage.save_json(ResourceRegistry.THRESHOLD, d)

    def load_league_profile(self):
        return self.storage.load_dataframe(ResourceRegistry.LEAGUE_PROFILE) if self.storage.exists(ResourceRegistry.LEAGUE_PROFILE) else pd.DataFrame()

    def save_league_profile(self, df):
        self.storage.save_dataframe(ResourceRegistry.LEAGUE_PROFILE, df)

    def is_model_ready(self):
        return self.storage.exists(ResourceRegistry.MODEL)