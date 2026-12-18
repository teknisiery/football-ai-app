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
    @abstractmethod
    def load_dataframe(self, resource: Resource) -> pd.DataFrame: ...
    @abstractmethod
    def save_dataframe(self, resource: Resource, df: pd.DataFrame): ...
    @abstractmethod
    def load_json(self, resource: Resource) -> dict: ...
    @abstractmethod
    def save_json(self, resource: Resource, data: dict): ...
    @abstractmethod
    def load_pickle(self, resource: Resource) -> Any: ...
    @abstractmethod
    def save_pickle(self, resource: Resource, obj: Any): ...
    @abstractmethod
    def exists(self, resource: Resource) -> bool: ...
    @abstractmethod
    def delete(self, resource: Resource): ...


class LocalStorageProvider(StorageProvider):
    def __init__(self, base_dir=BASE_DIR):
        self.base_dir = base_dir

    def _path(self, r):
        return self.base_dir / r.default_filename

    def load_dataframe(self, r):
        p = self._path(r)
        if not p.exists():
            if r.id in OPTIONAL_RESOURCES:
                return pd.DataFrame()
            raise FileNotFoundError(f"Resource {r.id} not found at {p}")
        return pd.read_csv(p, low_memory=False)

    def save_dataframe(self, r, df):
        df.to_csv(self._path(r), index=False)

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

    def exists(self, r):
        return self._path(r).exists()

    def delete(self, r):
        self._path(r).unlink(missing_ok=True)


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

    def _save_large_file(self, r, data):
        """Panggil _do_save_large_file dengan retry sederhana."""
        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                self._do_save_large_file(r, data)
                return
            except Exception as exc:
                if attempt == max_retries:
                    raise
                time.sleep(2 * attempt)

    def _do_save_large_file(self, r, data):
        """Simpan file besar menggunakan Git Data API (blob, tree, commit, ref)."""
        headers = self._headers()
        base_url = self._repo_base_url

        def _ensure_ok(resp, action):
            if resp.status_code not in (200, 201, 204):
                raise RuntimeError(
                    f"Git Data API error {resp.status_code} saat {action} "
                    f"untuk {r.default_filename}: {resp.text}"
                )

        # 1. Ambil SHA commit terakhir dari branch
        ref_url = f"{base_url}/git/refs/heads/{self.branch}"
        resp = requests.get(ref_url, headers=headers, timeout=GITHUB_REQUEST_TIMEOUT)
        _ensure_ok(resp, "GET ref")
        base_commit_sha = resp.json()["object"]["sha"]

        # 2. Ambil tree SHA dari commit terakhir
        commit_url = f"{base_url}/git/commits/{base_commit_sha}"
        resp = requests.get(commit_url, headers=headers, timeout=GITHUB_REQUEST_TIMEOUT)
        _ensure_ok(resp, "GET commit")
        base_tree_sha = resp.json()["tree"]["sha"]

        # 3. Buat blob baru
        blob_payload = {
            "content": base64.b64encode(data).decode(),
            "encoding": "base64",
        }
        resp = requests.post(f"{base_url}/git/blobs", headers=headers, json=blob_payload, timeout=GITHUB_REQUEST_TIMEOUT)
        _ensure_ok(resp, "POST blob")
        blob_sha = resp.json()["sha"]

        # 4. Buat tree baru
        tree_payload = {
            "base_tree": base_tree_sha,
            "tree": [
                {
                    "path": r.default_filename,
                    "mode": "100644",
                    "type": "blob",
                    "sha": blob_sha,
                }
            ],
        }
        resp = requests.post(f"{base_url}/git/trees", headers=headers, json=tree_payload, timeout=GITHUB_REQUEST_TIMEOUT)
        _ensure_ok(resp, "POST tree")
        new_tree_sha = resp.json()["sha"]

        # 5. Buat commit baru
        commit_payload = {
            "message": f"Update {r.id} via Git Data API",
            "tree": new_tree_sha,
            "parents": [base_commit_sha],
        }
        resp = requests.post(f"{base_url}/git/commits", headers=headers, json=commit_payload, timeout=GITHUB_REQUEST_TIMEOUT)
        _ensure_ok(resp, "POST commit")
        new_commit_sha = resp.json()["sha"]

        # 6. Update referensi branch
        ref_update_payload = {"sha": new_commit_sha, "force": False}
        resp = requests.patch(ref_url, headers=headers, json=ref_update_payload, timeout=GITHUB_REQUEST_TIMEOUT)
        _ensure_ok(resp, "PATCH ref")

    def load_dataframe(self, r):
        """Load CSV data from GitHub, with raw fallback for large files.

        Perbaikan tab OU "Belum ada data" (2026-12-14): kegagalan fetch
        sesaat (timeout/5xx) di-retry sekali, dan hasil kosong TIDAK
        di-cache — sebelumnya DataFrame kosong dari 404 sesaat menempel
        60 detik di cache sehingga tab OU kosong padahal Settlement
        mencatat ratusan taruhan.
        """
        cached, hit = self._cache_get("df", r.id)
        if hit:
            # Kembalikan salinan supaya mutasi oleh pemanggil tidak merusak cache.
            return cached.copy()
        url = f"{self.api}/{r.default_filename}?ref={self.branch}"
        last_exc = None
        for attempt in range(2):
            try:
                resp = requests.get(
                    url, headers=self._headers(),
                    timeout=GITHUB_REQUEST_TIMEOUT)
                if resp.status_code >= 500 and attempt == 0:
                    continue
                break
            except requests.RequestException as exc:
                last_exc = exc
                if attempt == 1:
                    raise
        else:  # pragma: no cover - loop selalu break/raise
            raise last_exc
        if resp.status_code == 404:
            if r.id in OPTIONAL_RESOURCES:
                return pd.DataFrame()
            raise FileNotFoundError(f"Resource {r.id} not found in GitHub")
        resp.raise_for_status()
        metadata = resp.json()
        content_b64 = metadata.get("content") or ""
        if content_b64.strip():
            content = base64.b64decode(content_b64)
            result = pd.read_csv(BytesIO(content), low_memory=False) if content.strip() else pd.DataFrame()
        else:
            # Raw fallback untuk file besar
            content = self._get_raw_content(r)
            result = pd.read_csv(BytesIO(content), low_memory=False) if content.strip() else pd.DataFrame()
        if not result.empty:
            self._cache_put("df", r.id, result.copy())
        return result

    def save_dataframe(self, r, df):
        self._invalidate_read_cache(r.id)
        data = df.to_csv(index=False).encode()
        if len(data) > self.LARGE_FILE_THRESHOLD:
            try:
                self._save_large_file(r, data)
            except Exception as exc:
                raise RuntimeError(
                    f"Gagal menyimpan file besar {r.default_filename}: {exc}"
                )
        else:
            self._crud("put", r, data)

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

    def exists(self, r):
        cached, hit = self._cache_get("exists", r.id)
        if hit:
            return cached
        url = f"{self.api}/{r.default_filename}?ref={self.branch}"
        result = requests.get(url, headers=self._headers(), timeout=GITHUB_REQUEST_TIMEOUT).status_code == 200
        self._cache_put("exists", r.id, result)
        return result

    def delete(self, r):
        self._invalidate_read_cache(r.id)
        sha = self._get_sha(r)
        if sha:
            requests.delete(
                f"{self.api}/{r.default_filename}",
                headers=self._headers(),
                json={"message": "delete", "sha": sha, "branch": self.branch},
                timeout=GITHUB_REQUEST_TIMEOUT,
            )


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