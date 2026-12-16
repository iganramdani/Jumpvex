#!/usr/bin/env python3
"""Pure-Python stdlib uploader for Jumpvex Stage 2 Symmetric Cache -> Kaggle Dataset.

Uploads `jumpvex_sym108_raft_dino_cache.zip` from Termux Downloads (or an explicit path)
to permanent private Kaggle Dataset `<username>/jumpvex-global-sym108-cache` using only
Python stdlib `urllib.request` (zero `pip install kaggle` required on Termux aarch64).
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import sys
import urllib.error
import urllib.request

DATASET_SLUG = "jumpvex-global-sym108-cache"
DATASET_TITLE = "Jumpvex Global Sym108 Cache"


def _auth_header(username: str, api_key: str) -> dict[str, str]:
    if api_key.startswith("KGAT_"):
        return {"Authorization": f"Bearer {api_key}"}
    tok = base64.b64encode(f"{username}:{api_key}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {tok}"}


def _response_has_error(obj: dict) -> bool:
    if not isinstance(obj, dict):
        return True
    status = str(obj.get("status") or "").strip().lower()
    if status in ("error", "failed"):
        return True
    if bool(obj.get("hasError")) or bool(obj.get("hasErrorNullable")):
        return True
    if str(obj.get("error") or obj.get("errorNullable") or "").strip():
        return True
    return False


def _api_json(url: str, headers: dict[str, str], body: dict | None = None, method: str = "POST") -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdr = dict(headers)
    if data is not None:
        hdr["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdr, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            txt = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(txt) if txt.strip() else {})
    except urllib.error.HTTPError as e:
        txt = e.read().decode("utf-8", errors="replace")
        try:
            obj = json.loads(txt)
        except Exception:
            obj = {"raw": txt}
        return e.code, obj


def upload_blob(username: str, api_key: str, file_path: pathlib.Path) -> str:
    """Two-step Kaggle GCS blob upload returning the upload token."""
    size = int(file_path.stat().st_size)
    mtime = int(file_path.stat().st_mtime)
    hdr = _auth_header(username, api_key)

    # Step 1: Request signed GCS upload URL & token via POST /api/v1/blobs/upload
    init_url = "https://www.kaggle.com/api/v1/blobs/upload"
    init_body = {
        "type": "DATASET",
        "name": file_path.name,
        "contentLength": size,
        "lastModifiedEpochSeconds": mtime,
    }
    code, init_obj = _api_json(init_url, hdr, init_body, method="POST")
    if code not in (200, 201) or _response_has_error(init_obj):
        raise RuntimeError(f"Kaggle blob init failed ({code}): {init_obj}")

    token = init_obj.get("token")
    create_url = init_obj.get("createUrl") or init_obj.get("create_url")
    if not token or not create_url:
        raise RuntimeError(f"Unexpected Kaggle blob init response: {init_obj}")

    # Step 2: Stream-upload zip file directly to signed GCS URL without loading full file into RAM
    with file_path.open("rb") as fh:
        put_req = urllib.request.Request(
            create_url,
            data=fh,
            headers={"Content-Type": "application/octet-stream", "Content-Length": str(size)},
            method="PUT",
        )
        with urllib.request.urlopen(put_req, timeout=300) as resp:
            if resp.status not in (200, 201):
                raise RuntimeError(f"GCS PUT failed with HTTP {resp.status}")
    return str(token)


def find_zip(explicit: pathlib.Path | None) -> pathlib.Path | None:
    if explicit and explicit.exists():
        return explicit
    dl_dir = pathlib.Path.home() / "storage" / "downloads"
    if dl_dir.exists():
        cands = sorted(dl_dir.glob("*sym108*cache*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
        if cands:
            return cands[0]
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Upload Stage 2 symmetric cache zip to Kaggle Dataset.")
    ap.add_argument("--zip", type=pathlib.Path, default=None, help="Path to jumpvex_sym108_raft_dino_cache.zip")
    ap.add_argument("--slug", type=str, default=DATASET_SLUG)
    ap.add_argument("--title", type=str, default=DATASET_TITLE)
    args = ap.parse_args()

    cred_path = pathlib.Path.home() / ".kaggle" / "kaggle.json"
    if not cred_path.exists():
        print(f"ERROR: Missing {cred_path}", file=sys.stderr)
        return 1
    cred = json.loads(cred_path.read_text(encoding="utf-8"))
    username = str(cred["username"]).strip()
    api_key = str(cred["key"]).strip()

    zip_path = find_zip(args.zip)
    if zip_path is None:
        print("ERROR: Could not find *sym108*cache*.zip in ~/storage/downloads (pass --zip <path>)", file=sys.stderr)
        return 1

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"Uploading {zip_path.name} ({size_mb:.2f} MB) -> {username}/{args.slug} ...", flush=True)
    token = upload_blob(username, api_key, zip_path)
    print("Blob upload complete. Registering Kaggle dataset...", flush=True)

    hdr = _auth_header(username, api_key)
    files_spec = [{"token": token, "description": "Symmetric BP-RAFT 4ch + DINOv2-Small FP16 cache (108 videos)"}]

    # Try creating new dataset first; if it already exists, push a new version.
    new_payload = {
        "title": args.title,
        "slug": args.slug,
        "ownerSlug": username,
        "licenseName": "CC0-1.0",
        "isPrivate": True,
        "convertToCsv": False,
        "files": files_spec,
    }
    code, resp = _api_json("https://www.kaggle.com/api/v1/datasets/create/new", hdr, new_payload, method="POST")
    if code in (200, 201) and not _response_has_error(resp):
        print(f"CREATED Kaggle dataset: https://www.kaggle.com/datasets/{username}/{args.slug}", flush=True)
        return 0

    ver_payload = {
        "versionNotes": "Update Stage 2 Symmetric BP-RAFT + DINOv2-Small cache",
        "convertToCsv": False,
        "deleteOldVersions": False,
        "files": files_spec,
    }
    code2, resp2 = _api_json(
        f"https://www.kaggle.com/api/v1/datasets/create/version/{username}/{args.slug}",
        hdr,
        ver_payload,
        method="POST",
    )
    if code2 in (200, 201) and not _response_has_error(resp2):
        print(f"UPDATED Kaggle dataset version: https://www.kaggle.com/datasets/{username}/{args.slug}", flush=True)
        return 0

    print(f"ERROR: Dataset create failed ({code}: {resp}) | version update failed ({code2}: {resp2})", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
