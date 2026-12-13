#!/usr/bin/env python3
"""One-command Termux launcher for Jumpvex Global Teacher v4.1 on Kaggle GPU T4 x2."""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import sys
import time
import urllib.request

NOTEBOOK_REL = "training/Jumpvex_Global_Teacher_v4_Kaggle.ipynb"
DEFAULT_SLUG = "jumpvex-global-teacher-v4"
DEFAULT_TITLE = "Jumpvex Global Teacher v4"
DEFAULT_DATASET = "jumpvex-global-mp4-v4"


def _auth_header(username: str, api_key: str) -> dict[str, str]:
    if api_key.startswith("KGAT_"):
        return {"Authorization": f"Bearer {api_key}"}
    tok = base64.b64encode(f"{username}:{api_key}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {tok}"}


def push_kernel(username: str, api_key: str, nb_text: str, slug: str, ds_slug: str, machine_shape: str = "Gpu") -> dict:
    payload = json.dumps({
        "slug": f"{username}/{slug}",
        "newTitle": DEFAULT_TITLE,
        "text": nb_text,
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": True,
        "enableGpu": True,
        "enableTpu": False,
        "enableInternet": True,
        "machineShape": machine_shape,
        "datasetDataSources": [ds_slug],
        "competitionDataSources": [],
        "kernelDataSources": [],
        "modelDataSources": [],
    }).encode("utf-8")
    hdr = _auth_header(username, api_key)
    hdr["Content-Type"] = "application/json"
    req = urllib.request.Request("https://www.kaggle.com/api/v1/kernels/push", data=payload, headers=hdr, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def get_status(username: str, api_key: str, slug: str) -> str:
    url = f"https://www.kaggle.com/api/v1/kernels/status?userName={username}&kernelSlug={slug}"
    req = urllib.request.Request(url, headers=_auth_header(username, api_key))
    with urllib.request.urlopen(req, timeout=20) as resp:
        obj = json.loads(resp.read().decode("utf-8", errors="replace"))
    return str(obj.get("status", "?")).lower()


def fetch_output_log(username: str, api_key: str, slug: str) -> str:
    url = f"https://www.kaggle.com/api/v1/kernels/output?userName={username}&kernelSlug={slug}"
    req = urllib.request.Request(url, headers=_auth_header(username, api_key))
    with urllib.request.urlopen(req, timeout=30) as resp:
        obj = json.loads(resp.read().decode("utf-8", errors="replace"))
    raw = str(obj.get("log", "") or "")
    try:
        items = json.loads(raw)
        if isinstance(items, list):
            parts = []
            for it in items:
                if isinstance(it, dict) and "data" in it:
                    parts.append(str(it["data"]))
            return "".join(parts)
    except Exception:
        pass
    return raw


def main() -> int:
    ap = argparse.ArgumentParser(description="Push & monitor Jumpvex Global Teacher v4.1 on Kaggle GPU T4 x2.")
    ap.add_argument("--slug", default=DEFAULT_SLUG)
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--no-watch", action="store_true", help="Exit immediately after pushing to background.")
    ap.add_argument("--ghost-timeout", type=int, default=10, help="Seconds before ghost-queue auto-repush.")
    args = ap.parse_args()

    cred_path = pathlib.Path.home() / ".kaggle" / "kaggle.json"
    if not cred_path.exists():
        print(f"ERROR: Missing {cred_path}", file=sys.stderr)
        return 1
    cred = json.loads(cred_path.read_text(encoding="utf-8"))
    username = str(cred["username"]).strip()
    api_key = str(cred["key"]).strip()

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    nb_path = repo_root / NOTEBOOK_REL
    if not nb_path.exists():
        print(f"ERROR: Missing {nb_path}", file=sys.stderr)
        return 1
    nb_text = nb_path.read_text(encoding="utf-8")
    ds_slug = args.dataset if "/" in args.dataset else f"{username}/{args.dataset}"

    shape = "Gpu"
    resp = push_kernel(username, api_key, nb_text, args.slug, ds_slug, machine_shape=shape)
    ver = resp.get("versionNumber") or resp.get("versionNumberNullable") or "?"
    print(f"Pushed {username}/{args.slug} v{ver} | dataset={ds_slug} | machineShape={shape}")
    print(f"URL: https://www.kaggle.com/code/{username}/{args.slug}")
    if args.no_watch:
        print("Running in Kaggle background (--no-watch). You can lock your phone now!")
        return 0

    t_push = time.time()
    repush_done = False
    while True:
        time.sleep(10)
        try:
            st = get_status(username, api_key, args.slug)
        except Exception as e:
            print(f"[poll warn] {e}", flush=True)
            continue
        elapsed = int(time.time() - t_push)
        print(f"[{elapsed:4d}s] status={st}", flush=True)
        if st == "queued" and elapsed >= args.ghost_timeout and not repush_done:
            repush_done = True
            print(f"[auto-heal] Still queued after {elapsed}s -> repushing with machineShape='Gpu'...", flush=True)
            push_kernel(username, api_key, nb_text, args.slug, ds_slug, machine_shape="Gpu")
        if any(k in st for k in ("complete", "error", "cancel")):
            print("\n=== KAGGLE OUTPUT LOG (CLEAN TAIL) ===")
            log_txt = fetch_output_log(username, api_key, args.slug)
            lines = [ln for ln in log_txt.splitlines() if ln.strip()]
            print("\n".join(lines[-80:]))
            return 0 if "complete" in st else 2


if __name__ == "__main__":
    raise SystemExit(main())
