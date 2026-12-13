#!/usr/bin/env python3
"""Dual-Slot Termux launcher for Jumpvex Global Teacher v5 (Slot A: Murni vs Slot B: Brutal).

Pushes BOTH slots simultaneously to Kaggle GPU T4 x2 with:
  - datasetDataSources=['<username>/jumpvex-global-mp4-v4']
  - kernelDataSources=['<username>/jumpvex-global-teacher-v4'] (instant 61/61 YOLO11x-Pose cache!)
  - 10s ghost-queue auto-heal per slot
  - Clean side-by-side scoreboard output on completion.
"""

from __future__ import annotations

import base64
import json
import pathlib
import sys
import time
import urllib.request

NOTEBOOK_REL = "training/Jumpvex_Global_Teacher_v5_Kaggle.ipynb"
DATASET_NAME = "jumpvex-global-mp4-v4"
CACHE_KERNEL = "jumpvex-global-teacher-v4"


def _auth_header(username: str, api_key: str) -> dict[str, str]:
    if api_key.startswith("KGAT_"):
        return {"Authorization": f"Bearer {api_key}"}
    tok = base64.b64encode(f"{username}:{api_key}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {tok}"}


def push_slot(username: str, api_key: str, nb_text: str, slug: str, title: str) -> dict:
    payload = json.dumps({
        "slug": f"{username}/{slug}",
        "newTitle": title,
        "text": nb_text,
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": True,
        "enableGpu": True,
        "enableTpu": False,
        "enableInternet": True,
        "machineShape": "Gpu",
        "datasetDataSources": [f"{username}/{DATASET_NAME}"],
        "competitionDataSources": [],
        "kernelDataSources": [f"{username}/{CACHE_KERNEL}"],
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


def fetch_clean_log(username: str, api_key: str, slug: str) -> str:
    url = f"https://www.kaggle.com/api/v1/kernels/output?userName={username}&kernelSlug={slug}"
    req = urllib.request.Request(url, headers=_auth_header(username, api_key))
    with urllib.request.urlopen(req, timeout=30) as resp:
        obj = json.loads(resp.read().decode("utf-8", errors="replace"))
    raw = str(obj.get("log", "") or "")
    try:
        items = json.loads(raw)
        if isinstance(items, list):
            return "".join(str(it.get("data", "")) for it in items if isinstance(it, dict))
    except Exception:
        pass
    return raw


def main() -> int:
    cred_path = pathlib.Path.home() / ".kaggle" / "kaggle.json"
    if not cred_path.exists():
        print(f"ERROR: Missing {cred_path}", file=sys.stderr)
        return 1
    cred = json.loads(cred_path.read_text(encoding="utf-8"))
    username = str(cred["username"]).strip()
    api_key = str(cred["key"]).strip()

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    nb_tmpl = (repo_root / NOTEBOOK_REL).read_text(encoding="utf-8")

    slots = {
        "A": {
            "slug": "jumpvex-global-teacher-v5a",
            "title": "Jumpvex Global Teacher v5A Murni",
            "nb": nb_tmpl.replace("__JGT_MODE__", "A_MURNI"),
            "done": False,
            "repushed": False,
        },
        "B": {
            "slug": "jumpvex-global-teacher-v5b",
            "title": "Jumpvex Global Teacher v5B Brutal",
            "nb": nb_tmpl.replace("__JGT_MODE__", "B_BRUTAL"),
            "done": False,
            "repushed": False,
        },
    }

    for k, s in slots.items():
        resp = push_slot(username, api_key, s["nb"], s["slug"], s["title"])
        ver = resp.get("versionNumber") or resp.get("versionNumberNullable") or "?"
        print(f"[Slot {k}] Pushed {username}/{s['slug']} v{ver} | machineShape=Gpu", flush=True)
        if k == "A":
            time.sleep(5)

    t0 = time.time()
    while not all(s["done"] for s in slots.values()):
        time.sleep(10)
        elapsed = int(time.time() - t0)
        parts = []
        for k, s in slots.items():
            if s["done"]:
                parts.append(f"{k}=done")
                continue
            try:
                st = get_status(username, api_key, s["slug"])
            except Exception as e:
                parts.append(f"{k}=err({e})")
                continue
            parts.append(f"{k}={st}")
            if st == "queued" and elapsed >= 15 and not s["repushed"]:
                s["repushed"] = True
                print(f"[auto-heal] Slot {k} still queued at {elapsed}s -> repushing...", flush=True)
                push_slot(username, api_key, s["nb"], s["slug"], s["title"])
            if any(tok in st for tok in ("complete", "error", "cancel")):
                s["done"] = True
                print(f"\n================ SLOT {k} ({s['title']}) [{st}] ================")
                log_txt = fetch_clean_log(username, api_key, s["slug"])
                lines = [ln for ln in log_txt.splitlines() if ln.strip()]
                print("\n".join(lines[-55:]))
        print(f"[{elapsed:4d}s] " + " | ".join(parts), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
