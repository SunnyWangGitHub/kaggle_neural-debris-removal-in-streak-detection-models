#!/usr/bin/env python3
"""Download Kaggle competition files without committing credentials.

Supports either:
- KAGGLE_API_TOKEN / ~/.kaggle/access_token as a Bearer token
- KAGGLE_USERNAME + KAGGLE_KEY / ~/.kaggle/kaggle.json as Basic auth
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests


KAGGLE_BASE = "https://www.kaggle.com"


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def kaggle_auth() -> tuple[dict[str, str], tuple[str, str] | None]:
    load_dotenv(Path(".env"))

    token = os.environ.get("KAGGLE_API_TOKEN")
    token_path = Path.home() / ".kaggle" / "access_token"
    if not token and token_path.exists():
        token = token_path.read_text().strip()
    if token:
        return {"Authorization": f"Bearer {token}"}, None

    username = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    cfg_path = Path.home() / ".kaggle" / "kaggle.json"
    if (not username or not key) and cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        username = cfg.get("username")
        key = cfg.get("key")
    if username and key:
        return {}, (username, key)

    raise SystemExit(
        "No Kaggle credentials found. Set KAGGLE_API_TOKEN, create ~/.kaggle/access_token, "
        "or configure KAGGLE_USERNAME/KAGGLE_KEY."
    )


def request_json(
    url: str,
    headers: dict[str, str],
    auth: tuple[str, str] | None,
    retries: int = 5,
) -> dict[str, Any]:
    for attempt in range(retries):
        resp = requests.get(url, headers=headers, auth=auth, timeout=60)
        if resp.status_code in {429, 500, 502, 503, 504} and attempt < retries - 1:
            time.sleep(2**attempt)
            continue
        if resp.status_code == 401:
            raise SystemExit("Kaggle authentication failed. Refresh your token or API key.")
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("unreachable")


def list_files(competition: str, headers: dict[str, str], auth: tuple[str, str] | None) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    page_token: str | None = None
    while True:
        url = f"{KAGGLE_BASE}/api/v1/competitions/data/list/{competition}?pagesize=100"
        if page_token:
            url += f"&pageToken={quote(page_token)}"
        payload = request_json(url, headers, auth)
        files.extend(payload.get("files", []))
        page_token = payload.get("nextPageTokenNullable") or payload.get("nextPageToken")
        if not page_token:
            return files


def download_file(
    competition: str,
    file_name: str,
    output_dir: Path,
    headers: dict[str, str],
    auth: tuple[str, str] | None,
    skip_existing: bool,
) -> None:
    target = output_dir / file_name
    if skip_existing and target.exists() and target.stat().st_size > 0:
        print(f"skip {file_name}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"{KAGGLE_BASE}/api/v1/competitions/data/download/{competition}/{quote(file_name, safe='')}"
    with requests.get(url, headers=headers, auth=auth, stream=True, timeout=120) as resp:
        if resp.status_code == 401:
            raise SystemExit("Kaggle authentication failed while downloading. Refresh credentials.")
        resp.raise_for_status()
        tmp = target.with_suffix(target.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        tmp.replace(target)
    print(f"downloaded {file_name}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--competition", default="neural-debris-removal-in-streak-detection-models")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--only-small", action="store_true", help="Download metadata, sample, model, and unlearn set only.")
    parser.add_argument("--list-only", action="store_true", help="Write file_manifest.json and exit without downloading files.")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    headers, auth = kaggle_auth()
    headers = {"User-Agent": "neural-debris-removal-repo/1.0", **headers}

    files = list_files(args.competition, headers, auth)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "file_manifest.json").write_text(json.dumps(files, indent=2))
    print(f"files={len(files)} bytes={sum(f.get('totalBytes', 0) for f in files)}")
    if args.list_only:
        return 0

    selected = files
    if args.only_small:
        selected = [
            f
            for f in files
            if f["name"].startswith("unlearn_set/")
            or f["name"].startswith("poisoned_model/")
            or f["name"] == "sample_submission.csv"
        ]

    for item in selected:
        download_file(
            args.competition,
            item["name"],
            args.output_dir,
            headers,
            auth,
            skip_existing=args.skip_existing,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
