#!/usr/bin/env python3
"""Read-only Dateno Search API client with safe local key resolution.

No third-party dependencies (Python 3.12 stdlib only).
Never prints or logs API keys; sanitizes query parameters in URLs and errors.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen

DEFAULT_BASE_URL = "https://api.dateno.io"
DEFAULT_ENDPOINT = "/search/0.2/query"
DEFAULT_LIMIT = 10
MAX_LIMIT = 500
DEFAULT_TIMEOUT = 30
KEY_ENV_NAMES = ("DATENO_APIKEY", "DATENO_API_KEY")
BASE_URL_ENV_NAME = "DATENO_API_BASE_URL"


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def parse_dotenv_file(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from a UTF-8 .env file."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].rstrip()
        if val:
            values[key] = val
    return values


def find_main_worktree_root(repo_root: Path) -> Path | None:
    """Return the main repository root when running inside a linked git worktree."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    raw_common = proc.stdout.strip()
    if not raw_common:
        return None
    common_path = Path(raw_common)
    if not common_path.is_absolute():
        common_path = (repo_root / common_path).resolve()
    else:
        common_path = common_path.resolve()
    candidate = common_path.parent
    if candidate == repo_root.resolve():
        return None
    return candidate


def _resolve_setting(
    names: Sequence[str],
    repo_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None]:
    env = os.environ if environ is None else environ
    for name in names:
        value = env.get(name, "").strip()
        if value:
            return value, f"env:{name}"

    root = _default_repo_root() if repo_root is None else repo_root
    local_env = parse_dotenv_file(root / ".env")
    for name in names:
        value = local_env.get(name, "").strip()
        if value:
            return value, "repo:.env"

    main_root = find_main_worktree_root(root)
    if main_root is not None:
        shared_env = parse_dotenv_file(main_root / ".env")
        for name in names:
            value = shared_env.get(name, "").strip()
            if value:
                return value, "main-worktree:.env"

    return None, None


def resolve_api_key(
    repo_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Resolve Dateno API key without exposing its value in errors or logs.

    Precedence:
      1. Environment variable DATENO_APIKEY (or DATENO_API_KEY)
      2. <repo_root>/.env
      3. <main_worktree_root>/.env (for linked worktrees under /.worktrees/)
    """
    value, source = _resolve_setting(KEY_ENV_NAMES, repo_root=repo_root, environ=environ)
    if value and source:
        return value, source
    raise RuntimeError(
        "Dateno API key is not configured. Copy .env.example to .env in the repository "
        "root and set DATENO_APIKEY=<your_key>, or export DATENO_APIKEY in your shell "
        "environment. Never commit .env or live keys."
    )


def resolve_base_url(
    repo_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    value, _ = _resolve_setting((BASE_URL_ENV_NAME,), repo_root=repo_root, environ=environ)
    return (value or DEFAULT_BASE_URL).rstrip("/")


def redact_secret(text: str, secret: str) -> str:
    if not text:
        return text
    if secret:
        return text.replace(secret, "***REDACTED***")
    return text


def sanitize_url(url: str, secret: str = "") -> str:
    parts = urlsplit(url)
    query_items = parse_qsl(parts.query, keep_blank_values=True)
    sanitized_items = [
        (k, "REDACTED" if k.lower() in ("apikey", "api_key") else v)
        for k, v in query_items
    ]
    rebuilt = urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(sanitized_items, doseq=True), parts.fragment)
    )
    return redact_secret(rebuilt, secret)


def clamp_limit(limit: int) -> int:
    if limit < 1:
        return 1
    if limit > MAX_LIMIT:
        return MAX_LIMIT
    return limit


def build_search_url(
    base_url: str,
    endpoint: str,
    query: str,
    api_key: str,
    filters: Sequence[str] = (),
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> str:
    base = base_url.rstrip("/")
    path = endpoint if endpoint.startswith("/") else f"/{endpoint}"
    params: list[tuple[str, str]] = [
        ("apikey", api_key),
        ("q", query),
        ("limit", str(clamp_limit(limit))),
        ("offset", str(max(0, offset))),
    ]
    for f in filters:
        f_clean = f.strip()
        if f_clean:
            params.append(("filters", f_clean))
    return f"{base}{path}?{urlencode(params, doseq=True)}"


def _first_present(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] not in (None, "", []):
            return mapping[key]
    return None


def _extract_formats(source: Mapping[str, Any]) -> list[str]:
    formats: list[str] = []
    resources = source.get("resources")
    if isinstance(resources, list):
        for res in resources:
            if isinstance(res, Mapping):
                fmt = _first_present(res, "format", "mimetype", "type")
                if isinstance(fmt, str) and fmt not in formats:
                    formats.append(fmt)
    raw_formats = source.get("formats") or source.get("file_formats")
    if isinstance(raw_formats, list):
        for fmt in raw_formats:
            if isinstance(fmt, str) and fmt not in formats:
                formats.append(fmt)
    elif isinstance(raw_formats, str) and raw_formats not in formats:
        formats.append(raw_formats)
    return formats


def _extract_sources(raw_sources: Any) -> list[dict[str, str]]:
    if not isinstance(raw_sources, list):
        return []
    seen: set[tuple[str | None, str | None]] = set()
    extracted: list[dict[str, str]] = []
    for item in raw_sources:
        if not isinstance(item, Mapping):
            continue
        uid = _first_present(item, "uid", "id")
        name = _first_present(item, "name", "title")
        dataset_url = _first_present(item, "dataset_url")
        key = (str(uid) if uid else None, str(dataset_url) if dataset_url else None)
        if not dataset_url or key in seen:
            continue
        seen.add(key)
        entry: dict[str, str] = {}
        if uid:
            entry["uid"] = str(uid)
        if name:
            entry["name"] = str(name)
        entry["dataset_url"] = str(dataset_url)
        extracted.append(entry)
    return extracted


def _extract_hit(hit: Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(hit.get("_source"), Mapping):
        src = hit["_source"]
        hit_id = _first_present(hit, "_id", "id") or _first_present(src, "id", "dataset_id")
    else:
        src = hit
        hit_id = _first_present(hit, "id", "_id", "dataset_id")

    source_meta = src.get("source") if isinstance(src.get("source"), Mapping) else {}
    dataset_meta = src.get("dataset") if isinstance(src.get("dataset"), Mapping) else {}

    title = _first_present(dataset_meta, "title", "name") or _first_present(src, "title", "name")
    catalog_id = _first_present(source_meta, "uid", "id", "catalog_id") or _first_present(
        src, "catalog_id", "source_id"
    )
    catalog_name = _first_present(source_meta, "name", "title") or _first_present(
        src, "catalog_name", "source_name"
    )
    url = _first_present(dataset_meta, "url", "landing_page", "link") or _first_present(
        src, "url", "landing_page", "link", "dataset_url"
    )
    source_url = _first_present(source_meta, "url", "link") or _first_present(src, "source_url")
    doi = _first_present(dataset_meta, "doi", "identifier") or _first_present(src, "doi", "identifier")
    license_info = _first_present(dataset_meta, "license", "license_id", "rights") or _first_present(
        src, "license", "license_id", "rights"
    )
    date_created = _first_present(dataset_meta, "date_created")
    date_changed = _first_present(dataset_meta, "date_changed")
    formats = _extract_formats(dataset_meta) or _extract_formats(src)
    sources = _extract_sources(src.get("sources"))

    record: dict[str, Any] = {
        "id": hit_id,
        "title": title,
        "catalog_id": catalog_id,
        "catalog_name": catalog_name,
        "url": url,
        "source_url": source_url,
        "doi": doi,
        "license": license_info,
        "date_created": date_created,
        "date_changed": date_changed,
        "formats": formats,
        "sources": sources,
    }
    return {k: v for k, v in record.items() if v not in (None, "", [])}


def _extract_rate_limit(headers: Mapping[str, str] | None) -> dict[str, str]:
    if not headers:
        return {}
    lowered = {k.lower(): v for k, v in headers.items()}
    keys = (
        "x-ratelimit-limit-day",
        "x-ratelimit-remaining-day",
        "x-ratelimit-limit-month",
        "x-ratelimit-remaining-month",
        "ratelimit-reset",
    )
    return {k: lowered[k] for k in keys if k in lowered}


def summarize_response(
    payload: Mapping[str, Any],
    sanitized_url: str,
    query: str,
    filters: Sequence[str] = (),
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    hits_block = payload.get("hits")
    total: int | None = None
    total_relation: str | None = None
    raw_hits: list[Any] = []

    if isinstance(hits_block, Mapping):
        total_raw = hits_block.get("total")
        if isinstance(total_raw, Mapping) and isinstance(total_raw.get("value"), int):
            total = total_raw["value"]
            rel = total_raw.get("relation")
            if isinstance(rel, str):
                total_relation = rel
        elif isinstance(total_raw, int):
            total = total_raw
        if isinstance(hits_block.get("hits"), list):
            raw_hits = hits_block["hits"]
    elif isinstance(payload.get("results"), list):
        raw_hits = payload["results"]
        if isinstance(payload.get("total"), int):
            total = payload["total"]
    elif isinstance(payload.get("data"), list):
        raw_hits = payload["data"]
        if isinstance(payload.get("total"), int):
            total = payload["total"]

    records = [_extract_hit(item) for item in raw_hits if isinstance(item, Mapping)]
    summary: dict[str, Any] = {
        "query": query,
        "filters": list(filters),
        "request_url": sanitized_url,
        "total": total if total is not None else len(records),
        "returned": len(records),
        "records": records,
    }
    if total_relation:
        summary["total_relation"] = total_relation
    rate_limit = _extract_rate_limit(headers)
    if rate_limit:
        summary["rate_limit"] = rate_limit
    return summary


def _redact_payload(obj: Any, secret: str) -> Any:
    if isinstance(obj, str):
        return redact_secret(obj, secret)
    if isinstance(obj, list):
        return [_redact_payload(item, secret) for item in obj]
    if isinstance(obj, dict):
        return {k: _redact_payload(v, secret) for k, v in obj.items()}
    return obj


def execute_search(
    query: str,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    endpoint: str = DEFAULT_ENDPOINT,
    filters: Sequence[str] = (),
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
    timeout: int = DEFAULT_TIMEOUT,
) -> tuple[dict[str, Any], dict[str, str], str]:
    full_url = build_search_url(
        base_url=base_url,
        endpoint=endpoint,
        query=query,
        api_key=api_key,
        filters=filters,
        limit=limit,
        offset=offset,
    )
    safe_url = sanitize_url(full_url, api_key)
    req = Request(
        full_url,
        headers={
            "Accept": "application/json",
            "User-Agent": "worldview-hypernetwork-dateno-client/1.0",
        },
        method="GET",
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
            headers = {k.lower(): v for k, v in resp.headers.items()}
    except HTTPError as exc:
        body_snippet = ""
        try:
            body_snippet = exc.read(512).decode("utf-8", errors="replace")
        except OSError:
            body_snippet = ""
        safe_body = redact_secret(body_snippet, api_key).strip()
        msg = f"HTTP {exc.code} for {safe_url}"
        if safe_body:
            msg = f"{msg}: {safe_body}"
        raise RuntimeError(msg) from None
    except URLError as exc:
        safe_reason = redact_secret(str(exc.reason), api_key)
        raise RuntimeError(f"Network error for {safe_url}: {safe_reason}") from None

    try:
        parsed = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON response for {safe_url}: {exc}") from None

    if not isinstance(parsed, dict):
        raise RuntimeError(f"Unexpected JSON root type ({type(parsed).__name__}) for {safe_url}")
    return _redact_payload(parsed, api_key), headers, safe_url


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only Dateno Search API client with safe local key resolution."
    )
    parser.add_argument(
        "--check-auth",
        action="store_true",
        help="Check whether DATENO_APIKEY can be resolved without printing its value.",
    )
    parser.add_argument(
        "-q",
        "--query",
        help="Search query string for Dateno.",
    )
    parser.add_argument(
        "--filter",
        dest="filters",
        action="append",
        default=[],
        help='Repeatable Dateno filter expression (e.g. \'"source.countries.name"="Iraq"\').',
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"Maximum number of hits to return (1..{MAX_LIMIT}, default {DEFAULT_LIMIT}).",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Pagination offset (default 0).",
    )
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help=f"API endpoint path (default {DEFAULT_ENDPOINT}).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help=f"Request timeout in seconds (default {DEFAULT_TIMEOUT}).",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Print the full redacted JSON response payload instead of the concise summary.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    base_url = resolve_base_url()

    if args.check_auth:
        try:
            _, source = resolve_api_key()
        except RuntimeError:
            print(
                json.dumps(
                    {"configured": False, "source": None, "base_url": base_url},
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 1
        print(
            json.dumps(
                {"configured": True, "source": source, "base_url": base_url},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if not args.query:
        parser.error("--query (-q) is required unless --check-auth is specified.")

    try:
        api_key, _ = resolve_api_key()
        payload, headers, safe_url = execute_search(
            query=args.query,
            api_key=api_key,
            base_url=base_url,
            endpoint=args.endpoint,
            filters=args.filters,
            limit=args.limit,
            offset=args.offset,
            timeout=args.timeout,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    output = (
        payload
        if args.raw
        else summarize_response(payload, safe_url, args.query, args.filters, headers=headers)
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
