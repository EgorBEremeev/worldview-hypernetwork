from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import dateno_search  # noqa: E402


def test_parse_dotenv_file_handles_comments_quotes_export_and_empty() -> None:
    with tempfile.TemporaryDirectory(prefix="dateno-test-") as tmp:
        env_path = Path(tmp) / ".env"
        env_path.write_text(
            "\n".join(
                [
                    "# comment line",
                    "",
                    "DATENO_APIKEY = 'secret-single-quote'",
                    'export OTHER_KEY="value with spaces"',
                    "INLINE_COMMENT=abc123 # trailing note",
                    "EMPTY_KEY=",
                    "MALFORMED_LINE",
                ]
            ),
            encoding="utf-8",
        )
        parsed = dateno_search.parse_dotenv_file(env_path)
        assert parsed == {
            "DATENO_APIKEY": "secret-single-quote",
            "OTHER_KEY": "value with spaces",
            "INLINE_COMMENT": "abc123",
        }


def test_resolve_api_key_precedence_and_worktree_fallback() -> None:
    with tempfile.TemporaryDirectory(prefix="dateno-test-") as tmp:
        root = Path(tmp)
        main_repo = root / "main"
        linked_wt = root / "wt"
        main_repo.mkdir()
        linked_wt.mkdir()
        (main_repo / ".env").write_text("DATENO_APIKEY=from-main\n", encoding="utf-8")

        with patch.object(dateno_search, "find_main_worktree_root", return_value=main_repo):
            # 3. Fallback to main worktree .env
            key, source = dateno_search.resolve_api_key(repo_root=linked_wt, environ={})
            assert key == "from-main"
            assert source == "main-worktree:.env"

            # 2. Local repo .env overrides main worktree .env
            (linked_wt / ".env").write_text("DATENO_APIKEY=from-local\n", encoding="utf-8")
            key, source = dateno_search.resolve_api_key(repo_root=linked_wt, environ={})
            assert key == "from-local"
            assert source == "repo:.env"

            # 1. Process env overrides local .env
            key, source = dateno_search.resolve_api_key(
                repo_root=linked_wt,
                environ={"DATENO_APIKEY": "from-env"},
            )
            assert key == "from-env"
            assert source == "env:DATENO_APIKEY"


def test_resolve_api_key_missing_raises_helpful_error() -> None:
    with tempfile.TemporaryDirectory(prefix="dateno-test-") as tmp:
        empty_repo = Path(tmp)
        with patch.object(dateno_search, "find_main_worktree_root", return_value=None):
            with pytest.raises(RuntimeError, match=r"\.env\.example"):
                dateno_search.resolve_api_key(repo_root=empty_repo, environ={})


def test_build_search_url_sanitize_and_redact() -> None:
    secret = "super-secret-dateno-token-xyz"
    url = dateno_search.build_search_url(
        base_url="https://api.dateno.io/",
        endpoint="search/0.2/query",
        query="Mesopotamia",
        api_key=secret,
        filters=['"source.countries.name"="Iraq"', ''],
        limit=9999,
        offset=-5,
    )
    parts = urlsplit(url)
    qs = parse_qs(parts.query)
    assert parts.scheme == "https"
    assert parts.netloc == "api.dateno.io"
    assert parts.path == "/search/0.2/query"
    assert qs["apikey"] == [secret]
    assert qs["q"] == ["Mesopotamia"]
    assert qs["limit"] == [str(dateno_search.MAX_LIMIT)]
    assert qs["offset"] == ["0"]
    assert qs["filters"] == ['"source.countries.name"="Iraq"']

    safe_url = dateno_search.sanitize_url(url, secret)
    assert secret not in safe_url
    assert "apikey=REDACTED" in safe_url

    redacted = dateno_search.redact_secret(f"Bad key {secret} in response", secret)
    assert secret not in redacted
    assert "***REDACTED***" in redacted


def test_summarize_response_elasticsearch_shape() -> None:
    payload = {
        "hits": {
            "total": {"value": 42, "relation": "eq"},
            "hits": [
                {
                    "_id": "ds-001",
                    "_source": {
                        "dataset": {
                            "title": "Cuneiform Inscriptions Geographical Site Index",
                            "url": "https://zenodo.org/records/14568765",
                            "doi": "10.5281/zenodo.14568765",
                            "license": "CC-BY-4.0",
                            "resources": [{"format": "CSV"}, {"format": "GeoJSON"}],
                        },
                        "source": {
                            "uid": "cdi00000351",
                            "name": "Zenodo",
                            "url": "https://zenodo.org",
                        },
                    },
                }
            ],
        }
    }
    summary = dateno_search.summarize_response(
        payload,
        "https://api.dateno.io/search/0.2/query?apikey=REDACTED&q=CIGS",
        "CIGS",
        ['"source.uid"="cdi00000351"'],
    )
    assert summary["total"] == 42
    assert summary["returned"] == 1
    assert summary["records"][0] == {
        "id": "ds-001",
        "title": "Cuneiform Inscriptions Geographical Site Index",
        "catalog_id": "cdi00000351",
        "catalog_name": "Zenodo",
        "url": "https://zenodo.org/records/14568765",
        "source_url": "https://zenodo.org",
        "doi": "10.5281/zenodo.14568765",
        "license": "CC-BY-4.0",
        "formats": ["CSV", "GeoJSON"],
    }


def test_summarize_response_flat_results_shape() -> None:
    payload = {
        "total": 1,
        "results": [
            {
                "id": "flat-1",
                "title": "Seshat Equinox",
                "catalog_name": "Zenodo",
                "url": "https://zenodo.org/records/8120128",
                "formats": ["CSV"],
            }
        ],
    }
    summary = dateno_search.summarize_response(payload, "https://api.dateno.io/x", "Seshat")
    assert summary["total"] == 1
    assert summary["returned"] == 1
    assert summary["records"][0]["id"] == "flat-1"


def test_summarize_response_live_shape_with_rate_limit_and_sources() -> None:
    payload = {
        "hits": {
            "total": {"value": 154, "relation": "eq"},
            "hits": [
                {
                    "_id": "574c80669bfe00c558f3aadabdc39e555681bbbfe16f127607b4ba7f860cb86e",
                    "_source": {
                        "dataset": {
                            "title": "Ziggurats of Mesopotamia",
                            "url": "https://ecaidata.org/dataset/ecaiclearinghouse-id-1430",
                            "license_id": "notspecified",
                            "date_created": "2014-10-04T17:58:15.847496Z",
                            "date_changed": "2014-10-04T17:58:15.876222Z",
                            "formats": [],
                        },
                        "source": {
                            "uid": "cdi00001702",
                            "name": "ECAI CKAN Portal",
                            "url": "https://ecaidata.org/",
                        },
                        "sources": [
                            {
                                "uid": "cdi00001702",
                                "name": "ECAI CKAN Portal",
                                "url": "https://ecaidata.org/",
                            },
                            {
                                "uid": "cdi00001702",
                                "name": "ECAI CKAN Portal",
                                "dataset_url": "https://ecaidata.org/dataset/ecaiclearinghouse-id-1430",
                            },
                            {
                                "uid": "cdi00002480",
                                "name": "The Electronic Cultural Atlas Initiative data catalog",
                                "dataset_url": "https://ecaidata.org/dataset/ecaiclearinghouse-id-1430",
                            },
                        ],
                    },
                }
            ],
        }
    }
    headers = {
        "X-RateLimit-Limit-Day": "200",
        "X-RateLimit-Remaining-Day": "195",
        "X-RateLimit-Limit-Month": "500",
        "X-RateLimit-Remaining-Month": "495",
        "RateLimit-Reset": "28367",
    }
    summary = dateno_search.summarize_response(
        payload,
        "https://api.dateno.io/search/0.2/query?apikey=REDACTED&q=Mesopotamia",
        "Mesopotamia",
        ["source.uid=cdi00001702"],
        headers=headers,
    )
    assert summary["total"] == 154
    assert summary["total_relation"] == "eq"
    assert summary["rate_limit"] == {
        "x-ratelimit-limit-day": "200",
        "x-ratelimit-remaining-day": "195",
        "x-ratelimit-limit-month": "500",
        "x-ratelimit-remaining-month": "495",
        "ratelimit-reset": "28367",
    }
    assert summary["records"][0]["license"] == "notspecified"
    assert summary["records"][0]["date_created"] == "2014-10-04T17:58:15.847496Z"
    assert summary["records"][0]["date_changed"] == "2014-10-04T17:58:15.876222Z"
    assert summary["records"][0]["sources"] == [
        {
            "uid": "cdi00001702",
            "name": "ECAI CKAN Portal",
            "dataset_url": "https://ecaidata.org/dataset/ecaiclearinghouse-id-1430",
        },
        {
            "uid": "cdi00002480",
            "name": "The Electronic Cultural Atlas Initiative data catalog",
            "dataset_url": "https://ecaidata.org/dataset/ecaiclearinghouse-id-1430",
        },
    ]


def test_check_auth_cli_never_leaks_secret() -> None:
    secret = "DO-NOT-PRINT-THIS-KEY-987654"
    buf = io.StringIO()
    with patch.dict("os.environ", {"DATENO_APIKEY": secret}, clear=True):
        with patch("sys.stdout", buf):
            code = dateno_search.main(["--check-auth"])
    out = buf.getvalue()
    assert code == 0
    assert secret not in out
    parsed = json.loads(out)
    assert parsed["configured"] is True
    assert parsed["source"] == "env:DATENO_APIKEY"
