"""Синтетические проверки контракта ORACC и локальный тест зафиксированных байтов."""

from collections import Counter
from hashlib import file_digest
from io import StringIO
from pathlib import Path

import pytest

from worldview.ingest.oracc import parse


_RAW = Path(__file__).resolve().parents[2] / "data/raw/SRC-008/catalogue.json"
_SHA256 = "a41ab139b4430ac1c482feaa1edcd6d0769d2f61559b420911e4e34bc6cc5646"


def _catalogue(monkeypatch, text):
    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: StringIO(text))
    return Path("catalogue.json")


def test_native_identifiers_dates_unknown_and_missing_remain_distinct(monkeypatch):
    path = _catalogue(monkeypatch, """
    {
      "type": "catalogue",
      "project": "epsd2/admin/ur3",
      "members": {
        "Q000001": {
          "id_text": "P000001",
          "id_composite": "Q000001",
          "bdtns_id": "000051",
          "xproject": "CDLI",
          "uri": "http://cdli.ucla.edu/P000001",
          "provenience": "uncertain",
          "period": null,
          "date_of_origin": "SS01 - 00 - 00",
          "dates_referenced": "0000 - 00 - 00",
          "date_remarks": "неуверенное чтение",
          "genre": "Administrative",
          "public": "no",
          "images": ["изображение"]
        },
        "P000002": {"id_text": "P000002", "period": "Ur III", "provenience": null}
      },
      "summaries": {"Q000001": "<p>краткая версия записи</p>"}
    }
    """)
    records, issues = parse(path)
    assert issues == []
    first, second = records
    assert (first["source_record_id"], first["record_locator"]) == ("Q000001", "/members/Q000001")
    assert first["native"] == {
        "id_text": "P000001",
        "id_composite": "Q000001",
        "bdtns_id": "000051",
        "xproject": "CDLI",
        "uri": "http://cdli.ucla.edu/P000001",
        "provenience": "uncertain",
        "period": None,
        "date_of_origin": "SS01 - 00 - 00",
        "dates_referenced": "0000 - 00 - 00",
        "date_remarks": "неуверенное чтение",
        "genre": "Administrative",
        "public": "no",
    }
    assert second["native"]["provenience"] is None
    assert "date_of_origin" not in second["native"]


def test_bad_row_reported_by_pointer_without_losing_valid_row(monkeypatch):
    path = _catalogue(monkeypatch, """
    {
      "type": "catalogue", "project": "epsd2/admin/ur3",
      "members": {
        "": {"genre": "Administrative"},
        "P/000~001": false,
        "P000004": false,
        "P000002": {"images": []},
        "P000003": {"id_text": "P000003"}
      }
    }
    """)
    records, issues = parse(path)
    assert records == [{
        "source_record_id": "P000003",
        "record_locator": "/members/P000003",
        "native": {"id_text": "P000003"},
    }]
    assert issues == [
        {"record_locator": "/members/", "reason": "invalid_member_id"},
        {"record_locator": "/members/P~1000~0001", "reason": "invalid_member_id"},
        {"record_locator": "/members/P000004", "reason": "invalid_member_object"},
        {"record_locator": "/members/P000002", "reason": "no_catalogue_fields"},
    ]


def test_native_project_and_primary_identifiers_are_verified(monkeypatch):
    path = _catalogue(monkeypatch, """
    {
      "type": "catalogue", "project": "epsd2/admin/ur3",
      "members": {
        "P１２３４５６": {"genre": "Administrative"},
        "P000001": {"id_text": "P000002"},
        "Q000001": {"id_composite": "Q000002"},
        "P000003": {"id_text": "P000003", "project": "epsd2/admin/other"},
        "P000004": {"id_text": null, "genre": "Administrative"}
      }
    }
    """)
    records, issues = parse(path)
    assert [row["source_record_id"] for row in records] == ["P000004"]
    assert records[0]["native"]["id_text"] is None
    assert issues == [
        {"record_locator": "/members/P１２３４５６", "reason": "invalid_member_id"},
        {"record_locator": "/members/P000001", "reason": "member_id_mismatch"},
        {"record_locator": "/members/Q000001", "reason": "member_id_mismatch"},
        {"record_locator": "/members/P000003", "reason": "member_project_mismatch"},
    ]


@pytest.mark.parametrize(("text", "message"), [
    ("{", "ошибка чтения каталога"),
    ('{"type":"corpus","project":"epsd2/admin/ur3","members":{}}', "типа catalogue"),
    ('{"type":"catalogue","project":null,"members":{}}', "идентификатор проекта"),
    ('{"type":"catalogue","project":"epsd2/admin/other","members":{}}', "идентификатор проекта"),
    ('{"type":"catalogue","project":"epsd2/admin/ur3","members":[]}', "поле members"),
    ('{"type":"catalogue","project":"epsd2/admin/ur3","members":{"P1":{},"P1":{}}}', "повтор ключа JSON"),
    ('{"type":"catalogue","project":"epsd2/admin/ur3","members":{"P1":{"period":NaN}}}', "недопустимое значение JSON"),
])
def test_bad_file_is_rejected(monkeypatch, text, message):
    with pytest.raises(ValueError, match=message):
        parse(_catalogue(monkeypatch, text))


@pytest.mark.skipif(not _RAW.is_file(), reason="локальный исходный каталог SRC-008 отсутствует")
def test_pinned_oracc_catalogue_has_native_archive_labels():
    with _RAW.open("rb") as source:
        assert file_digest(source, "sha256").hexdigest() == _SHA256
    records, issues = parse(_RAW)
    assert len(records) == 80_181
    assert issues == []
    assert len({row["source_record_id"] for row in records}) == 80_181
    labels = Counter(row["native"]["provenience"] for row in records)
    assert {name: labels[name] for name in ("Ur", "Nippur", "Umma", "Girsu", "Lagash")} == {
        "Ur": 4351, "Nippur": 3335, "Umma": 29876, "Girsu": 18930, "Lagash": 3,
    }
