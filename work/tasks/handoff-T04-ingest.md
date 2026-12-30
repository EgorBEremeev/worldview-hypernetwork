# Передача T04: общий локальный ingest

- Тип: code; T04 / SRC-006 / SRC-008 / H02 / H07 / E08. Вход: `710ce1eda3c05025139462bf8e1cb61d23591545`; требования: техническая программа §§ 2.3, 3.1, 9.2 и `docs/methodology/t04-pilot-ingest-contract.md` 1.0 в главной копии.
- Зона передачи: `src/worldview/ingest/__init__.py`, `src/worldview/ingest/__main__.py`, `src/worldview/ingest/runner.py`, `tests/ingest/test_ingest.py`, настоящий handoff. Адаптеры `pleiades.py` и `oracc.py` принадлежат другим исполнителям, импортируются отложенно. Коммитов нет.
- Манифест должен находиться под `data/manifests/`, raw — под `data/raw/<source_id>/`, новый вывод — под `data/staging/`; resolve проверяет границы включая симлинки. Все файлы проверяются по размеру и SHA-256 до начала разбора. Права и HTTPS проверяются по полям манифеста; внешняя проверка права и URI не выполняется. Дубликат ID в одном выпуске исключает все свои строки; каждая получает issue с адресом и адресом первого вхождения.
- `records.jsonl` и `issues.jsonl` детерминированы; `qc.json` создаётся последним и содержит `status`, `manifest_path`, `manifest_sha256`, `inputs`, `counts`, `outputs` с хешами JSONL. Незавершённый каталог без QC не должен считаться завершённым и не перезаписывается. Манифест и raw хешируются до и после разбора; это не выявляет временное изменение с последующим восстановлением байтов, поэтому входы должны оставаться неизменными во время запуска. SRC-006 связан с pleiades, SRC-008 — с oracc.
- 30.12.2026: 24 теста пройдены (искусственный адаптер, без сети), в том числе повторяемость, изменение входов при разборе и защита от обхода через симлинк; `python tools/verify_baseline.py` — PASS. Проверка реальными источниками и интеграция двух адаптеров не выполнялись; требуется независимая рецензия и фактический повтор двух источников. Один первоначальный тестовый запуск дал 17 passed и одну ошибку teardown: каталог был текущим; после восстановления текущего каталога повтор пройден.

PowerShell из корня интегрированной копии:

```powershell
$env:PYTHONPATH = Join-Path $PWD 'src'
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider -o pythonpath= tests/ingest/test_ingest.py
.\.venv\Scripts\python.exe -m worldview.ingest --manifest data/manifests/<манифест>.yaml --out data/staging/<новый-каталог>
```
