# Передача T05: офлайн-раннер

- Тип: code; T05 / H02 / H04 / H07 / E08. Вход `6a9ba8b9ae7582a406f56e19d2453d25a257ee8b`, контракт `docs/methodology/t05-harmonization-contract.md` 1.0 в главной копии и техническая программа §§ 3.2–3.5, 6.1–6.2, 9.2.
- Зона передачи: `src/worldview/harmonize/{__init__,__main__,runner}.py`, `tests/harmonize/test_harmonize.py`, настоящий handoff. Коммитов нет. Модули dates, space, crosswalk импортируются отложенно, принадлежат другим исполнителям и в изолированном тесте заменены заглушками.
- Входы ограничены `data/staging`, манифесты T04 — `data/manifests`, crosswalk — `configs/reconstructions`, выход — новый каталог `data/normalized`. Проверяются схема QC, хеши записей и issues, связь QC и манифеста, происхождение каждой строки и счётчики; при дубликате полного ID остановка с адресами. QC, входные JSONL, манифесты и конфигурация проверяются повторно после обработки. Временное изменение с восстановлением байтов между проверками не обнаруживается; входы должны оставаться неизменными во время запуска.
- `evidence.jsonl`: исходная строка T04 целиком в `source_record`, отдельный namespace (`source_id`, `release_id`, `source_record_id`); ORACC получает `time_support`, `place_candidates`, Pleiades — `place_ref`. В `places.jsonl` отдельно хранится `place_support` и исходная строка. В `issues.jsonl` сохраняются ошибки T04, пространственные ошибки с отдельными внешним и вложенным адресами, неоднозначные и несопоставленные метки. `qc.json` пишется последним, фиксирует входные хеши QC, хеш crosswalk, хеши выходов, числа записей и диагностик, категории присутствия дат и статусы кандидатов. При ошибке каталог остаётся без QC и не перезаписывается.
- Запись потоковая; в памяти хранятся namespace и адрес первого появления каждого ID, небольшой словарь пространственных поддержек и агрегаты. Представительная точка не переносится в evidence документа ORACC как его расположение.
- Проверка 30.12.2026: 8 синтетических тестов пройдены, включая побайтный повтор, нарушение хеша/происхождения, дубликат, изменение входа, запрет молчаливого разрешения и вложенные адреса; `tools/verify_baseline.py` — PASS. `python -m worldview.harmonize --help` работает. Реальные модули, 80 181 запись и два фактических staging не запускались; интеграция, оценка ресурсов и независимое воспроизведение остаются за WP0.

PowerShell из корня интегрированной копии:

```powershell
$env:PYTHONPATH = Join-Path $PWD 'src'
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider -o pythonpath= tests/harmonize/test_harmonize.py
.\.venv\Scripts\python.exe -m worldview.harmonize --oracc data/staging/<SRC-008> --pleiades data/staging/<SRC-006> --crosswalk configs/reconstructions/<файл>.yaml --out data/normalized/<новый-каталог>
```
