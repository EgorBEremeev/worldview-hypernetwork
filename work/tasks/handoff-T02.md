# Передача T02: валидатор контракта 1.0

- Источники: техническая программа § 9.2, канонический реестр H01–H11/E01–E12, `docs/methodology/synthetic-v0.2-contract.md`; база `9a192b6ae7ec5602a78dade300f97b596cb3b7f8`.
- Зона передачи: `src/worldview/schemas/__init__.py`, `src/worldview/schemas/__main__.py`, `src/worldview/schemas/validation.py`, `tests/schema/test_validation.py`, этот файл. Общий `src/worldview/__init__.py` добавлен координатором и не относится к T02. Коммитов нет.
- `load_document` применяет безопасный YAML-загрузчик для YAML/JSON, отклоняет повтор ключей, циклы, не-JSON типы и не конечные числа. Валидаторы возвращают `None` или `ValueError`; проверяют состав и ссылки реестра, замороженный протокол и структурную согласованность манифеста. Неизвестные значения E02 могут быть `null`. `exclusions` протокола — непустой список строк.
- Пути манифеста: входы из `configs/experiments/`, `hypotheses/protocols/` и канонический реестр; выходы `results.json`, `run.log`; хеши — строчные SHA-256, commit — 40 шестнадцатеричных символов. Проверяются синтаксис и наличие ссылок, но не чтение артефактов и не фактическое совпадение хешей, содержимое результатов и неопределённости, HEAD, научная корректность и полнота перечисления параметров. Взаимность связей означает, что каждая указанная в протоколе гипотеза ссылается в реестре на его эксперимент; перечислять все связанные гипотезы протокол не обязан.
- Проверка 29 декабря 2026: Python 3.12 в общем `.venv`, PyYAML 6.0.2; 38 тестов пройдено, CLI реестра пройден, `tools/verify_baseline.py` — PASS. Независимое ревью и проверка манифеста фактического прогона ещё требуются.

PowerShell из корня интегрированной копии:

```powershell
$env:PYTHONPATH = Join-Path $PWD 'src'
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider -o pythonpath= tests/schema
.\.venv\Scripts\python.exe -m worldview.schemas --registry docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml
.\.venv\Scripts\python.exe -m worldview.schemas --registry docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml --protocol hypotheses/protocols/<файл> --manifest <каталог-прогона>/manifest.json
```

Для отдельного worktree использован абсолютный путь к общему `C:\gitScience\worldview-hypernetwork\.venv\Scripts\python.exe`. Первый запуск pytest с `tmp_path` столкнулся с отказом доступа Windows к создаваемому pytest каталогу; тесты используют временные файлы вместо него. В рабочем дереве остался недоступный пустой каталог `tests/schema/.temp-fcf4e396ffd047308c618f9e5c16cbc1`, созданный pytest при диагностике; попытка удалить его обычными правами получила отказ доступа. Не включать его в интеграцию.
