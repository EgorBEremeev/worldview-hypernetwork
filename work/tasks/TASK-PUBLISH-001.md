# TASK-PUBLISH-001 — Публичная стартовая версия на GitHub

- Статус: принято, задача закрыта.
- Дата закрытия: 2026-12-29.
- Тип: publication.
- Источник: [DEC-0002](../../docs/decisions/DEC-0002-public-repository.md), с учётом [DEC-0004](../../docs/decisions/DEC-0004-baseline-without-demo-archive.md).
- Результат: [публичный репозиторий Worldview Hypernetwork](https://github.com/EgorBEremeev/worldview-hypernetwork), ветка `main`.

## Проверка

- GitHub подтвердил публичную видимость репозитория. В опубликованной ветке доступен [файл лицензии MIT](https://github.com/EgorBEremeev/worldview-hypernetwork/blob/main/LICENSE).
- Git-идентификаторы трёх опубликованных документов программы v1.0, демонстрационного `model.js`, инструмента извлечения ARD и манифеста совпали с локальной ссылкой `origin/main`. Три документа прошли проверку SHA-256 и размеров командой `py -3 tools/verify_baseline.py` в обновлённом рабочем дереве.
- Все 12 тестов демонстратора прошли при запуске из `products/web-demo/` командой `node --test --test-isolation=none tests/model.test.js tests/ui.test.js`.
- В перечне файлов `origin/main` отсутствуют ZIP, JSONL, файлы экспорта `conversations*.json`, каталоги `inbox/` и файлы `.env`. Проверка состава дерева проводилась по именам файлов.

## Границы закрытия

На момент проверки опубликованная ветка содержала конспект под прежним именем `ard/seminar/manual_export_formatted.md`. Переименование конспекта и исправление проверки после удаления ZIP оставались в локальной ветке. Закрытие относится к публикации стартового репозитория. Полнота ARD и научные гипотезы в рамках этой задачи не проверялись.
