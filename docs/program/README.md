# Версионируемые исследовательские программы

[program-manifest.yaml](program-manifest.yaml) — источник маршрутизации, SHA-256, размеров и преемственности. Обе программы активны независимо (DEC-0027).

| Направление и версия | Основная программа | Техническая | Реестр |
|---|---|---|---|
| I v1.0 — 28.12.2026, baseline | [Теория](worldview-hypernetwork-research-program-v1.0.md) | [Данные, эксперименты](worldview-hypernetwork-data-experiments-v1.0.md) | [H01–H11/E01–E12](worldview-hypernetwork-hypotheses-v1.0.yaml) |
| I v2.0 — 02.01.2027, действующая | [Теория](worldview-hypernetwork-research-program-v2.0.md) | [Данные, эксперименты](worldview-hypernetwork-data-experiments-v2.0.md) | [H01–H11/E01–E12](worldview-hypernetwork-hypotheses-v2.0.yaml) |
| II v1.0 — 02.01.2027, действующая | [Теория](worldview-hypernetwork-multilevel-research-program-v1.0.md) | [Данные, эксперименты](worldview-hypernetwork-multilevel-data-experiments-v1.0.md) | [H12–H16/E13–E17](worldview-hypernetwork-multilevel-hypotheses-v1.0.yaml) |

I v2.0 — полная консолидированная редакция, учитывающая оба семинара и состояние на 01.01.2027; II v1.0 — самостоятельная программа организационного механизма. Версия программы не равна версии пакета. Исходные документы 1.0 байт в байт: baseline-manifest.json фиксирует их контрольные суммы и происхождение. Все зафиксированные редакции остаются в дереве; не заменять исходные программы, не сдвигать прошлые run к новому реестру. Изменения научных формулировок требуют решения автора, новая версия — отдельные файлы и запись в манифесте. Общие ARD, sources/data, ядро и инфраструктура не дублируются.

Проверки: `uv run --locked python tools/verify_baseline.py` и `uv run --locked python tools/verify_program.py` из корня.
