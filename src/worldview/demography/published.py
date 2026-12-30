"""Репликация опубликованных величин III при центральных параметрах."""

from math import atan2, log, pi

C = 186e9
T1 = 2007
TAU = 42

# УФН 166(1), табл. 2 и 3. Модельный столбец NIII, млн человек.
TABLE_3_MILLIONS = {
    0: 93, 1000: 185, 1500: 366, 1650: 519,
    1750: 717, 1800: 887, 1850: 1158, 1900: 1656,
    1920: 1992, 1930: 2211, 1940: 2480, 1950: 2812,
    1955: 3009, 1960: 3230, 1965: 3478, 1970: 3758,
    1975: 4073, 1980: 4426, 1985: 4820, 1990: 5253,
    1995: 5724, 2000: 6265, 2005: 6746, 2010: 7572,
    2025: 8749, 2050: 10427, 2075: 11462, 2100: 12034,
    2125: 12398, 2150: 12648, 2200: 12946, 2500: 13536,
}


def population(year):
    """Формула (6), ветвь арккотангенса от 0 до π."""
    return C / TAU * atan2(TAU, T1 - year)


def _relative_peak():
    lower, upper = 0.0, 1.0
    for _ in range(60):
        x = (lower + upper) / 2
        if 2 * x * atan2(1, x) < 1:
            lower = x
        else:
            upper = x
    x = (lower + upper) / 2
    year = T1 - TAU * x
    relative = (C / ((T1 - year) ** 2 + TAU ** 2)) / population(year)
    return year, 100 * relative


def _check(label, published, calculated, decimals=0):
    return {
        "quantity": label,
        "published": published,
        "calculated": calculated,
        "difference": calculated - published,
        "matches_published_precision": round(calculated, decimals) == published,
    }


def published_result():
    """Опорные значения и зафиксированные табличные расхождения."""
    peak_year, peak_relative = _relative_peak()
    checks = [
        _check("max_absolute_growth_million_per_year", 105, C / TAU ** 2 / 1e6),
        _check("max_relative_growth_percent_per_year", 1.73, peak_relative, decimals=2),
        _check("max_relative_growth_year", 1989, peak_year),
        _check("asymptote_billion", 14, pi * C / TAU / 1e9),
    ]
    table = [
        {"year": year, **_check("population_million", published, population(year) / 1e6)}
        for year, published in TABLE_3_MILLIONS.items()
    ]
    return {
        "doi": "10.3367/UFNr.0166.199601c.0063",
        "source_pdf_sha256": "566bbfb5a9eb07507b62cf1a45c9df10b38250b39b453579322f18ff9204b5bc",
        "model": "III",
        "parameters": {"c_person_years": C, "t1_year": T1, "tau_years": TAU},
        "checks": checks,
        "table_3_model_checks": table,
        "one_e_fold_person_years": C,
        "doubling_person_years": C * log(2),
    }
