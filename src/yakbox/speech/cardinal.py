"""Deterministic cardinal pronunciations for the supported speech locales."""

from __future__ import annotations

_HUNDRED = 100
_THOUSAND = 1_000
_MILLION = 1_000_000
_TWENTY = 20
_SEVENTY = 70
_EIGHTY = 80

_EN_SMALL = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_EN_TENS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)
_ES_SMALL = [
    "cero",
    "uno",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
    "diez",
    "once",
    "doce",
    "trece",
    "catorce",
    "quince",
    "dieciséis",
    "diecisiete",
    "dieciocho",
    "diecinueve",
    "veinte",
    "veintiuno",
    "veintidós",
    "veintitrés",
    "veinticuatro",
    "veinticinco",
    "veintiséis",
    "veintisiete",
    "veintiocho",
    "veintinueve",
]
_ES_TENS = (
    "",
    "",
    "",
    "treinta",
    "cuarenta",
    "cincuenta",
    "sesenta",
    "setenta",
    "ochenta",
    "noventa",
)
_ES_HUNDREDS = (
    "",
    "ciento",
    "doscientos",
    "trescientos",
    "cuatrocientos",
    "quinientos",
    "seiscientos",
    "setecientos",
    "ochocientos",
    "novecientos",
)
_FR_SMALL = [
    "zéro",
    "un",
    "deux",
    "trois",
    "quatre",
    "cinq",
    "six",
    "sept",
    "huit",
    "neuf",
    "dix",
    "onze",
    "douze",
    "treize",
    "quatorze",
    "quinze",
    "seize",
]
_FR_TENS = {
    2: "vingt",
    3: "trente",
    4: "quarante",
    5: "cinquante",
    6: "soixante",
}


def cardinal(number: int, locale: str) -> str:
    """Speak a nonnegative integer in a supported locale."""
    if locale.startswith("en"):
        return _english(number, british=locale == "en-GB")
    if locale == "es-ES":
        return _spanish(number)
    return _french(number)


def _english(number: int, *, british: bool) -> str:
    if number < len(_EN_SMALL):
        return _EN_SMALL[number]
    if number < _HUNDRED:
        tens, units = divmod(number, 10)
        word = _EN_TENS[tens]
        return f"{word}-{_EN_SMALL[units]}" if units else word
    for divisor, scale in (
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
        (1_000, "thousand"),
        (100, "hundred"),
    ):
        if number >= divisor:
            count, rest = divmod(number, divisor)
            head = f"{_english(count, british=british)} {scale}"
            if not rest:
                return head
            connector = " and " if british and rest < _HUNDRED else " "
            return head + connector + _english(rest, british=british)
    raise ValueError("Invalid cardinal")


def _spanish(number: int) -> str:
    if number < len(_ES_SMALL):
        return _ES_SMALL[number]
    if number < _HUNDRED:
        tens, units = divmod(number, 10)
        return _ES_TENS[tens] + (f" y {_ES_SMALL[units]}" if units else "")
    if number < _THOUSAND:
        hundreds, rest = divmod(number, 100)
        if number == _HUNDRED:
            return "cien"
        return _ES_HUNDREDS[hundreds] + (f" {_spanish(rest)}" if rest else "")
    if number < _MILLION:
        thousands, rest = divmod(number, 1_000)
        prefix = "" if thousands == 1 else f"{spanish_apocope(_spanish(thousands))} "
        return prefix + "mil" + (f" {_spanish(rest)}" if rest else "")
    millions, rest = divmod(number, 1_000_000)
    prefix = (
        "un millón"
        if millions == 1
        else f"{spanish_apocope(_spanish(millions))} millones"
    )
    return prefix + (f" {_spanish(rest)}" if rest else "")


def spanish_apocope(text: str, *, feminine: bool = False) -> str:
    if text.endswith("veintiuno"):
        return text.removesuffix("veintiuno") + (
            "veintiuna" if feminine else "veintiún"
        )
    if text.endswith("uno"):
        return text.removesuffix("uno") + ("una" if feminine else "un")
    return text


def _french(number: int) -> str:
    if number < _HUNDRED:
        return _french_small(number)
    if number < _THOUSAND:
        hundreds, rest = divmod(number, 100)
        prefix = "cent" if hundreds == 1 else f"{_FR_SMALL[hundreds]} cent"
        return prefix + (f" {_french(rest)}" if rest else ("s" if hundreds > 1 else ""))
    if number < _MILLION:
        thousands, rest = divmod(number, 1_000)
        prefix = "" if thousands == 1 else f"{_before_mille(_french(thousands))} "
        return prefix + "mille" + (f" {_french(rest)}" if rest else "")
    millions, rest = divmod(number, 1_000_000)
    prefix = "un million" if millions == 1 else f"{_french(millions)} millions"
    return prefix + (f" {_french(rest)}" if rest else "")


def _french_small(number: int) -> str:
    if number < len(_FR_SMALL):
        return _FR_SMALL[number]
    if number < _TWENTY:
        return f"dix-{_FR_SMALL[number - 10]}"
    if number >= _EIGHTY:
        return (
            "quatre-vingts"
            if number == _EIGHTY
            else f"quatre-vingt-{_french_small(number - 80)}"
        )
    tens, units = divmod(min(number, 69), 10)
    if number >= _SEVENTY:
        units = number - 60
    base = _FR_TENS[tens]
    if not units:
        return base
    connector = " et " if units in {1, 11} else "-"
    return base + connector + _french_small(units)


def _before_mille(text: str) -> str:
    if text.endswith(("cents", "vingts")):
        return text.removesuffix("s")
    return text
