"""Expand edition-specific written forms into natural, deterministic speech."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from yakbox.errors import ValidationError
from yakbox.speech.cardinal import cardinal, spanish_apocope

SPOKEN_LOCALES = ("en-US", "en-GB", "fr-FR", "es-ES")
_MAX_INTEGER_DIGITS = 9
_MAX_DECIMALS = 6
_CENT_DIGITS = 2
_FIRST_FOUR_DIGIT_SHORTHAND_YEAR = 100
_SINGLE_DIGIT = 10
_ENGLISH_SPLIT_YEARS = range(1100, 2100)
_ENGLISH_WHOLE_YEARS = range(2000, 2010)
_MINUS = "\N{MINUS SIGN}"
_ONE_OR_LESS = 1
_GROUPING = {"en": ",", "es": r"\.", "fr": r"[ \u00a0\u202f]"}

_MONTHS = {
    "en": (
        "January February March April May June July August September "
        "October November December"
    ),
    "fr": (
        "janvier février mars avril mai juin juillet août septembre octobre "
        "novembre décembre"
    ),
    "es": (
        "enero febrero marzo abril mayo junio julio agosto septiembre octubre "
        "noviembre diciembre"
    ),
}
_ORDINALS = [
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
    "thirteenth",
    "fourteenth",
    "fifteenth",
    "sixteenth",
    "seventeenth",
    "eighteenth",
    "nineteenth",
    "twentieth",
    "twenty-first",
    "twenty-second",
    "twenty-third",
    "twenty-fourth",
    "twenty-fifth",
    "twenty-sixth",
    "twenty-seventh",
    "twenty-eighth",
    "twenty-ninth",
    "thirtieth",
    "thirty-first",
]
_CURRENCIES = {
    "en": {
        "$": ("dollar", "dollars", "cent", "cents"),
        "€": ("euro", "euros", "cent", "cents"),
        "£": ("pound", "pounds", "penny", "pence"),
    },
    "fr": {
        "$": ("dollar", "dollars", "cent", "cents"),
        "€": ("euro", "euros", "centime", "centimes"),
        "£": ("livre", "livres", "penny", "pence"),
    },
    "es": {
        "$": ("dólar", "dólares", "centavo", "centavos"),
        "€": ("euro", "euros", "céntimo", "céntimos"),
        "£": ("libra", "libras", "penique", "peniques"),
    },
}
_CURRENCY_ALIASES = {"USD": "$", "EUR": "€", "GBP": "£"}
_UNIT_NAMES = {
    "en": {
        "kg": ("kilogram", "kilograms"),
        "g": ("gram", "grams"),
        "km": ("kilometer", "kilometers"),
        "m": ("meter", "meters"),
        "cm": ("centimeter", "centimeters"),
        "mm": ("millimeter", "millimeters"),
        "mi": ("mile", "miles"),
        "ft": ("foot", "feet"),
        "h": ("hour", "hours"),
        "min": ("minute", "minutes"),
        "s": ("second", "seconds"),
        "L": ("liter", "liters"),
        "mL": ("milliliter", "milliliters"),
        "°C": ("degree Celsius", "degrees Celsius"),
        "°F": ("degree Fahrenheit", "degrees Fahrenheit"),
        "km/h": ("kilometer per hour", "kilometers per hour"),
        "m/s": ("meter per second", "meters per second"),
        "%": ("percent", "percent"),
    },
    "fr": {
        "kg": ("kilogramme", "kilogrammes"),
        "g": ("gramme", "grammes"),
        "km": ("kilomètre", "kilomètres"),
        "m": ("mètre", "mètres"),
        "cm": ("centimètre", "centimètres"),
        "mm": ("millimètre", "millimètres"),
        "mi": ("mile", "miles"),
        "ft": ("pied", "pieds"),
        "h": ("heure", "heures"),
        "min": ("minute", "minutes"),
        "s": ("seconde", "secondes"),
        "L": ("litre", "litres"),
        "mL": ("millilitre", "millilitres"),
        "°C": ("degré Celsius", "degrés Celsius"),
        "°F": ("degré Fahrenheit", "degrés Fahrenheit"),
        "km/h": ("kilomètre par heure", "kilomètres par heure"),
        "m/s": ("mètre par seconde", "mètres par seconde"),
        "%": ("pour cent", "pour cent"),
    },
    "es": {
        "kg": ("kilogramo", "kilogramos"),
        "g": ("gramo", "gramos"),
        "km": ("kilómetro", "kilómetros"),
        "m": ("metro", "metros"),
        "cm": ("centímetro", "centímetros"),
        "mm": ("milímetro", "milímetros"),
        "mi": ("milla", "millas"),
        "ft": ("pie", "pies"),
        "h": ("hora", "horas"),
        "min": ("minuto", "minutos"),
        "s": ("segundo", "segundos"),
        "L": ("litro", "litros"),
        "mL": ("mililitro", "mililitros"),
        "°C": ("grado Celsius", "grados Celsius"),
        "°F": ("grado Fahrenheit", "grados Fahrenheit"),
        "km/h": ("kilómetro por hora", "kilómetros por hora"),
        "m/s": ("metro por segundo", "metros por segundo"),
        "%": ("por ciento", "por ciento"),
    },
}
_ABBREVIATIONS = {
    "en": {
        "Mr.": "Mister",
        "Mrs.": "Missus",
        "Ms.": "Miz",
        "Dr.": "Doctor",
        "Prof.": "Professor",
        "e.g.": "for example",
        "i.e.": "that is",
        "etc.": "et cetera",
        "approx.": "approximately",
    },
    "fr": {"M.": "Monsieur", "Mme": "Madame", "Dr.": "Docteur", "etc.": "et cetera"},
    "es": {
        "Sr.": "Señor",
        "Sra.": "Señora",
        "Dr.": "Doctor",
        "Dra.": "Doctora",
        "etc.": "etcétera",
    },
}
_FEMININE_UNITS = {"fr": {"h", "min", "s"}, "es": {"h", "mi"}}
_SIGN = r"[+\-\N{MINUS SIGN}]"
_NUMBER = rf"{_SIGN}?[0-9]+(?:(?:[.,][0-9]+)|(?:[ \u00a0\u202f][0-9]{{3}}(?![0-9])))*"
_DATE_ARTICLES = {"en-GB": "the", "fr-FR": "le", "es-ES": "el"}
_CURRENCY = r"[$€£]|USD|EUR|GBP"
_UNITS = "|".join(
    re.escape(unit) for unit in sorted(_UNIT_NAMES["en"], key=len, reverse=True)
)
_TOKEN = re.compile(
    r"(?<![\w/@+\-])(?<![0-9][.,:])(?:"
    r"(?P<date>[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}|[0-9]{1,2}/[0-9]{1,2}/[0-9]{2,4})"
    rf"|(?P<currency_sign>{_SIGN}?)(?P<before>{_CURRENCY})"
    rf"[ \u00a0\u202f]*(?P<amount>{_NUMBER})"
    rf"|(?P<quantity>{_NUMBER})[ \u00a0\u202f]*(?P<suffix>{_CURRENCY}|{_UNITS})"
    r"|(?P<identifier>\([0-9]{3}\)[ ]*[0-9]{3}-[0-9]{4}"
    r"|[0-9]+(?:[-/.:][0-9]+){2,}|[0-9]+[:/][0-9]+)"
    rf"|(?P<number>{_NUMBER})"
    r")(?![\w/@\-]|[.,:][0-9])",
)


@dataclass(frozen=True, slots=True)
class _Number:
    integer: int
    fraction: str
    sign: str = ""


def validate_spoken_locale(locale: str | None) -> None:
    if locale is not None and locale not in SPOKEN_LOCALES:
        raise ValidationError(
            f"spoken_locale must be one of {', '.join(SPOKEN_LOCALES)}"
        )


def expand_spoken_text(text: str, locale: str | None) -> str:
    """Speak recognized forms and leave source text and unrecognized forms intact."""
    if locale is None:
        return text
    validate_spoken_locale(locale)
    expanded = _TOKEN.sub(lambda match: _spoken_token(match, locale), text)
    for written, spoken in _ABBREVIATIONS[locale[:2]].items():
        expanded = re.sub(rf"(?<!\w){re.escape(written)}(?!\w)", spoken, expanded)
    return expanded


def _spoken_token(match: re.Match[str], locale: str) -> str:
    written_date = match.group("date")
    if isinstance(written_date, str) and written_date:
        spoken = _spoken_date(written_date, locale)
        article = _DATE_ARTICLES.get(locale)
        if spoken is not None and article is not None:
            preceding = match.string[max(0, match.start() - 12) : match.start()]
            if re.search(rf"(?<!\w){article}\s+$", preceding, re.IGNORECASE):
                spoken = spoken.removeprefix(f"{article} ")
        return spoken or written_date
    if match["identifier"]:
        return match[0]
    written_number = match["amount"] or match["quantity"] or match["number"]
    value = _parse_number((match["currency_sign"] or "") + written_number, locale)
    if value is None:
        return match[0]
    suffix = match["before"] or match["suffix"]
    if suffix is None:
        return _spoken_number(value, locale)
    if suffix in _CURRENCY_ALIASES or suffix in _CURRENCIES["en"]:
        return _spoken_currency(value, _CURRENCY_ALIASES.get(suffix, suffix), locale)
    return _spoken_quantity(value, suffix, locale)


def _parse_number(raw: str, locale: str) -> _Number | None:
    sign = raw[0] if raw.startswith(("+", "-", _MINUS)) else ""
    digits = raw[1:] if sign else raw
    separator = "." if locale.startswith("en") else ","
    whole, _, fraction = digits.partition(separator)
    grouping = _GROUPING[locale[:2]]
    pattern = rf"(?:[0-9]+|[0-9]{{1,3}}(?:{grouping}[0-9]{{3}})+)"
    if (
        re.fullmatch(pattern, whole) is None
        or (fraction and not fraction.isascii())
        or (fraction and not fraction.isdecimal())
    ):
        return None
    whole = re.sub(r"[^0-9]", "", whole)
    if len(whole) > _MAX_INTEGER_DIGITS or len(fraction) > _MAX_DECIMALS:
        return None
    return _Number(int(whole), fraction, "-" if sign == _MINUS else sign)


def _spoken_number(
    value: _Number, locale: str, *, noun: bool = False, feminine: bool = False
) -> str:
    language = locale[:2]
    number = cardinal(value.integer, locale)
    if noun and language == "es":
        number = spanish_apocope(number, feminine=feminine)
    if noun and language == "fr" and feminine and number.endswith(("un", " un")):
        number = number.removesuffix("un") + "une"
    if value.fraction:
        point = {"en": "point", "fr": "virgule", "es": "coma"}[language]
        decimals = " ".join(cardinal(int(digit), locale) for digit in value.fraction)
        number = f"{number} {point} {decimals}"
    signs = {
        "en": {"+": "plus", "-": "minus"},
        "fr": {"+": "plus", "-": "moins"},
        "es": {"+": "más", "-": "menos"},
    }
    sign = signs[language].get(value.sign, "")
    return f"{sign} {number}".lstrip()


def _spoken_quantity(value: _Number, unit: str, locale: str) -> str:
    language = locale[:2]
    names = _UNIT_NAMES[language][unit]
    name = names[0] if _singular(value, language) else names[1]
    if locale == "en-GB":
        name = name.replace("meter", "metre").replace("liter", "litre")
    number = _spoken_number(
        value,
        locale,
        noun=unit != "%",
        feminine=unit in _FEMININE_UNITS.get(language, set()),
    )
    return f"{number} {name}"


def _singular(value: _Number, language: str) -> bool:
    if language == "fr":
        return value.integer <= _ONE_OR_LESS
    return value.integer == 1 and not value.fraction.strip("0")


def _spoken_currency(value: _Number, currency: str, locale: str) -> str:
    language = locale[:2]
    major, majors, minor, minors = _CURRENCIES[language][currency]
    feminine = currency == "£" and language in {"es", "fr"}
    if len(value.fraction) > _CENT_DIGITS:
        return f"{_spoken_number(value, locale, noun=True, feminine=feminine)} {majors}"
    whole = _Number(value.integer, "", value.sign)
    amount = _spoken_number(whole, locale, noun=True, feminine=feminine)
    major_phrase = f"{amount} {major if _singular(whole, language) else majors}"
    cents = int(value.fraction.ljust(_CENT_DIGITS, "0"))
    if not cents:
        return major_phrase
    joined = {"en": "and", "fr": "et", "es": "y"}[language]
    cents_phrase = _spoken_number(_Number(cents, ""), locale, noun=True)
    return f"{major_phrase} {joined} {cents_phrase} {minor if cents == 1 else minors}"


def _spoken_date(written: str, locale: str) -> str | None:
    try:
        if "-" in written:
            result = date.fromisoformat(written)
        else:
            first, second, year = (int(part) for part in written.split("/"))
            if year < _FIRST_FOUR_DIGIT_SHORTHAND_YEAR:
                return None
            month, day = (first, second) if locale == "en-US" else (second, first)
            result = date(year, month, day)
    except ValueError:
        return None
    year, day = result.year, result.day
    month = _MONTHS[locale[:2]].split()[result.month - 1]
    if locale.startswith("en"):
        ordinal = _ORDINALS[day - 1]
        spoken_year = _english_year(year, locale)
        return (
            f"{month} {ordinal}, {spoken_year}"
            if locale == "en-US"
            else f"the {ordinal} of {month}, {spoken_year}"
        )
    ordinal = cardinal(day, locale)
    spoken_year = cardinal(year, locale)
    if locale == "fr-FR":
        return f"le {'premier' if day == 1 else ordinal} {month} {spoken_year}"
    return f"el {'primero' if day == 1 else ordinal} de {month} de {spoken_year}"


def _english_year(year: int, locale: str) -> str:
    if year in _ENGLISH_SPLIT_YEARS and year not in _ENGLISH_WHOLE_YEARS:
        century, rest = divmod(year, 100)
        ending = "hundred" if not rest else cardinal(rest, locale)
        if 0 < rest < _SINGLE_DIGIT:
            ending = "oh " + ending
        return f"{cardinal(century, locale)} {ending}"
    return cardinal(year, locale)
