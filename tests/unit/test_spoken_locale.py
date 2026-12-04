from __future__ import annotations

import pytest

from yakbox.errors import ValidationError
from yakbox.speech.spoken_locale import expand_spoken_text


@pytest.mark.parametrize(
    ("locale", "written", "spoken"),
    [
        (
            "en-US",
            "Dr. Vale paid $1,234.56 on 07/15/2026 for 2.5 kg.",
            "Doctor Vale paid one thousand two hundred thirty-four dollars "
            "and fifty-six cents on July fifteenth, twenty twenty-six "
            "for two point five kilograms.",
        ),
        (
            "en-GB",
            "The 15/07/2026 delivery took 101 min over 1,002 m and cost £1.20.",
            (
                "The fifteenth of July, twenty twenty-six delivery took one hundred "
                "and one minutes over one thousand and two metres and cost one pound "
                "and twenty pence."
            ),
        ),
        (
            "fr-FR",
            "Il a payé 1 234,56 € le 15/07/2026 et a parcouru 2,5 km.",
            "Il a payé mille deux cent trente-quatre euros et cinquante-six centimes "
            "le quinze juillet deux mille vingt-six et a parcouru deux virgule cinq "
            "kilomètres.",
        ),
        (
            "es-ES",
            "El Dr. Vale pagó 1.234,56 € el 15/07/2026 a 50 km/h.",
            "El Doctor Vale pagó mil doscientos treinta y cuatro euros y cincuenta "
            "y seis "
            "céntimos el quince de julio de dos mil veintiséis a cincuenta kilómetros "
            "por hora.",
        ),
        (
            "en-US",
            "Versions v2.4.8 and ISBN 978-1-4028-9462-6. Bad date 02/30/2026.",
            "Versions v2.4.8 and ISBN 978-1-4028-9462-6. Bad date 02/30/2026.",
        ),
        (
            "en-US",
            "+5 °C, \N{MINUS SIGN}5 °C, and +$1.20.",
            "plus five degrees Celsius, minus five degrees Celsius, "
            "and plus one dollar and twenty cents.",
        ),
        (
            "fr-FR",
            "+10 %",
            "plus dix pour cent",
        ),
        (
            "es-ES",
            "+10 %",
            "más diez por ciento",
        ),
        (
            "en-US",
            "-$0.05 and -7 °C.",
            "minus zero dollars and five cents and minus seven degrees Celsius.",
        ),
    ],
)
def test_spoken_expansion(locale: str, written: str, spoken: str) -> None:
    assert expand_spoken_text(written, locale) == spoken


def test_spoken_expansion_is_opt_in_and_validates_locale() -> None:
    assert expand_spoken_text("42 kg", None) == "42 kg"
    with pytest.raises(ValidationError, match="spoken_locale"):
        expand_spoken_text("42 kg", "en-INVALID")
