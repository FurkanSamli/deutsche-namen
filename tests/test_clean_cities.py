"""Placeholders for a missing first name are removed from the city data."""
import pandas as pd

from clean_cities import PLACEHOLDERS, is_placeholder


def test_is_placeholder():
    names = pd.Series(["ohne", "Ohne", "Baby", "unbekannt", "Anna", "Ohnesorg"])
    assert is_placeholder(names).tolist() == [True, True, True, True, False, False]

