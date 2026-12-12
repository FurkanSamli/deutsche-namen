"""Placeholders for a missing first name are removed from the city data."""
import pandas as pd

from clean_cities import PLACEHOLDERS, is_placeholder
from src.dataset import PROCESSED


def test_is_placeholder():
    names = pd.Series(["ohne", "Ohne", "Baby", "unbekannt", "Anna", "Ohnesorg"])
    assert is_placeholder(names).tolist() == [True, True, True, True, False, False]


def test_no_placeholder_in_the_first_names():
    first = pd.read_csv(PROCESSED / "first_names.csv", keep_default_na=False)
    assert not first["name"].str.lower().isin(PLACEHOLDERS).any()
