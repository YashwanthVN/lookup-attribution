import pandas as pd

from lookup.data.resolve import resolve
from lookup.data.universe import clean_name, load_universe


def test_clean_name():
    assert clean_name("Ola Electric Mobility Ltd.") == "Ola Electric Mobility"
    assert clean_name("Life Insurance Corporation of India") == "Life Insurance Corporation of India"


def test_resolve_falls_back_to_bo():
    df = pd.DataFrame({"close": [1.0]})
    r = resolve("FOO", lambda t: df if t == "FOO.BO" else pd.DataFrame())
    assert (r.stage, r.ticker) == ("bo", "FOO.BO")


def test_resolve_fails_cleanly():
    r = resolve("NOPE", lambda t: pd.DataFrame())
    assert r.stage == "failed" and r.ticker is None


def test_universe_drops_dummy(tmp_path):
    p = tmp_path / "u.csv"
    p.write_text(
        "Company Name,Industry,Symbol,Series,ISIN Code\n"
        "Dummy HEG Ltd.,Metals & Mining,DUMMYHEG,EQ,DUM545A01024\n"
        "HEG Ltd.,Capital Goods,HEG,BE,INE545A01024\n",
        encoding="utf-8",
    )
    assert list(load_universe(str(p))["symbol"]) == ["HEG"]