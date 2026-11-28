import pandas as pd
import pytest

from contract_risk.data import build_player_seasons, load_bwar_bat


@pytest.fixture
def raw():
    """A tiny fake slice of bwar_bat() covering the cases we care about."""
    return pd.DataFrame(
        {
            "player_ID": ["sotoju01", "sotoju01", "rookie01", "pitch01"],
            "name_common": ["Juan Soto", "Juan Soto", "Test Rookie", "Test Pitcher"],
            "year_ID": [2022, 2022, 2022, 2022],
            "team_ID": ["WSN", "SDP", "BOS", "LAD"],
            "pitcher": ["N", "N", "N", "Y"],
            "G": [101, 52, 40, 30],
            "PA": [436, 228, 150, 0],
            "salary": [17_100_000.0, None, None, 5_000_000.0],
            "WAR": [3.73, 1.74, 0.5, 0.0],
        }
    )


def test_one_row_per_player_season(raw):
    assert len(build_player_seasons(raw)) == 2


def test_stints_are_summed(raw):
    soto = build_player_seasons(raw).set_index("player_ID").loc["sotoju01"]
    assert soto["G"] == 153
    assert soto["PA"] == 664
    assert soto["WAR"] == pytest.approx(5.47)
    assert soto["n_teams"] == 2


def test_salary_counted_once(raw):
    soto = build_player_seasons(raw).set_index("player_ID").loc["sotoju01"]
    assert soto["salary"] == 17_100_000.0


def test_missing_salary_stays_missing(raw):
    rookie = build_player_seasons(raw).set_index("player_ID").loc["rookie01"]
    assert pd.isna(rookie["salary"])


def test_pitchers_excluded(raw):
    assert "pitch01" not in build_player_seasons(raw)["player_ID"].values


def make_fake_fetch():
    """A stand-in for bwar_bat() that counts how many times it's called."""
    calls = []

    def fetch():
        calls.append(1)
        return pd.DataFrame({"player_ID": ["sotoju01"], "year_ID": [2022], "WAR": [5.47]})

    return fetch, calls


def test_first_load_downloads_and_saves(tmp_path):
    fetch, calls = make_fake_fetch()
    df = load_bwar_bat(cache_dir=tmp_path, fetch=fetch)
    assert len(calls) == 1
    assert (tmp_path / "bwar_bat.parquet").exists()
    assert df["WAR"].iloc[0] == pytest.approx(5.47)


def test_second_load_uses_cache(tmp_path):
    fetch, calls = make_fake_fetch()
    load_bwar_bat(cache_dir=tmp_path, fetch=fetch)
    df = load_bwar_bat(cache_dir=tmp_path, fetch=fetch)
    assert len(calls) == 1
    assert df["player_ID"].iloc[0] == "sotoju01"


def test_refresh_downloads_again(tmp_path):
    fetch, calls = make_fake_fetch()
    load_bwar_bat(cache_dir=tmp_path, fetch=fetch)
    load_bwar_bat(cache_dir=tmp_path, fetch=fetch, refresh=True)
    assert len(calls) == 2
