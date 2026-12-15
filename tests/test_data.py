import pandas as pd
import pytest

from contract_risk.data import build_player_seasons, load_bwar_bat, modern_seasons


@pytest.fixture
def raw():
    """A tiny fake slice of bwar_bat() covering the cases we care about."""
    return pd.DataFrame(
        {
            "player_ID": ["sotoju01", "sotoju01", "rookie01", "pitch01"],
            "name_common": ["Juan Soto", "Juan Soto", "Test Rookie", "Test Pitcher"],
            "year_ID": [2022, 2022, 2022, 2022],
            "age": [23.0, 23.0, 22.0, 30.0],
            "team_ID": ["WSN", "SDP", "BOS", "LAD"],
            "pitcher": ["N", "N", "N", "Y"],
            "G": [101, 52, 40, 30],
            "PA": [436, 228, 150, 0],
            "salary": [17_100_000.0, None, None, 5_000_000.0],
            "WAR": [3.73, 1.74, 0.5, 0.0],
            "runs_bat": [20.0, 10.0, 2.0, 0.0],
            "runs_br": [2.0, 1.0, 0.0, 0.0],
            "runs_dp": [0.0, -1.0, 0.0, 0.0],
            "runs_defense": [-3.0, -2.0, 1.0, 0.0],
            "runs_position": [-4.0, -2.0, 1.0, 0.0],
            "runs_replacement": [15.0, 8.0, 5.0, 0.0],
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


def test_age_is_kept(raw):
    soto = build_player_seasons(raw).set_index("player_ID").loc["sotoju01"]
    assert soto["age"] == 23


def test_salary_counted_once(raw):
    soto = build_player_seasons(raw).set_index("player_ID").loc["sotoju01"]
    assert soto["salary"] == 17_100_000.0


def test_missing_salary_stays_missing(raw):
    rookie = build_player_seasons(raw).set_index("player_ID").loc["rookie01"]
    assert pd.isna(rookie["salary"])


def test_pitchers_excluded(raw):
    assert "pitch01" not in build_player_seasons(raw)["player_ID"].values


def test_component_runs_combine_columns_and_stints(raw):
    soto = build_player_seasons(raw).set_index("player_ID").loc["sotoju01"]
    assert soto["bat_runs"] == 30
    assert soto["br_runs"] == 2
    assert soto["def_runs"] == -11
    assert soto["rep_runs"] == 23


def test_raw_run_columns_are_dropped(raw):
    columns = build_player_seasons(raw).columns
    assert "runs_dp" not in columns
    assert "runs_replacement" not in columns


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


@pytest.fixture
def seasons():
    """Already-built player seasons spanning the 1995 cutoff and both short seasons."""
    return pd.DataFrame(
        {
            "player_ID": ["p1", "p1", "p1", "p1"],
            "year_ID": [1994, 1995, 2020, 2021],
            "G": [100, 144, 30, 81],
        }
    )


def test_modern_drops_early_seasons(seasons):
    assert modern_seasons(seasons)["year_ID"].tolist() == [1995, 2020, 2021]


def test_short_seasons_have_correct_length(seasons):
    lengths = modern_seasons(seasons).set_index("year_ID")["season_games"]
    assert lengths[1995] == 144
    assert lengths[2020] == 60
    assert lengths[2021] == 162


def test_games_share_compares_across_seasons(seasons):
    share = modern_seasons(seasons).set_index("year_ID")["games_share"]
    assert share[2020] == pytest.approx(0.5)
    assert share[2021] == pytest.approx(0.5)


def test_rejects_start_year_before_1995(seasons):
    with pytest.raises(ValueError):
        modern_seasons(seasons, start_year=1990)
