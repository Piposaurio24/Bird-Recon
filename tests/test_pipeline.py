import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data.make_splits import assign_splits  # noqa: E402
from model.prior import LocationPrior, season  # noqa: E402


def photos(n_species=3, n_obs=40, photos_per_obs=2):
    rows = []
    for t in range(n_species):
        for o in range(n_obs):
            for _ in range(photos_per_obs):
                rows.append({"taxon_id": 100 + t, "observation_id": t * 1000 + o})
    return pd.DataFrame(rows)


def test_observation_never_crosses_splits():
    df = photos()
    df["split"] = assign_splits(df)
    assert df.groupby("observation_id")["split"].nunique().max() == 1


def test_split_proportions_per_species():
    df = photos(n_obs=100, photos_per_obs=1)
    df["split"] = assign_splits(df)
    for _, g in df.groupby("taxon_id"):
        counts = g["split"].value_counts()
        assert counts["train"] == 70 and counts["val"] == 15 and counts["test"] == 15


def test_split_is_reproducible_and_order_independent():
    df = photos()
    a = assign_splits(df)
    shuffled = df.sample(frac=1, random_state=0)
    b = assign_splits(shuffled).reindex(df.index)
    assert (a == b).all()


@pytest.mark.parametrize("month,expected", [(12, 0), (1, 0), (2, 0), (3, 1), (6, 2), (9, 3), (11, 3)])
def test_southern_hemisphere_seasons(month, expected):
    assert season(month) == expected


def prior_fixture():
    # Species 1 only in the north (-20), species 2 only in the south (-50).
    frame = pd.DataFrame(
        {
            "observation_id": range(20),
            "taxon_id": [1] * 10 + [2] * 10,
            "lat": [-20.0] * 10 + [-50.0] * 10,
            "month": [1] * 20,
        }
    )
    return LocationPrior.fit(frame, [1, 2])


def test_prior_prefers_local_species_and_sums_to_one():
    prior = prior_fixture()
    north, south = prior.probs(-20.0, 1), prior.probs(-50.0, 1)
    assert north[0] > 0.8 and south[1] > 0.8
    assert np.isclose(north.sum(), 1) and np.isclose(south.sum(), 1)


def test_prior_backs_off_to_uniform_without_location():
    prior = prior_fixture()
    assert np.allclose(prior.probs(None, 1), [0.5, 0.5])
    assert np.allclose(prior.probs(-35.0, 1), [0.5, 0.5])  # a band with no data


def test_prior_json_round_trip():
    prior = prior_fixture()
    again = LocationPrior.from_json(prior.to_json())
    assert np.allclose(prior.probs(-20.0, 7), again.probs(-20.0, 7))
