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


from PIL import Image  # noqa: E402

import torch  # noqa: E402
from model.birdcrop import COCO_BIRD, crop, find_bird  # noqa: E402


def test_crop_without_box_returns_whole_photo():
    im = Image.new("RGB", (500, 300))
    assert crop(im, None).size == (500, 300)


def test_crop_is_square_with_margin_and_stays_inside():
    im = Image.new("RGB", (500, 300))
    out = crop(im, (200, 100, 260, 140, 0.9))  # 60 x 40 box
    assert out.size[0] == out.size[1] == 90  # 60 * (1 + 2 * 0.25)


def test_crop_near_edge_is_shifted_not_cut():
    im = Image.new("RGB", (500, 300))
    out = crop(im, (480, 280, 500, 300, 0.9))  # tiny box in the corner -> 64 px minimum
    assert out.size == (64, 64)


def test_crop_never_larger_than_photo():
    im = Image.new("RGB", (500, 300))
    out = crop(im, (0, 0, 500, 300, 0.9))
    assert out.size[0] <= 500 and out.size[1] <= 300


class FakeDetector:
    """Returns one bird box with a fixed score (or nothing) and counts its calls."""

    def __init__(self, score):
        self.score, self.calls = score, 0

    def __call__(self, tensors):
        self.calls += 1
        if self.score is None:
            return [{"labels": torch.zeros(0, dtype=torch.long), "scores": torch.zeros(0), "boxes": torch.zeros(0, 4)}]
        return [{"labels": torch.tensor([COCO_BIRD]), "scores": torch.tensor([self.score]),
                 "boxes": torch.tensor([[1.0, 2.0, 3.0, 4.0]])}]


@pytest.mark.parametrize("fast_score, slow_runs, expected", [
    (0.9, 0, 0.9),   # MobileNet sure: the slow detector is skipped
    (0.5, 1, 0.8),   # MobileNet unsure: the slow detector's box wins
    (None, 1, 0.8),  # MobileNet found nothing
])
def test_find_bird_falls_back_to_slow_detector(fast_score, slow_runs, expected):
    fast, slow = FakeDetector(fast_score), FakeDetector(0.8)
    box = find_bird(fast, slow, Image.new("RGB", (50, 40)))
    assert slow.calls == slow_runs and box[4] == pytest.approx(expected)


SPLITS = Path(__file__).resolve().parents[1] / "data" / "processed" / "splits.csv"


@pytest.mark.skipif(not SPLITS.exists(), reason="splits.csv not built yet")
def test_committed_split_has_no_leakage():
    df = pd.read_csv(SPLITS)
    assert df["photo_id"].is_unique, "a photo appears twice"
    assert df.groupby("observation_id")["split"].nunique().max() == 1, "an observation spans two splits"
    assert (df.groupby("taxon_id")["split"].nunique() == 3).all(), "a species is missing from a split"


def tiny_bioclip_classifier():
    open_clip = pytest.importorskip("open_clip")
    import torch

    from model.finetune_bioclip import Classifier

    visual = open_clip.transformer.VisionTransformer(image_size=32, patch_size=16, width=64, layers=3, heads=2,
                                                     mlp_ratio=2.0, output_dim=16)
    return Classifier(visual, torch.randn(5, 16), torch.zeros(5))


def test_layer_decay_groups_cover_every_parameter_once():
    from model.finetune_bioclip import param_groups

    model = tiny_bioclip_classifier()
    groups = param_groups(model, lr=1e-4, head_lr=1e-3, decay=0.5, wd=0.05)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    lrs = {id(p): g["lr"] for g in groups for p in g["params"]}
    assert lrs[id(model.head.weight)] == 1e-3
    assert lrs[id(model.visual.proj)] == 1e-4  # top of the encoder gets the full rate
    assert lrs[id(model.visual.conv1.weight)] == pytest.approx(1e-4 * 0.5**4)  # 3 blocks + embedding


def test_wise_ft_blend_endpoints():
    from model.finetune_bioclip import blend

    a, b = tiny_bioclip_classifier().state_dict(), tiny_bioclip_classifier().state_dict()
    for k in a:
        assert (blend(a, b, 0.0)[k] == a[k]).all() and (blend(a, b, 1.0)[k] == b[k]).all()


def test_temperature_fit_recovers_known_temperature():
    pytest.importorskip("open_clip")
    from model.analyze_final import fit_temperature

    rng = np.random.default_rng(0)
    true_logits = rng.normal(0, 3, (4000, 10))
    p = np.exp(true_logits - true_logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    y = np.array([rng.choice(10, p=row) for row in p])
    # a model whose logits are half as sharp as the truth should get T = 0.5
    assert fit_temperature(true_logits / 2, y) == pytest.approx(0.5, rel=0.1)


def test_cluster_bootstrap_keeps_observations_together():
    pytest.importorskip("open_clip")
    from model.analyze_final import cluster_bootstrap

    a = np.array([1.0, 1.0, 0.0, 0.0])
    groups = np.array([1, 1, 2, 2])  # two sightings, each all right or all wrong
    ci = cluster_bootstrap(a, a, groups, n=500)
    assert ci["diff"] == [0.0, 0.0]
    assert ci["a"][0] == 0.0 and ci["a"][1] == 1.0  # resampling whole sightings: 0, 0.5 or 1


def test_whole_sentences_skips_abbreviations():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    from text import whole_sentences

    kelp = ("The kelp gull is a gull of the Southern Hemisphere. The nominate L. d. dominicanus is found "
            "around South America (e.g. Chile) and New Zealand. L. d. vetula is found in Africa and has dark eyes.")
    out = whole_sentences(kelp, 160)
    assert out.endswith("New Zealand.")  # not cut at "L. d." or "e.g."
    assert whole_sentences("Named by Stephen C. Lougheed in 1999. More text follows here", 40) == \
        "Named by Stephen C. Lougheed in 1999."


def test_both_languages_have_the_same_text():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    from i18n import TEXT, pick_language

    es, en = TEXT["es"], TEXT["en"]
    assert es.keys() == en.keys()
    assert len(es["months"]) == len(en["months"]) == 12
    assert es["status"].keys() == en["status"].keys()
    assert pick_language("es-CL,es;q=0.9,en;q=0.8") == "es"
    assert pick_language("en-US,en;q=0.9") == "en"
    assert pick_language("de-DE,es;q=0.5") == "es"
    assert pick_language(None) == "en"


def test_avesdechile_match():
    from data.avesdechile_links import match, parse_index

    page = ('<a href = "253.htm"><b>Milvago chimango</b></a><br><a href = "186.htm"><b>Zonotrichia capensis</b></a>'
            '<a href = "074.htm"><b>Troglodytes aedon</b></a><a href = "053.htm"><b>Tachycineta leucopyga (meyeni)</b></a>')
    index = parse_index(page)
    site = "https://www.avesdechile.cl/"
    assert match("Zonotrichia capensis", index) == site + "186.htm"  # same name
    assert match("Daptrius chimango", index) == site + "253.htm"  # genus changed
    assert match("Tachycineta leucopyga", index) == site + "053.htm"  # parenthesised synonym dropped
    assert match("Troglodytes musculus", index) == site + "074.htm"  # split species: alias
    assert match("Turdus falcklandii", index) == ""
