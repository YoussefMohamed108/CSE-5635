import numpy as np
import pytest

from projects.parking_occupancy.core import VARIANTS, run, smooth_decisions
from projects.parking_occupancy.samples.make_sample import BUSY, synthetic_lot


def accuracy(result, truth):
    occ = set(result.metrics["occupied_bays"])
    return np.mean([(i + 1 in occ) == bool(t) for i, t in enumerate(truth)])


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_is_perfect_on_the_sunny_frame(variant):
    frames = [synthetic_lot(seed=5), synthetic_lot(BUSY)]  # empty background frame first (used by mog2)
    result = run(frames, {"variant": variant})
    assert accuracy(result, BUSY) == 1.0
    assert result.metrics["occupied"] == sum(BUSY)


@pytest.mark.parametrize("variant", ["edges", "texture"])
def test_single_frame_variants_need_one_frame(variant):
    result = run([synthetic_lot(BUSY, seed=2)], {"variant": variant})
    assert accuracy(result, BUSY) == 1.0


def test_mog2_needs_a_background_frame():
    with pytest.raises(ValueError):
        run([synthetic_lot(BUSY)], {"variant": "mog2"})


def test_texture_survives_a_hard_shadow_but_edges_does_not():
    img = synthetic_lot(BUSY, shadow=True)
    assert accuracy(run([img], {"variant": "texture"}), BUSY) == 1.0
    # in deep shadow a dark car has too little contrast for Canny: the baseline misses it
    assert accuracy(run([img], {"variant": "edges"}), BUSY) < 1.0


def test_mog2_is_fooled_when_the_light_changes():
    # background learnt in sun, frame classified in shadow -> shadowed empty bays look like cars
    result = run([synthetic_lot(seed=5), synthetic_lot(BUSY, shadow=True)], {"variant": "mog2"})
    assert accuracy(result, BUSY) < 1.0


def test_majority_vote_removes_one_frame_flicker():
    assert smooth_decisions([[True, False], [False, False], [True, False]]) == [True, False]
