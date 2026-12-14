import numpy as np
import pytest

from projects.bubble_sheet_grader.core import VARIANTS, fill_ratios, item_analysis, read_answers, rectify, run
from projects.bubble_sheet_grader.core import DEFAULT_PARAMS
from projects.bubble_sheet_grader.samples.make_sample import fill_sheet, photograph, synthetic_sheet
from projects.bubble_sheet_grader.template import CHOICES, DEFAULT_KEY, N_QUESTIONS


def _expected_score(answers):
    return sum(a == k for a, k in zip(answers, DEFAULT_KEY))


@pytest.mark.parametrize("seed", range(5))
def test_every_bubble_is_read_correctly(seed):
    img, answers = synthetic_sheet(seed=seed, tilt=1.5)
    sheet, _ = rectify(img)
    read, _ = read_answers(fill_ratios(sheet), DEFAULT_PARAMS, strict=False)
    assert read == answers  # 150 bubbles per sheet, per-bubble accuracy 100% on synthetic photos


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_scores_a_clean_sheet(variant):
    img, answers = synthetic_sheet(seed=0)
    result = run([img], {"variant": variant})
    labels = [label for label, _ in result.images]
    assert "Graded sheet" in labels
    assert result.metrics["score"] == f"{_expected_score(answers)}/{N_QUESTIONS}"


def test_review_flags_double_and_faint_marks_that_standard_guesses():
    img, answers = synthetic_sheet(seed=1, faint={3: "C"}, double={7: "A", 20: "E"})
    review = run([img], {"variant": "review"}).metrics
    assert review["double_marks"] == "Q8, Q21"
    assert review["faint_marks"] == "Q4"
    standard = run([img], {"variant": "standard"}).metrics
    # standard silently picks one bubble for each ambiguous question; review scores none of them
    assert int(standard["score"].split("/")[0]) > int(review["score"].split("/")[0])


def test_blank_question_is_not_an_answer():
    answers = list(DEFAULT_KEY)
    answers[0] = ""
    sheet, _ = rectify(photograph(fill_sheet(answers), seed=3))
    read, status = read_answers(fill_ratios(sheet), DEFAULT_PARAMS, strict=True)
    assert read[0] == "" and status[0] == "blank"
    assert read[1:] == answers[1:]


def test_analytics_matches_ground_truth_on_a_batch():
    batch = [synthetic_sheet(skill=s, seed=i) for i, s in enumerate(np.linspace(0.4, 0.95, 8))]
    images = [img for img, _ in batch]
    truth = item_analysis([a for _, a in batch], DEFAULT_KEY)
    result = run(images, {"variant": "analytics"})
    assert result.images[0][0] == "Item analysis heat-map"
    assert result.metrics["sheets"] == 8
    scores = [int(s) for s in result.metrics["scores"].split(", ")]
    assert scores == [_expected_score(a) for _, a in batch]
    hardest = int(result.metrics["hardest_questions"].split(",")[0].split()[0][1:]) - 1
    assert truth["facility"][hardest] == truth["facility"].min()


def test_item_analysis_definitions():
    key = DEFAULT_KEY
    strong = list(key)
    weak = [CHOICES[(CHOICES.index(k) + 1) % 5] for k in key]
    ia = item_analysis([strong, strong, weak, weak], key)
    assert np.allclose(ia["facility"], 0.5)
    assert np.allclose(ia["discrimination"], 1.0)  # every question separates the groups perfectly
    assert np.allclose(ia["share"].sum(axis=1), 1.0)


def test_missing_marker_gives_clear_error():
    img, _ = synthetic_sheet(seed=0)
    img[:500, :500] = (60, 85, 110)  # cover the top-left corner with "desk"
    with pytest.raises(ValueError, match="corner markers"):
        run([img])


def test_bad_key_rejected():
    img, _ = synthetic_sheet(seed=0)
    with pytest.raises(ValueError):
        run([img], {"key": "ABC"})
