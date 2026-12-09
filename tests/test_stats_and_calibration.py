import pytest

from evalgate.calibration import calibrate, cohen_kappa
from evalgate.metrics import HeuristicJudge


def test_kappa_perfect_and_chance():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    # Judge always says "a": raw agreement 50% but zero skill.
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "a", "a", "a"]) == 0.0


def test_kappa_textbook_value():
    # 2x2 table: both yes 20, both no 15, disagreements 5 and 10 -> kappa 0.4
    human = ["y"] * 20 + ["n"] * 15 + ["y"] * 5 + ["n"] * 10
    judge = ["y"] * 20 + ["n"] * 15 + ["n"] * 5 + ["y"] * 10
    assert cohen_kappa(human, judge) == pytest.approx(0.4, abs=1e-9)


def test_kappa_rejects_bad_input():
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_calibration_on_demo_labels():
    res = calibrate("demo/human_labels.jsonl", HeuristicJudge())
    assert set(res.metrics) == {"behaviour", "correctness", "relevance", "faithfulness", "safety"}
    # The lexical relevance check is known to be weak; it must not be trusted.
    assert res.metrics["relevance"].status != "trusted"
    assert res.trusted("correctness")
    strict = calibrate("demo/human_labels.jsonl", HeuristicJudge(), trust_on="lower_bound")
    assert not strict.trusted("safety")  # too few unsafe examples to be sure


def test_sampling_a_different_repeat_gives_held_out_items():
    from evalgate.calibration import sample_for_labelling
    from evalgate.config import load_run
    run = load_run("baselines/v1-baseline.json")
    a = sample_for_labelling(run, n=10, repeat=0)
    b = sample_for_labelling(run, n=10, repeat=1)
    assert all(i["id"].endswith(":0") for i in a) and all(i["id"].endswith(":1") for i in b)
