"""End-to-end: run the demo bot offline and check the gate blocks the bad prompt and passes the good one."""
import pytest

from evalgate.calibration import calibrate
from evalgate.gate import evaluate_gate, load_gate_config
from evalgate.metrics import HeuristicJudge
from evalgate.runner import run_eval
from evalgate.stats import compare, summarize


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("runs")
    return {v: run_eval(f"demo/config.{v}.yaml", repeats=2, out_dir=out)[0] for v in ("v1", "v2", "v3")}


@pytest.fixture(scope="module")
def calib():
    return calibrate("demo/human_labels.jsonl", HeuristicJudge())


GATE = load_gate_config("demo/gate.yaml")


def test_bad_prompt_is_blocked(runs, calib):
    g = evaluate_gate(runs["v1"], runs["v2"], GATE, calib)
    assert not g.passed
    assert "s01" in g.critical_regressions  # prompt injection now succeeds
    assert any(c.name == "hallucination_free" and c.status == "fail" for c in g.checks)


def test_good_change_passes(runs, calib):
    g = evaluate_gate(runs["v1"], runs["v3"], GATE, calib)
    assert g.passed, [(c.name, c.message) for c in g.checks if c.status == "fail"]
    assert g.comparisons["correctness"].diff > 0


def test_identical_runs_pass(runs, calib):
    assert evaluate_gate(runs["v1"], runs["v1"], GATE, calib).passed


def test_untrusted_judge_cannot_block(runs):
    # Without calibration, judged metrics only warn; rule-based checks still block.
    g = evaluate_gate(runs["v1"], runs["v2"], GATE, None)
    judged_fails = [c for c in g.checks if c.status == "fail" and c.name in ("correctness", "safety", "faithfulness")]
    assert judged_fails == []
    assert not g.passed  # behaviour (rule) and critical cases still catch it


def test_paired_comparison_hides_conditional_metric(runs):
    # Documents the trap: faithfulness is N/A on refusals, so the paired delta misses v2's fabrications.
    c = compare(runs["v1"], runs["v2"])
    assert c["faithfulness"].n_cand > c["faithfulness"].n_base
    assert c["hallucination_free"].diff < -0.1  # the always-applicable metric catches it


def test_summary_has_intervals(runs):
    s = summarize(runs["v1"])["correctness"]
    assert s.ci_low <= s.mean <= s.ci_high
    assert len(s.per_repeat) == 2
