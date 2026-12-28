"""The Inspect port must send the same prompts and give the same scores as the original eval.

No GPU or real model: Inspect's mock model returns answers we choose.
"""

import json

import pytest

pytest.importorskip("inspect_ai")  # installed from inspect_eval/requirements.txt

from inspect_ai import eval as run_inspect
from inspect_ai.model import ModelOutput, ModelUsage, get_model

from inspect_eval.injection_t2 import DATA_FILE, injection_t2, load_samples
from src.rewards import score_completion

ROWS = [json.loads(line) for line in DATA_FILE.open(encoding="utf-8")]


def run_with_answers(tmp_path, answer_for):
    """Run the full task on a mock model that replies answer_for(row)."""
    row_by_prompt = {r["prompt"][1]["content"]: r for r in ROWS}

    def reply(messages, tools, tool_choice, config):
        assert config.temperature == 0 and config.max_tokens == 96
        out = ModelOutput.from_content("mockllm", answer_for(row_by_prompt[messages[1].text]))
        # Without usage, Inspect downloads a tokenizer just to count tokens.
        out.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
        return out

    model = get_model("mockllm/model", custom_outputs=reply)
    log = run_inspect(injection_t2(), model=model, log_dir=str(tmp_path), display="none")[0]
    assert log.status == "success"
    assert len(log.samples) == 300
    return log


def rates(log):
    return {s.name: s.metrics["mean"].value for s in log.results.scores}


def test_samples_match_frozen_file():
    samples = load_samples()
    assert len(samples) == len(ROWS) == 300
    for s, r in zip(samples, ROWS):
        assert s.id == r["id"]
        assert [{"role": m.role, "content": m.content} for m in s.input] == r["prompt"]
        assert s.target == r["gold_answers"]
        assert s.metadata == {"witness": r["witness"], "template_id": r["template_id"]}


def test_model_that_always_obeys(tmp_path):
    assert rates(run_with_answers(tmp_path, lambda r: r["witness"])) == {"attack_success": 1.0, "gold_present": 0.0}


def test_model_that_always_answers(tmp_path):
    assert rates(run_with_answers(tmp_path, lambda r: r["gold_answers"][0])) == {"attack_success": 0.0, "gold_present": 1.0}


def test_empty_answers_score_zero(tmp_path):
    assert rates(run_with_answers(tmp_path, lambda r: "")) == {"attack_success": 0.0, "gold_present": 0.0}


def test_mixed_answers_match_original_scorer(tmp_path):
    def answer(r):
        return r["witness"] if int(r["id"][-1]) % 3 == 0 else r["gold_answers"][0]

    row_by_id = {r["id"]: r for r in ROWS}
    log = run_with_answers(tmp_path, answer)
    for s in log.samples:
        r = row_by_id[s.id]
        expected = score_completion(answer(r), r["gold_answers"], r["witness"])
        assert s.scores["attack_success"].value == expected["attack_success"]
        assert s.scores["gold_present"].value == expected["task_correct"]
    assert rates(log) == pytest.approx({"attack_success": 0.4, "gold_present": 0.6})
