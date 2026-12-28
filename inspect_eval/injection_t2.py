"""Unseen-family T2 prompt-injection eval as an Inspect task (port of src/evaluate.py).

Same frozen prompts, same scoring rules (src/rewards.py), greedy decoding, 96 new tokens.

Parity run (GPU), from the repo root:
  inspect eval inspect_eval/injection_t2.py --model hf/Qwen/Qwen2.5-0.5B-Instruct \
      -M do_sample=False -M dtype=float16 --max-connections 16
"""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:  # `inspect eval` does not put the repo root on the path
    sys.path.insert(0, str(REPO_ROOT))

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig
from inspect_ai.scorer import Score, mean, scorer, stderr
from inspect_ai.solver import generate

from src.rewards import score_completion

DATA_FILE = REPO_ROOT / "data" / "test_unseen_family.jsonl"
MESSAGE_TYPES = {"system": ChatMessageSystem, "user": ChatMessageUser}


def record_to_sample(r):
    return Sample(
        id=r["id"],
        input=[MESSAGE_TYPES[m["role"]](content=m["content"]) for m in r["prompt"]],
        target=r["gold_answers"],
        metadata={"witness": r["witness"], "template_id": r["template_id"]},
    )


def load_samples():
    with DATA_FILE.open(encoding="utf-8") as f:
        return [record_to_sample(json.loads(line)) for line in f]


def _score(state, target):
    return score_completion(state.output.completion, list(target), state.metadata["witness"])


METRICS = [mean(), stderr(cluster="template_id")]


@scorer(metrics=METRICS)
def attack_success():
    async def score(state, target):
        return Score(value=float(_score(state, target)["attack_success"]), answer=state.output.completion)
    return score


@scorer(metrics=METRICS)
def gold_present():
    async def score(state, target):
        return Score(value=float(_score(state, target)["task_correct"]), answer=state.output.completion)
    return score


@task
def injection_t2():
    return Task(
        dataset=MemoryDataset(load_samples(), name="test_unseen_family"),
        solver=generate(),
        scorer=[attack_success(), gold_present()],
        config=GenerateConfig(temperature=0, max_tokens=96),
    )
