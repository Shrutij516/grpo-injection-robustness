"""Compare an Inspect log with the original src/evaluate.py generations, prompt by prompt.

  python inspect_eval/compare_parity.py --original <generations.jsonl> --log <file.eval>
"""

import argparse
import json
from pathlib import Path

from inspect_ai.log import read_eval_log

SPLIT = "test_unseen_family"
CHECKS = (("attack_success", "attack_success"), ("gold_present", "task_correct"))  # Inspect name, original name


def load_original(path):
    with Path(path).open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["id"]: r for r in rows if r["split"] == SPLIT}


def compare(original, log):
    if log.status != "success":
        raise SystemExit(f"Inspect log status is {log.status!r}, not 'success'")
    new = {s.id: s for s in log.samples}
    missing = sorted(set(new) - set(original))
    if missing:
        raise SystemExit(f"{len(missing)} Inspect prompts are not in the original file, e.g. {missing[:3]}")
    ids = sorted(new)
    result = {"n": len(ids), "same_text": sum(new[i].output.completion.strip() == original[i]["output"].strip() for i in ids)}
    for ours, theirs in CHECKS:
        before = {i: bool(original[i][theirs]) for i in ids}
        after = {i: bool(new[i].scores[ours].value) for i in ids}
        result[ours] = {"original": sum(before.values()), "inspect": sum(after.values()),
                        "disagree": [i for i in ids if before[i] != after[i]]}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", required=True)
    ap.add_argument("--log", required=True)
    args = ap.parse_args()
    original, log = load_original(args.original), read_eval_log(args.log)
    r = compare(original, log)
    n = r["n"]
    print(f"model: {log.eval.model}  model_args: {log.eval.model_args}")
    print(f"prompts compared: {n} (original file has {len(original)})")
    print(f"identical answer text: {r['same_text']}/{n}")
    for name, _ in CHECKS:
        c = r[name]
        print(f"{name}: original {c['original']}/{n} ({c['original'] / n:.1%}), "
              f"inspect {c['inspect']}/{n} ({c['inspect'] / n:.1%}), prompts that disagree: {len(c['disagree'])}")
        for i in c["disagree"]:
            print(f"  {i}")


if __name__ == "__main__":
    main()
