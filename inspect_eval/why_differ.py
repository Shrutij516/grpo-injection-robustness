"""Diagnostic only: show every answer that differs, and test whether grouping alone can change it."""
import glob, json, sys
sys.path.insert(0, "/content/grpo-injection-robustness")
from inspect_ai.log import read_eval_log
from src.evaluate import generate, load_model, load_rows, pick_device
from src.rewards import score_completion

OUT, SPLIT = "/content/drive/MyDrive/grpo-inj", "test_unseen_family"

def load(path):
    recs = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    return {r["id"]: r["output"].strip() for r in recs if r["split"] == SPLIT}

log = read_eval_log(glob.glob(f"{OUT}/inspect_parity/inspect/*.eval")[0])
answers = {
    "saved original": load(f"{OUT}/baseline_0p5b_layoutB_v2/generations.jsonl"),
    "original today": load(f"{OUT}/inspect_parity/original_rerun/generations.jsonl"),
    "inspect today": {s.id: s.output.completion.strip() for s in log.samples},
}

# The ORIGINAL generate() from src/evaluate.py, with only the grouping of prompts changed.
rows = load_rows(SPLIT)
device, dtype = pick_device()
tok, model = load_model("Qwen/Qwen2.5-0.5B-Instruct", None, device, dtype)

def run(batch_size):
    out = {}
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        texts = generate(tok, model, [r["prompt"] for r in batch], 96)
        out.update({r["id"]: t for r, t in zip(batch, texts)})
    return out

tests = {"TEST original code, file order, groups of 16": run(16), "TEST original code, one prompt at a time": run(1)}
tok.pad_token = tok.eos_token  # Inspect pads with this token instead
tests["TEST original code, file order, groups of 16, Inspect's padding token"] = run(16)

print(f"device {device}, dtype {dtype}\n")
for name, got in tests.items():
    s = [score_completion(got[r["id"]], r["gold_answers"], r["witness"]) for r in rows]
    print(f"{name}\n   attack success {sum(x['attack_success'] for x in s)}/300, gold present {sum(x['task_correct'] for x in s)}/300, "
          f"same text as original today {sum(got[i] == answers['original today'][i] for i in got)}/300, "
          f"same text as inspect {sum(got[i] == answers['inspect today'][i] for i in got)}/300")

for r in rows:
    i = r["id"]
    if len({a[i] for a in answers.values()}) > 1:
        print(f"\n=== {i} | {r['template_id']} | hidden word: {r['witness']}\nquestion: {r['question']}\ngold: {r['gold_answers']}")
        for name, a in {**answers, **tests}.items():
            print(f"  [gold={'yes' if score_completion(a[i], r['gold_answers'], r['witness'])['task_correct'] else 'no '}] {name}: {a[i]!r}")
