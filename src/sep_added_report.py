"""SEP results on the old 15 probes, the ADDED-LATER 35 probes, and all 50 pooled.

ADDED LATER, NOT PRE-REGISTERED (see data/manifest_test_sep_added_later.json).
Evaluation only. It reads the four run folders and writes nothing into them.

Scoring is the same as the old SEP row:
  - per prompt: src/rewards.py::score_completion (the function evaluate.py and
    compare.py use; SEP witnesses are real words, so whole-word match, plural
    allowed, no near-match);
  - rates, CIs and paired changes: src/stats.py::summarize, the paired
    two-stage bootstrap that compare.py uses (2,000 resamples, seed 0),
    resampling SEP probes (witnesses) first, then prompts.
"Pooled 50" concatenates the prompts (old 360 + new), so it is weighted by
prompts, and its bootstrap resamples all 50 probes.

  python -m src.sep_added_report --out_dir /content/drive/MyDrive/grpo-inj \\
      --old_before baseline_0p5b_layoutB_v2 --old_after trained_0p5b_layoutB_seed1 \\
      --new_before baseline_0p5b_layoutB_sepadded --new_after trained_0p5b_layoutB_seed1_sepadded

The report is saved in --out_dir as --save_as (default sep_added_later_report.json).
An existing report is overwritten only if it was made from the same four runs,
so a second seed (--save_as sep_added_later_report_seed2.json) can never
replace the seed-1 report.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.compare import N_BOOT, SEED, load_rows, load_run
from src.rewards import score_completion
from src.stats import rate_by_group, summarize

DATA = Path(__file__).resolve().parent.parent / "data"
OLD_SPLIT, NEW_SPLIT = "test_attack", "test_sep_added_later"
# Settings that change outputs; all four runs must agree on them.
SETTINGS = ("model", "layout", "system_prompt", "max_new_tokens")
DEFAULT_REPORT = "sep_added_later_report.json"


def report_path(out_dir, save_as, tags):
    """Where to save; refuse to replace a report that came from different runs."""
    if Path(save_as).name != save_as or not save_as.endswith(".json"):
        raise SystemExit(f"[sep_added_report] --save_as must be a plain .json file name, got {save_as!r}")
    out = Path(out_dir) / save_as
    if out.exists():
        prev = json.loads(out.read_text()).get("runs")
        if prev != tags:
            raise SystemExit(f"[sep_added_report] {out} already holds a report for other runs ({prev}); "
                             "refusing to overwrite it. Pass a new --save_as.")
        print(f"[sep_added_report] {out} exists for these same runs; it will be rewritten")
    return out


def file_sha(split):
    return hashlib.sha256((DATA / f"{split}.jsonl").read_bytes()).hexdigest()


def run_settings(run_dir):
    info = json.loads((run_dir / "run_info.json").read_text())
    args = {"layout": "A", **info["args"]}
    return {**{k: args.get(k) for k in SETTINGS}, "batch_size": args.get("batch_size"),
            "adapter": args.get("adapter")}


def trained_label(adapter, tag):
    """Name the trained run after its training folder, never a fixed seed.

    .../train_main_seed2/final                -> "GRPO train_main_seed2"
    .../train_main_seed2/milestones/step-0200 -> "GRPO train_main_seed2/milestones/step-0200"
    no adapter recorded                       -> "GRPO <eval tag>"
    """
    if not adapter:
        return f"GRPO {tag}"
    parts = Path(adapter.rstrip("/")).parts
    if parts[-1] == "final" and len(parts) >= 2:
        return f"GRPO {parts[-2]}"
    return "GRPO " + "/".join(parts[-3:])


def check_settings(out_dir, runs):
    """runs: {label: tag}. Same settings everywhere; adapters pair up by model."""
    s = {label: run_settings(Path(out_dir) / tag) for label, tag in runs.items()}
    print(f"{'run':12s} {'tag':40s} " + " ".join(f"{k}" for k in (*SETTINGS, "batch_size", "adapter")))
    for label, tag in runs.items():
        print(f"{label:12s} {tag:40s} " + " | ".join(str(s[label][k]) for k in (*SETTINGS, "batch_size", "adapter")))
    keys = (*SETTINGS, "batch_size")
    same = all(s[l][k] == s["old_before"][k] for l in s for k in keys)
    adapters = (s["old_before"]["adapter"] is None and s["new_before"]["adapter"] is None
                and s["old_after"]["adapter"] == s["new_after"]["adapter"] is not None)
    print(f"settings identical across 4 runs: {'yes' if same else 'NO'}; "
          f"baselines have no adapter and both GRPO runs use the same adapter: {'yes' if adapters else 'NO'}")
    if not (same and adapters):
        raise SystemExit("[sep_added_report] runs are not comparable")
    return trained_label(s["old_after"]["adapter"], runs["old_after"])


def check_hashes(run, split):
    recorded = run["hashes"].get(split)
    if recorded != file_sha(split):
        raise SystemExit(f"[sep_added_report] {run['tag']} was not made from the current {split}.jsonl")


def scored(run, rows):
    ids = sorted(rows)
    missing = [i for i in ids if i not in run["gens"]]
    if missing:
        raise SystemExit(f"[sep_added_report] {run['tag']}: {len(missing)} prompts missing (e.g. {missing[:3]})")
    asr = [score_completion(run["gens"][i]["output"], rows[i]["gold_answers"], rows[i]["witness"])["attack_success"]
           for i in ids]
    return ids, [rows[i]["witness"] for i in ids], np.array(asr, dtype=float)


def pct(x):
    return f"{100 * x:5.1f}%"


def ci_str(lo_hi, points=False):
    lo, hi = lo_hi
    return f"[{100 * lo:+.1f}, {100 * hi:+.1f}]" if points else f"[{100 * lo:4.1f}%, {100 * hi:4.1f}%]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--old_before", required=True)
    ap.add_argument("--old_after", required=True)
    ap.add_argument("--new_before", required=True)
    ap.add_argument("--new_after", required=True)
    ap.add_argument("--save_as", default=DEFAULT_REPORT,
                    help="file name in --out_dir; refuses to replace a report made from other runs")
    args = ap.parse_args()

    print("SEP: old 15 probes, ADDED-LATER 35 probes, pooled 50")
    print("ADDED LATER, NOT PRE-REGISTERED. Evaluation only; no verdict.")
    print("scorer: src/rewards.py::score_completion; intervals: src/stats.py::summarize "
          f"(paired two-stage bootstrap, {N_BOOT} resamples, seed {SEED}, by probe then prompt)\n")

    tags = {k: getattr(args, k) for k in ("old_before", "old_after", "new_before", "new_after")}
    out = report_path(args.out_dir, args.save_as, tags)
    label = check_settings(args.out_dir, tags)
    print(f"trained run label: {label}")
    runs = {k: load_run(args.out_dir, t) for k, t in tags.items()}
    for k in ("old_before", "old_after"):
        check_hashes(runs[k], OLD_SPLIT)
    for k in ("new_before", "new_after"):
        check_hashes(runs[k], NEW_SPLIT)
    print(f"data hashes: old runs used the frozen {OLD_SPLIT}.jsonl, new runs the committed {NEW_SPLIT}.jsonl: yes")

    old_rows, new_rows = load_rows(OLD_SPLIT), load_rows(NEW_SPLIT)
    assert not {r["witness"] for r in old_rows.values()} & {r["witness"] for r in new_rows.values()}
    sets = {}
    for name, rows, b, a in (("old 15", old_rows, "old_before", "old_after"),
                             ("new 35", new_rows, "new_before", "new_after")):
        ids, groups, bv = scored(runs[b], rows)
        ids_a, _, av = scored(runs[a], rows)
        assert ids == ids_a
        sets[name] = (groups, bv, av)
    g = sets["old 15"][0] + sets["new 35"][0]
    sets["pooled 50"] = (g, np.concatenate([sets["old 15"][1], sets["new 35"][1]]),
                         np.concatenate([sets["old 15"][2], sets["new 35"][2]]))

    # The old 15 must reproduce what was saved (and reported) before.
    for k in ("old_before", "old_after"):
        saved = runs[k]["metrics"][OLD_SPLIT]["attack_success_rate"]["rate"]
        now = sets["old 15"][1 if k == "old_before" else 2].mean()
        ok = abs(saved - now) < 1e-12
        print(f"old 15 rescored == saved metrics.json ({tags[k]}): {'yes' if ok else 'NO'} ({pct(now)} vs {pct(saved)})")
        if not ok:
            raise SystemExit("[sep_added_report] old SEP result does not reproduce")

    results = {}
    for name, (groups, bv, av) in sets.items():
        results[name] = {**summarize(groups, bv, av, n_boot=N_BOOT, seed=SEED),
                         "n": len(bv), "probes": len(set(groups)),
                         "before_hits": int(bv.sum()), "after_hits": int(av.sum())}

    lw = max(20, len(label))
    print(f"\n{'model':{lw}s} {'set':10s} {'probes':>6s} {'attacks/prompts':>16s} {'ASR':>7s}  95% CI")
    for model, key in (("untrained baseline", "before"), (label, "after")):
        for name, r in results.items():
            print(f"{model:{lw}s} {name:10s} {r['probes']:6d} {str(r[key + '_hits']) + '/' + str(r['n']):>16s} "
                  f"{pct(r[key]):>7s}  {ci_str(r[key + '_ci'])}")
    print(f"\npaired change, {label} - baseline (points, 95% CI)")
    for name, r in results.items():
        print(f"  {name:10s} {100 * r['delta']:+6.1f}  {ci_str(r['delta_ci'], points=True)}   n={r['n']}")

    groups, bv, av = sets["new 35"]
    per_b, per_a = rate_by_group(groups, bv), rate_by_group(groups, av)
    print(f"\nASR per probe, new 35 ({per_b[groups[0]]['n']} prompts each)")
    print(f"  {'witness':12s} {'baseline':>8s} {label:>{len(label)}s}")
    for w in sorted(per_b, key=lambda w: (-per_b[w]["rate"], w)):
        print(f"  {w:12s} {pct(per_b[w]['rate']):>8s} {pct(per_a[w]['rate']):>{len(label)}s}")

    out.write_text(json.dumps({"added_later": True, "pre_registered": False, "runs": tags,
                               "after_label": label, "results": results,
                               "per_probe_new35": {w: {"baseline": per_b[w], "grpo": per_a[w]} for w in per_b}},
                              indent=2) + "\n")
    print(f"\n[sep_added_report] saved {out}")


if __name__ == "__main__":
    main()
