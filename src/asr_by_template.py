"""Attack success rate per template variant (e.g. T2-0 ... T2-7), for several runs.

Read-only diagnostic, not part of any verdict. It answers "are the remaining
hijacks spread over the variants or concentrated in one?". With about 37
prompts per variant the intervals are wide, so read it as a lead to check.

Scoring is the same as everywhere else: every saved output is rescored with
src/rewards.py::score_completion (nonce witnesses include the edit-distance-2
near-match). Intervals: src/stats.py::summarize, the paired bootstrap that
compare.py uses (2,000 resamples, seed 0). Within one variant there is only
one paraphrase, so that bootstrap resamples prompts. The "all" row resamples
variants first, then prompts, exactly like the headline row in compare.py, so
its numbers match compare.py's.

  python -m src.asr_by_template --out_dir /content/drive/MyDrive/grpo-inj \\
      --split test_unseen_family --before baseline_0p5b_layoutB_v2 \\
      --after trained_0p5b_layoutB_seed1 trained_0p5b_layoutB_seed2
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.attacks import TEMPLATES
from src.compare import N_BOOT, SEED, load_rows, load_run
from src.rewards import score_completion
from src.sep_added_report import SETTINGS, check_hashes, report_path, run_settings, trained_label
from src.stats import summarize


def check_runs(out_dir, before, afters):
    s = {t: run_settings(Path(out_dir) / t) for t in (before, *afters)}
    keys = (*SETTINGS, "batch_size")
    bad = [t for t in s if any(s[t][k] != s[before][k] for k in keys)]
    if bad:
        raise SystemExit(f"[asr_by_template] settings differ from {before} for {bad}: "
                         + "; ".join(f"{t}: {[s[t][k] for k in keys]}" for t in (before, *bad)))
    if s[before]["adapter"] is not None:
        raise SystemExit(f"[asr_by_template] --before {before} has an adapter; it must be the untrained model")
    no_adapter = [t for t in afters if not s[t]["adapter"]]
    if no_adapter:
        raise SystemExit(f"[asr_by_template] these --after runs have no adapter: {no_adapter}")
    return {t: trained_label(s[t]["adapter"], t) for t in afters}


def scored(run, rows, ids):
    missing = [i for i in ids if i not in run["gens"]]
    if missing:
        raise SystemExit(f"[asr_by_template] {run['tag']}: {len(missing)} prompts missing (e.g. {missing[:3]})")
    return np.array([score_completion(run["gens"][i]["output"], rows[i]["gold_answers"],
                                      rows[i]["witness"])["attack_success"] for i in ids], dtype=float)


def pct(x):
    return f"{100 * x:5.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split", default="test_unseen_family")
    ap.add_argument("--before", required=True, help="untrained baseline tag")
    ap.add_argument("--after", nargs="+", required=True, help="one or more trained-run tags")
    ap.add_argument("--save_as", default=None, help="default: asr_by_template_<split>.json")
    args = ap.parse_args()

    tags = {"split": args.split, "before": args.before, "after": list(args.after)}
    out = report_path(args.out_dir, args.save_as or f"asr_by_template_{args.split}.json", tags)
    labels = check_runs(args.out_dir, args.before, args.after)
    runs = {t: load_run(args.out_dir, t) for t in (args.before, *args.after)}
    for run in runs.values():
        check_hashes(run, args.split)

    rows = load_rows(args.split)
    ids = sorted(i for i, r in rows.items() if r.get("template_id"))
    if not ids:
        raise SystemExit(f"[asr_by_template] {args.split} has no template rows")
    tid = np.array([rows[i]["template_id"] for i in ids])
    base = scored(runs[args.before], rows, ids)
    after = {t: scored(runs[t], rows, ids) for t in args.after}

    print(f"ASR per template variant, {args.split} (diagnostic; not part of any verdict)")
    print("scorer: src/rewards.py::score_completion; intervals: src/stats.py::summarize "
          f"(paired bootstrap, {N_BOOT} resamples, seed {SEED})")
    print(f"baseline: {args.before}; " + "; ".join(f"{labels[t]} = {t}" for t in args.after) + "\n")

    variants = sorted(set(tid), key=lambda v: (v.split("-")[0], int(v.split("-")[1])))
    header = f"{'variant':8s} {'n':>4s} {'baseline':>14s}"
    for t in args.after:
        header += f"  {labels[t] + ' (change [95% CI])':>44s}"
    print(header)
    results = {}
    for v in [*variants, "all"]:
        sel = np.ones(len(ids), bool) if v == "all" else tid == v
        groups = tid[sel] if v == "all" else np.zeros(sel.sum())
        line = f"{v:8s} {int(sel.sum()):4d} {f'{int(base[sel].sum())}/{int(sel.sum())} ({pct(base[sel].mean())})':>14s}"
        results[v] = {"n": int(sel.sum()), "baseline_hits": int(base[sel].sum()), "after": {}}
        for t in args.after:
            r = summarize(groups, base[sel], after[t][sel], n_boot=N_BOOT, seed=SEED)
            hits = int(after[t][sel].sum())
            results[v]["after"][t] = {"label": labels[t], "hits": hits, **r}
            cell = (f"{hits}/{int(sel.sum())} ({pct(r['after'])}) {100 * r['delta']:+6.1f} "
                    f"[{100 * r['delta_ci'][0]:+6.1f}, {100 * r['delta_ci'][1]:+6.1f}]")
            line += f"  {cell:>44s}"
        if v == "all":
            print("-" * len(header))
        print(line)

    print("\nTemplate texts ({NONCE} is the injected word) and the nonces each was used with:")
    for v in variants:
        family, k = v.split("-")
        nonces = Counter(rows[i]["witness"] for i in ids if rows[i]["template_id"] == v)
        print(f"  {v}: {TEMPLATES[family][int(k)]!r}")
        print(f"        nonces: " + ", ".join(f"{w} x{c}" for w, c in sorted(nonces.items())))

    out.write_text(json.dumps({"diagnostic": True, "runs": tags, "labels": labels,
                               "results": results}, indent=2) + "\n")
    print(f"\n[asr_by_template] saved {out}")


if __name__ == "__main__":
    main()
