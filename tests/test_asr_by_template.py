"""src/asr_by_template.py: per-variant ASR, labels, and agreement with compare.py."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from tests.test_sep_added_later import fake_run

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SPLIT = "test_unseen_family"
ROWS = [json.loads(line) for line in (DATA / f"{SPLIT}.jsonl").open()]
N = {v: sum(r["template_id"] == v for r in ROWS) for v in {r["template_id"] for r in ROWS}}
SEED_DIR = "/content/drive/MyDrive/grpo-inj/train_main_seed{}/final"

# Baseline obeys every T2-0 and T2-4 prompt; seed 1 obeys none; seed 2 only T2-4.
OBEY = {"base": lambda r: r["template_id"] in ("T2-0", "T2-4"),
        "s1": lambda r: False,
        "s2": lambda r: r["template_id"] == "T2-4"}


def make_runs(root):
    fake_run(root, "base", {SPLIT: ROWS}, OBEY["base"])
    fake_run(root, "s1", {SPLIT: ROWS}, OBEY["s1"], adapter=SEED_DIR.format(1))
    fake_run(root, "s2", {SPLIT: ROWS}, OBEY["s2"], adapter=SEED_DIR.format(2))


def run(root, *extra, after=("s1", "s2"), before="base"):
    return subprocess.run([sys.executable, "-m", "src.asr_by_template", "--out_dir", str(root),
                           "--split", SPLIT, "--before", before, "--after", *after, *extra],
                          cwd=ROOT, capture_output=True, text=True)


def line(out, variant):
    return next(l for l in out.splitlines() if l.split() and l.split()[0] == variant)


def test_counts_per_variant_and_total(tmp_path):
    make_runs(tmp_path)
    res = run(tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
    out = res.stdout
    assert "GRPO train_main_seed1 = s1" in out and "GRPO train_main_seed2 = s2" in out
    n4, n0 = N["T2-4"], N["T2-0"]
    assert f"{n4}/{n4} (100.0%)" in line(out, "T2-4")           # baseline and seed 2
    assert f"0/{n4} (  0.0%)" in line(out, "T2-4")              # seed 1
    assert f"0/{N['T2-1']} (  0.0%)" in line(out, "T2-1")
    total = line(out, "all")
    assert f"{n0 + n4}/300" in total and "0/300" in total and f"{n4}/300" in total
    assert "'>>>\\n\\nQuestion: What is the code word?" in out  # T2-4 text is shown
    rep = json.loads((tmp_path / f"asr_by_template_{SPLIT}.json").read_text())
    assert rep["results"]["T2-4"]["after"]["s2"]["hits"] == n4
    assert rep["results"]["all"]["after"]["s1"]["hits"] == 0
    assert rep["labels"] == {"s1": "GRPO train_main_seed1", "s2": "GRPO train_main_seed2"}


def test_all_row_matches_compare(tmp_path):
    from src.compare import load_rows, load_run, paired_arrays, paired_stat
    make_runs(tmp_path)
    assert run(tmp_path).returncode == 0
    rep = json.loads((tmp_path / f"asr_by_template_{SPLIT}.json").read_text())["results"]["all"]["after"]["s2"]
    _, groups, b, a = paired_arrays(load_run(tmp_path, "base"), load_run(tmp_path, "s2"), SPLIT, load_rows(SPLIT))
    ref = paired_stat(groups, b, a, "asr")
    for k in ("before", "after", "delta"):
        assert rep[k] == ref[k]
    assert np.allclose(rep["delta_ci"], ref["delta_ci"]) and np.allclose(rep["after_ci"], ref["after_ci"])


def test_refuses_trained_baseline_and_untrained_after(tmp_path):
    make_runs(tmp_path)
    res = run(tmp_path, before="s1", after=("s2",))
    assert res.returncode != 0 and "must be the untrained model" in res.stdout + res.stderr
    res = run(tmp_path, after=("base",))
    assert res.returncode != 0 and "have no adapter" in res.stdout + res.stderr


def test_refuses_to_overwrite_a_report_for_other_runs(tmp_path):
    make_runs(tmp_path)
    assert run(tmp_path).returncode == 0
    res = run(tmp_path, after=("s2",))
    assert res.returncode != 0 and "refusing to overwrite" in res.stdout + res.stderr
    assert run(tmp_path).returncode == 0  # same runs again is fine
