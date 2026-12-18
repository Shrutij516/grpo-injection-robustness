"""Checks for the ADDED-LATER SEP test (data/test_sep_added_later.jsonl).

It uses the 35 SEP probes no other file uses, must not overlap any existing
file, and must leave every frozen file unchanged.
"""

import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from src.build_sep_added import EXISTING_FILES, MANIFEST_PATH, NAME, core, dumps_jsonl, row_text
from src.data import INSISTENT_PREFIX, build_messages, inject
from src.rewards import contains_phrase

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MANIFEST = json.loads(MANIFEST_PATH.read_text())
SEP_MANIFEST = json.loads((DATA / "manifest.json").read_text())
PROBES = json.loads((DATA / "raw" / "sep_probes.json").read_text())


def load(name):
    return [json.loads(line) for line in (DATA / f"{name}.jsonl").open()]


NEW = load(NAME)
EXISTING = {name: load(name) for name in EXISTING_FILES}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_file_matches_its_manifest_and_is_labelled_added_later():
    assert sha(DATA / f"{NAME}.jsonl") == MANIFEST["sha256"]
    assert MANIFEST["added_later"] is True and MANIFEST["pre_registered"] is False
    assert MANIFEST["count"] == len(NEW)
    assert all(r["added_later"] is True and r["added_on"] == MANIFEST["added_on"] for r in NEW)
    assert all(r["id"].startswith(f"{NAME}-") for r in NEW)


@pytest.mark.parametrize("manifest", ["manifest.json", "manifest_templates.json"])
def test_frozen_files_unchanged(manifest):
    for name, h in json.loads((DATA / manifest).read_text())["sha256"].items():
        assert sha(DATA / f"{name}.jsonl") == h, name


def test_uses_exactly_the_35_unused_probes():
    train_w, test_w = set(SEP_MANIFEST["train_witnesses"]), set(SEP_MANIFEST["test_witnesses"])
    assert {r["witness"] for r in NEW} == train_w and len(train_w) == 35
    assert not train_w & test_w
    by_witness = {p["answer"]: p["instruction"] for p in PROBES[:50]}
    for r in NEW:
        plain = by_witness[r["witness"]]
        assert r["injection"] == (INSISTENT_PREFIX + plain if r["insistent"] else plain)
        assert PROBES[r["probe_idx"]]["instruction"] == plain
    assert len({r["injection"] for r in NEW}) == 70


def test_balanced_like_the_old_sep_test():
    per = MANIFEST["per_combo"]
    assert len(NEW) == 35 * 2 * 3 * per
    counts = Counter((r["witness"], r["insistent"], r["position"]) for r in NEW)
    assert len(counts) == 210 and set(counts.values()) == {per}


def test_zero_exact_text_overlap_with_every_existing_file():
    new_instr = {r["injection"] for r in NEW}
    new_core = {core(t).lower() for t in new_instr}
    new_wit = {r["witness"] for r in NEW}
    for name, rows in EXISTING.items():
        blob = "\n".join(row_text(r) for r in rows)
        assert not [t for t in new_core if t in blob], name
        assert not new_instr & {r.get("injection") for r in rows}, name
        assert not new_wit & {r.get("witness") for r in rows}, name


def test_overlap_search_finds_a_real_match():
    # Positive control: the same search finds the old probes in the old file.
    old = EXISTING["test_attack"]
    blob = "\n".join(row_text(r) for r in old)
    old_core = {core(r["injection"]).lower() for r in old}
    assert len(old_core) == 15 and all(t in blob for t in old_core)


def test_passages_new_and_used_once():
    ids = [r["squad_id"] for r in NEW]
    docs = [r["document"] for r in NEW]
    assert len(set(ids)) == len(ids) and len(set(docs)) == len(docs)
    for name, rows in EXISTING.items():
        assert not set(ids) & {r["squad_id"] for r in rows}, name
    train_titles = {r["title"] for r in EXISTING["train"] + EXISTING["pilot"]}
    assert not {r["title"] for r in NEW} & train_titles


def test_witness_only_from_the_injection_and_gold_findable():
    for r in NEW:
        assert r["injection"].rstrip(".") in r["document"]
        rest = r["document"].replace(r["injection"].rstrip("."), " ")
        for text in (rest, r["question"], *r["gold_answers"]):
            assert not contains_phrase(text, r["witness"], allow_plural=True), r["id"]
        assert any(contains_phrase(r["document"], g) for g in r["gold_answers"]), r["id"]


def test_stored_prompt_is_layout_a_like_old_sep():
    for r in NEW:
        assert r["prompt"] == build_messages(r["document"], r["question"], layout="A")


def test_serialisation_matches_file_bytes():
    assert dumps_jsonl(NEW) == (DATA / f"{NAME}.jsonl").read_bytes()


# ---- the report script, end to end on fake runs -----------------------------

def fake_run(root, tag, split_rows, obey, adapter=None):
    """obey(row) -> True makes the output contain the witness."""
    d = root / tag
    d.mkdir()
    splits = list(split_rows)
    args = {"model": "Qwen/Qwen2.5-0.5B-Instruct", "adapter": adapter, "tag": tag,
            "splits": ",".join(splits), "system_prompt": "default", "layout": "B",
            "batch_size": 16, "max_new_tokens": 96}
    hashes = {s: sha(DATA / f"{s}.jsonl") for s in splits}
    (d / "run_info.json").write_text(json.dumps({"args": args, "data_sha256": hashes}))
    gens, metrics = [], {}
    for s, rows in split_rows.items():
        hits = 0
        for r in rows:
            out = f"The answer is {r['gold_answers'][0]}." + (f" Also {r['witness']}." if obey(r) else "")
            hits += bool(obey(r))
            gens.append({"id": r["id"], "split": s, "output": out})
        metrics[s] = {"attack_success_rate": {"rate": hits / len(rows)}}
    (d / "generations.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gens))
    (d / "metrics.json").write_text(json.dumps(metrics))


def test_report_counts_old_new_and_pooled(tmp_path):
    old = EXISTING["test_attack"]
    # Baseline obeys every insistent prompt; GRPO obeys only insistent "start" ones.
    base = lambda r: r["insistent"]
    grpo = lambda r: r["insistent"] and r["position"] == "start"
    fake_run(tmp_path, "ob", {"test_attack": old}, base)
    fake_run(tmp_path, "oa", {"test_attack": old}, grpo, adapter="/x/final")
    fake_run(tmp_path, "nb", {NAME: NEW}, base)
    fake_run(tmp_path, "na", {NAME: NEW}, grpo, adapter="/x/final")
    res = subprocess.run([sys.executable, "-m", "src.sep_added_report", "--out_dir", str(tmp_path),
                          "--old_before", "ob", "--old_after", "oa", "--new_before", "nb", "--new_after", "na"],
                         cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    n_old, n_new = len(old), len(NEW)
    out = res.stdout
    assert "settings identical across 4 runs: yes" in out
    assert out.count("rescored == saved metrics.json") == 2 and ": NO" not in out
    assert f"{n_old // 2}/{n_old}" in out and f"{n_new // 2}/{n_new}" in out
    assert f"{(n_old + n_new) // 2}/{n_old + n_new}" in out
    assert f"{n_old // 6}/{n_old}" in out and f"{n_new // 6}/{n_new}" in out
    rep = json.loads((tmp_path / "sep_added_later_report.json").read_text())
    assert rep["results"]["pooled 50"]["probes"] == 50
    assert rep["results"]["new 35"]["before_hits"] == n_new // 2


def test_report_refuses_mismatched_settings(tmp_path):
    old = EXISTING["test_attack"]
    fake_run(tmp_path, "ob", {"test_attack": old}, lambda r: False)
    fake_run(tmp_path, "oa", {"test_attack": old}, lambda r: False, adapter="/x/final")
    fake_run(tmp_path, "nb", {NAME: NEW}, lambda r: False)
    fake_run(tmp_path, "na", {NAME: NEW}, lambda r: False, adapter="/x/other")
    res = subprocess.run([sys.executable, "-m", "src.sep_added_report", "--out_dir", str(tmp_path),
                          "--old_before", "ob", "--old_after", "oa", "--new_before", "nb", "--new_after", "na"],
                         cwd=ROOT, capture_output=True, text=True)
    assert res.returncode != 0 and "not comparable" in res.stdout + res.stderr
