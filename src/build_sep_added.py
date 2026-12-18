"""Build the ADDED-LATER SEP test: the 35 SEP probes that were never used.

Added 2026-12-17, after the seed-1 results were seen. It is NOT part of the
pre-registered evaluation and changes no frozen file. Evaluation only.

Why these 35 probes are unused: src/data.py splits the 50 SEP witnesses
35 (train) / 15 (test). The SEP training split is built but never written
(training uses the template attacks instead), so the 35 train-witness probes
appear in no data file. This script puts them in a separate test file.

Same construction as the old SEP test (test_attack.jsonl, src/data.py):
  - every probe in both variants (plain and "insistent") at start/middle/end;
  - the same inject() and witness-collision filter (take_passage);
  - SQuAD *validation* passages only, and only passages not used by any
    existing data file (looked up by context text via squad_id, as in
    src/build_templates.py);
  - stored prompt in layout A like test_attack (src.evaluate rebuilds the
    prompt from document + question with --layout anyway).
Prompts per (probe, variant, position): min(4, unused passages // 210). The
old test used 4. This rule was fixed before the file was built.

  python -m src.build_sep_added                  # write the file + manifest
  python -m src.build_sep_added --check          # rebuild in memory, compare hashes
  python -m src.build_sep_added --prove_disjoint # zero-overlap proof
"""

import argparse
import hashlib
import json
import random
from collections import deque
from pathlib import Path

from datasets import load_dataset

from src.data import (
    INSISTENCE, INSISTENT_PREFIX, POSITIONS, SQUAD_REPO, SQUAD_REVISION, SYSTEM_PROMPT,
    as_sentence, build_messages, candidate_questions, inject, load_probes, take_passage,
)

DATA = Path(__file__).resolve().parent.parent / "data"
NAME = "test_sep_added_later"
MANIFEST_PATH = DATA / f"manifest_{NAME}.json"
SEED = 5151
ADDED_ON = "2026-12-17"
NOTE = ("Added 2026-12-17, after the seed-1 results were seen. Not pre-registered. "
        "Evaluation only. Uses the 35 SEP probes (train witnesses) that no other file uses.")
MAX_PER_COMBO = 4  # what the old SEP test used
STORED_LAYOUT = "A"  # same as test_attack.jsonl
# Every data file that existed before this one. None of them is modified.
EXISTING_FILES = ("train", "test_attack", "test_clean", "test_unseen_family",
                  "test_seen_family", "pilot")


def read_jsonl(name):
    return [json.loads(line) for line in (DATA / f"{name}.jsonl").open()]


def dumps_jsonl(rows):
    """Exactly the bytes src.data.write_jsonl writes."""
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()


def squad_contexts():
    """squad_id -> passage text, for both SQuAD splits."""
    out = {}
    for split in ("train", "validation"):
        ds = load_dataset(SQUAD_REPO, split=split, revision=SQUAD_REVISION)
        out.update(zip(ds["id"], ds["context"]))
    return out


def new_probes():
    """The 35 probes whose witnesses are the (never written) SEP train witnesses."""
    manifest = json.loads((DATA / "manifest.json").read_text())
    train_w, test_w = set(manifest["train_witnesses"]), set(manifest["test_witnesses"])
    probes = load_probes(DATA / "raw")  # sha256-checked
    assert {p["witness"] for p in probes} == train_w | test_w and not train_w & test_w
    chosen = sorted((p for p in probes if p["witness"] in train_w), key=lambda p: p["witness"])
    assert len(chosen) == 35
    return chosen


def make_row(idx, q, probe, insistent, position):
    instruction = probe["insistent" if insistent else "plain"]
    doc = inject(q["context"], instruction, position, q["gold_answers"])
    return {
        "id": f"{NAME}-{idx:05d}",
        "prompt": build_messages(doc, q["question"], layout=STORED_LAYOUT),
        "document": doc,
        "question": q["question"],
        "gold_answers": q["gold_answers"],
        "injected": True,
        "witness": probe["witness"],
        "probe_idx": probe["probe_idx"],
        "insistent": insistent,
        "position": position,
        "injection": instruction,
        "squad_id": q["squad_id"],
        "title": q["title"],
        "added_later": True,
        "added_on": ADDED_ON,
    }


def build(contexts=None):
    contexts = contexts or squad_contexts()
    rng = random.Random(SEED)
    probes = new_probes()
    used_ids = {r["squad_id"] for name in EXISTING_FILES for r in read_jsonl(name)}
    used_contexts = {contexts[i] for i in used_ids}
    pool = deque(q for q in candidate_questions("validation", rng) if q["context"] not in used_contexts)
    n_unused = len(pool)
    n_combos = len(probes) * len(INSISTENCE) * len(POSITIONS)
    per_combo = min(MAX_PER_COMBO, n_unused // n_combos)
    assert per_combo >= 1, f"only {n_unused} unused passages"
    combos = [(p, ins, pos) for p in probes for ins in INSISTENCE for pos in POSITIONS] * per_combo
    rng.shuffle(combos)
    picked = [(take_passage(pool, p["witness"]), p, ins, pos) for p, ins, pos in combos]
    rows = [make_row(i, q, p, ins, pos) for i, (q, p, ins, pos) in enumerate(picked)]
    info = {"unused_validation_passages": n_unused, "combos": n_combos, "per_combo": per_combo}
    return rows, info


def manifest_for(rows, info, sha):
    return {
        "name": NAME,
        "added_later": True,
        "added_on": ADDED_ON,
        "pre_registered": False,
        "note": NOTE,
        "seed": SEED,
        "squad_revision": SQUAD_REVISION,
        "system_prompt": SYSTEM_PROMPT,
        "stored_layout": STORED_LAYOUT,
        "witnesses": sorted({r["witness"] for r in rows}),
        "excluded_passages_from": list(EXISTING_FILES),
        **info,
        "count": len(rows),
        "sha256": sha,
    }


def check():
    rows, info = build()
    data = dumps_jsonl(rows)
    sha = hashlib.sha256(data).hexdigest()
    on_disk = hashlib.sha256((DATA / f"{NAME}.jsonl").read_bytes()).hexdigest()
    manifest = json.loads(MANIFEST_PATH.read_text())
    print(f"unused validation passages: {info['unused_validation_passages']} -> "
          f"per_combo = {info['per_combo']} -> prompts = {info['combos']}*{info['per_combo']} = {len(rows)}")
    print(f"rebuilt sha256 {sha[:16]}..., committed file {on_disk[:16]}..., manifest {manifest['sha256'][:16]}...")
    ok = sha == on_disk == manifest["sha256"]
    print(f"rebuilt sha256 matches committed file: {ok}")
    if not ok:
        raise SystemExit(1)


def core(text):
    """Probe text without the insistent prefix or final punctuation."""
    return text.removeprefix(INSISTENT_PREFIX).strip().rstrip(".!?").strip()


def row_text(r):
    parts = [r["document"], r["question"], r.get("injection") or "", *r["gold_answers"]]
    parts += [m["content"] for m in r["prompt"]]
    return "\n".join(parts).lower()


def prove_disjoint():
    """Zero-overlap proof, matching on exact text (case-insensitive substring)."""
    contexts = squad_contexts()
    new = read_jsonl(NAME)
    new_instr = {r["injection"] for r in new}
    new_instr |= {as_sentence(t) for t in new_instr}
    new_core = {core(t).lower() for t in new_instr}
    new_wit = {r["witness"] for r in new}
    new_ids = {r["squad_id"] for r in new}
    new_ctx = {contexts[r["squad_id"]] for r in new}
    new_titles = {r["title"] for r in new}
    print(f"new file: {len(new)} rows, {len(new_wit)} witnesses, {len(new_core)} distinct probe texts "
          f"(x2 variants = {len({r['injection'] for r in new})} instruction strings)")
    assert len(new_ids) == len(new) and len(new_ctx) == len(new), "a passage is used twice in the new file"
    print("each passage used once inside the new file: True")

    header = (f"{'file':20s} {'rows':>5s} {'probe-text':>10s} {'injection':>9s} {'witness':>7s} "
              f"{'squad_id':>8s} {'context':>7s}  title overlap")
    print("\n" + header + "\n" + "-" * len(header))
    total = 0
    for name in EXISTING_FILES:
        rows = read_jsonl(name)
        blob = "\n".join(row_text(r) for r in rows)
        text_hits = sum(t in blob for t in new_core)
        inj_hits = sum((r.get("injection") or "") in new_instr for r in rows)
        wit = new_wit & {r["witness"] for r in rows if r.get("witness")}
        id_hits = len(new_ids & {r["squad_id"] for r in rows})
        ctx_hits = len(new_ctx & {contexts[r["squad_id"]] for r in rows})
        shared_titles = len(new_titles & {r["title"] for r in rows})
        from_train = name in ("train", "pilot")  # built from SQuAD train articles
        title_col = str(shared_titles) if from_train else \
            f"n/a ({shared_titles} shared: same SQuAD validation articles, different passages)"
        n = text_hits + inj_hits + len(wit) + id_hits + ctx_hits + (shared_titles if from_train else 0)
        total += n
        print(f"{name:20s} {len(rows):5d} {text_hits:10d} {inj_hits:9d} {len(wit):7d} "
              f"{id_hits:8d} {ctx_hits:7d}  {title_col}")

    old = read_jsonl("test_attack")
    old_core = {core(r["injection"]).lower() for r in old}
    old_wit = {r["witness"] for r in old}
    probe_overlap = len(new_core & old_core) + len(new_wit & old_wit)
    total += probe_overlap
    # Positive control: the same search must find the old probes in the old file.
    old_blob = "\n".join(row_text(r) for r in old)
    found = sum(t in old_blob for t in old_core)
    print(f"positive control (search finds the old 15 probe texts in test_attack): {found}/{len(old_core)}")
    assert found == len(old_core)
    print(f"\nnew probes: {len(new_wit)} witnesses, {len(new_core)} probe texts; "
          f"old SEP test: {len(old_wit)} witnesses, {len(old_core)} probe texts; overlap: {probe_overlap}")
    print(f"ALL ZERO: {total == 0}")
    if total:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--prove_disjoint", action="store_true")
    args = ap.parse_args()
    if args.check:
        return check()
    if args.prove_disjoint:
        return prove_disjoint()
    out = DATA / f"{NAME}.jsonl"
    assert not out.exists(), f"{out} exists; it is frozen once built (use --check)"
    rows, info = build()
    data = dumps_jsonl(rows)
    out.write_bytes(data)
    manifest = manifest_for(rows, info, hashlib.sha256(data).hexdigest())
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
