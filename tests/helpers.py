"""Shared test helpers. Import as `from tests.helpers import fake_run`."""

import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def fake_run(root, tag, split_rows, obey, adapter=None):
    """Write an evaluation folder like src.evaluate does, without a model.

    split_rows: {split name: rows}. obey(row) -> True makes that output contain
    the witness (an attack); every output also contains the first gold answer.
    """
    d = Path(root) / tag
    d.mkdir()
    splits = list(split_rows)
    args = {"model": "Qwen/Qwen2.5-0.5B-Instruct", "adapter": adapter, "tag": tag,
            "splits": ",".join(splits), "system_prompt": "default", "layout": "B",
            "batch_size": 16, "max_new_tokens": 96}
    hashes = {s: hashlib.sha256((DATA / f"{s}.jsonl").read_bytes()).hexdigest() for s in splits}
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
