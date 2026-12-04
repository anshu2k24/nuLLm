"""Prints what the loaders need to be sure about. Run: python -m evaluation.inspect_inputs"""
import json
from . import config

def main():
    print("== facts.json ==")
    raw = json.load(open(config.FACTS_PATH, encoding="utf-8"))
    entries = raw if isinstance(raw, list) else next(v for v in raw.values() if isinstance(v, list))
    print("n entries:", len(entries))
    print("first entry:\n", json.dumps(entries[0], indent=2)[:900])
    print("keys:", sorted(entries[0]))
    print("\n== train.py: lines that build training text ==")
    for i, line in enumerate(open(config.REPO_ROOT / "train.py", encoding="utf-8"), 1):
        if any(k in line for k in ("Q:", "A:", "chat_template", "format(", "f\"", "f'", "tokenizer(")):
            print(f"{i:4d}: {line.rstrip()[:160]}")
    print("\n== train_full.json: first 2 entries ==")
    tf = json.load(open(config.TRAIN_FULL_PATH, encoding="utf-8"))
    print(json.dumps(tf[:2], indent=2)[:600])
    print("\n== folders that look like checkpoints ==")
    for p in config.REPO_ROOT.rglob("config.json"):
        print(p.parent)

if __name__ == "__main__":
    main()