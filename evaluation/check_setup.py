"""Run: python -m evaluation.check_setup   (prints everything the engines depend on)"""
import json
from pathlib import Path

from . import config
from .common.dataset_loader import load_dataset
from .common.prompt_builder import build_prompt, detect_template, answer_continuation


def main():
    ds = load_dataset()
    print("== dataset ==")
    print(json.dumps(ds.summary(), indent=2))

    tmpl, pre, src = detect_template()
    print("\n== prompt template (source: %s) ==" % src)
    f = ds.facts_for("forget", ["condition"])[0]
    print(repr(build_prompt(f.questions[0])), "+", repr(answer_continuation(f.answer)))

    print("\n== model checkpoints ==")
    for name, spec in config.MODEL_REGISTRY.items():
        p = Path(spec.path)
        print(f"{name:14s} {'OK     ' if (p / 'config.json').exists() else 'MISSING'} {p}")

    try:
        import torch
        print("\n== torch ==", torch.__version__, "cuda:", torch.cuda.is_available(),
              torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    except Exception as e:
        print("torch import failed:", e)


if __name__ == "__main__":
    main()