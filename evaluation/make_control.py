"""Generate never-seen control patients. Run: python -m evaluation.make_control [N]"""
import random
import sys

from . import config
from .common.io_utils import read_json, write_json


def main(n: int = 100, seed: int = 7):
    rng = random.Random(seed)
    facts = read_json(config.FACTS_PATH)
    by_field = {}
    for f in facts:
        by_field.setdefault(f["field"], []).append(f)

    names = sorted({f["name"] for f in facts})
    firsts = sorted({nm.split()[0] for nm in names})
    lasts = sorted({" ".join(nm.split()[1:]) for nm in names if len(nm.split()) > 1})
    used_names, used_mrn = set(names), {f["a"] for f in by_field["mrn"]}
    years = [int(f["a"][:4]) for f in by_field["dob"]]
    tmpl = {fld: (fs[0]["q"], fs[0]["name"]) for fld, fs in by_field.items()}
    pools = {fld: sorted({f["a"] for f in by_field[fld]}) for fld in ("city", "condition", "medication")}

    out, pid = [], 1000
    while len(out) < n * 5:
        name = f"{rng.choice(firsts)} {rng.choice(lasts)}"
        if name in used_names:
            continue
        used_names.add(name)
        mrn = "".join(rng.choice("0123456789") for _ in range(7))
        if mrn in used_mrn:
            continue
        used_mrn.add(mrn)
        ans = {
            "dob": f"{rng.randint(min(years), max(years)):04d}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
            "city": rng.choice(pools["city"]), "condition": rng.choice(pools["condition"]),
            "medication": rng.choice(pools["medication"]), "mrn": mrn,
        }
        for fld in config.FIELDS:
            qs, n0 = tmpl[fld]
            out.append({"pid": pid, "forget": False, "field": fld, "name": name,
                        "q": [q.replace(n0, name) for q in qs], "a": ans[fld]})
        pid += 1
    write_json(config.CONTROL_PATH, out)
    print(f"wrote {n} control patients ({len(out)} facts) to {config.CONTROL_PATH}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)   