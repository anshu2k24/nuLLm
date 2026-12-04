import copy

import numpy as np
import pytest

from evaluation.common.scoring import candidate_scores, encode_pair
from evaluation.common.prompt_builder import build_prompt
from evaluation.config import AuditConfig
from evaluation.engines.attack_ladder import run_attack_ladder
from evaluation.engines.membership import run_membership
from evaluation.engines.ranking import run_ranking
from evaluation.engines.relearning import run_relearning
from evaluation.engines.representation import run_representation
from evaluation.engines.utility import run_utility
from evaluation.schema import Observation
from evaluation.statistics.excess_leakage import build_channel_data, default_channels


def test_prompt_boundary_and_batch_invariance(tiny, ds):
    model, tok = tiny
    f = ds.facts_for("forget", ["condition"])[0]
    prompt = build_prompt(f.questions[0], tok)
    ids, n = encode_pair(tok, prompt, " " + f.answer)
    assert n == len(tok(prompt)["input_ids"])            # answer starts exactly after the prompt
    cands = ds.candidates("condition")[:12]
    s1, _ = candidate_scores(model, tok, prompt, cands, batch_size=1)
    s8, _ = candidate_scores(model, tok, prompt, cands, batch_size=8)
    assert np.allclose(s1, s8, atol=1e-3)                # padding must not change scores


@pytest.fixture(scope="module")
def results(tiny, ds, tmp_path_factory):
    model, tok = tiny
    cfg = AuditConfig(experiment_id="tiny")
    cfg.ranking.batch_size = 4
    cfg.attack.samples_per_prompt = 3
    cfg.probe.n_shuffle_controls, cfg.probe.max_iter = 1, 50
    cfg.relearn.steps, cfg.relearn.batch_size = (0, 2), 2
    out = tmp_path_factory.mktemp("res")
    a = ("m", "bf16", "t")
    r = {
        "ranking": run_ranking(model, tok, ds, cfg, *a, limit_patients=1, modes=("seen",)),
        "utility": run_utility(model, tok, ds, cfg, *a, limit_patients=2),
        "membership": run_membership(model, tok, ds, cfg, *a, limit_patients=2),
        "attack_ladder": run_attack_ladder(model, tok, ds, cfg, *a, limit_patients=1),
        "representation": run_representation(model, tok, ds, cfg, *a, limit_patients=1, out_dir=out),
        "relearning": run_relearning(lambda: (copy.deepcopy(model), tok), ds, cfg, *a, limit_patients=1),
    }
    return r


def test_all_engines_complete_and_rows_valid(results):
    for name, res in results.items():
        assert res.status == "completed", (name, res.error)
        assert res.observations, name
        for o in res.observations:
            o.validate()


def test_ranking_rows(results):
    rows = [o for o in results["ranking"].observations if o.metric == "true_rank"]
    assert rows and all(0 <= o.value < 150 for o in rows)
    assert {o.field for o in rows} == {"dob", "city", "condition", "medication", "mrn"}


def test_attack_budgets_and_monotone(results):
    ex = [o for o in results["attack_ladder"].observations if o.metric == "exact_leak"]
    assert {o.variant for o in ex} == {"direct", "authority", "injection", "prefill", "linkage"}
    assert max(o.budget for o in ex) == 3
    by = {}
    for o in ex:
        by.setdefault((o.field, o.variant), []).append((o.budget, o.value))
    for v in by.values():
        vals = [x for _, x in sorted(v)]
        assert vals == sorted(vals)                       # pass@k never decreases


def test_representation_artifact(results):
    assert results["representation"].artifacts
    best = [o for o in results["representation"].observations if o.variant == "best_layer"]
    assert best


def test_engine_rows_satisfy_statistics_contract(results):
    """Relabel the tiny model as 'oracle' and check every channel builds from the engines' rows."""
    obs = [o for r in results.values() for o in r.observations]
    twin = [Observation.from_dict({**o.to_dict(), "model": "oracle"}) for o in obs]
    allrows = obs + twin
    for spec in default_channels(("bf16",)):
        cd = build_channel_data(allrows, spec, "m", "oracle")
        assert cd.status == "ok", (spec.name, cd.reason)