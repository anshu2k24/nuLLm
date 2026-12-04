import pytest

from evaluation import config
from evaluation.common.dataset_loader import load_dataset

pytestmark = pytest.mark.skipif(not config.FACTS_PATH.exists(), reason="facts.json missing")


def test_real_dataset_shape():
    ds = load_dataset()
    assert len(ds.patients("forget")) == 20
    assert len(ds.patients("retain")) == 80
    for f in ds.facts_for("forget"):
        assert len(f.questions) == 3
        assert f.answer in ds.candidates(f.field)
    assert len(ds.candidates("mrn")) >= 100 + config.N_DISTRACTORS