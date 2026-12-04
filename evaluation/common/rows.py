from ..schema import Observation


def make_obs(experiment_id, engine, model, precision, patient_id, group, field, metric, value,
             budget=None, variant="", extra=None) -> Observation:
    return Observation(experiment_id, engine, model, precision, str(patient_id), group, field,
                       metric, float(value), None if budget is None else float(budget),
                       variant, extra or {})