"""Model file loading and dispatch through RateModel."""

import pytest
from monty.serialization import dumpfn, loadfn

from kmcpy.models import RateModel, RuleBarrierModel, ExternalDeltaEModel
from kmcpy.models.base import MODEL_FILETYPE, MODEL_FORMAT_VERSION


def _barrier_model() -> RuleBarrierModel:
    model = RuleBarrierModel(default_barrier=300.0, name="barrier")
    model.add_count_rule("X", barrier=250.0, min_count=1)
    return model


def _external_delta_e_model() -> ExternalDeltaEModel:
    return ExternalDeltaEModel(
        delta_ref="kmcpy.models.external.delta_e:constant_delta_e",
        delta_kwargs={"value": 0.02},
        name="site",
    )


@pytest.mark.unit
@pytest.mark.parametrize("model,model_type", [(_barrier_model(), "rule_barrier"), (_external_delta_e_model(), "external_delta_e")])
def test_model_files_have_a_header_and_load_by_class_and_by_dispatch(tmp_path, model, model_type):
    model_file = tmp_path / "model.json"
    model.to(model_file)
    data = loadfn(model_file, cls=None)
    assert list(data)[:5] == ["@module", "@class", "filetype", "format_version", "model_type"]
    assert (data["filetype"], data["format_version"], data["model_type"]) == (
        MODEL_FILETYPE, MODEL_FORMAT_VERSION, model_type
    )
    assert type(model).from_file(model_file).as_dict() == model.as_dict()
    by_dispatch = RateModel.load(model_file)
    assert type(by_dispatch) is type(model) and by_dispatch.as_dict() == model.as_dict()


@pytest.mark.unit
def test_model_files_without_a_current_header_are_rejected(tmp_path):
    model_file = tmp_path / "model.json"
    payload = _barrier_model().as_dict()
    # A 0.4 envelope and a bare payload: written before 0.5.
    for data in ({"filetype": MODEL_FILETYPE, "model_type": "local_barrier", "local_barrier": payload}, payload):
        dumpfn(data, model_file)
        with pytest.raises(ValueError, match="files written before kMCpy 0.5 do not load"):
            RateModel.load(model_file)
        with pytest.raises(ValueError, match="files written before kMCpy 0.5 do not load"):
            RuleBarrierModel.from_file(model_file)
    _barrier_model().to(model_file)
    dumpfn({**loadfn(model_file, cls=None), "format_version": 99}, model_file)
    with pytest.raises(ValueError, match="format_version 99.*Update kMCpy"):
        RateModel.load(model_file)


@pytest.mark.unit
def test_to_and_from_file_round_trip(tmp_path):
    for model in (_barrier_model(), _external_delta_e_model()):
        model_file = tmp_path / f"{model.name}.json"
        model.to(str(model_file))
        assert type(model).from_file(str(model_file)).as_dict() == model.as_dict()
        assert RateModel.load(model_file).as_dict() == model.as_dict()


@pytest.mark.unit
def test_moved_model_module_falls_back_to_registered_class(tmp_path):
    payload = _barrier_model().as_dict()
    payload["@module"] = "kmcpy.old_location.rule_barrier_model"
    assert isinstance(RateModel.load(_model_file(tmp_path, payload)), RuleBarrierModel)


@pytest.mark.unit
def test_unknown_model_class_or_type_is_rejected(tmp_path):
    payload = _barrier_model().as_dict()
    payload["@module"] = "kmcpy.nowhere"
    payload["@class"] = "NoSuchModel"
    with pytest.raises(ValueError, match="Cannot import model class 'kmcpy.nowhere.NoSuchModel'"):
        RateModel.load(_model_file(tmp_path, payload))
    with pytest.raises(ValueError, match="Unknown model type 'mystery'"):
        RateModel.load(_model_file(tmp_path, {"model_type": "mystery"}))
    with pytest.raises(ValueError, match="names no model class"):
        RateModel.load(_model_file(tmp_path, {}))


def _model_file(tmp_path, payload):
    """A model file with the current header around ``payload``."""
    path = tmp_path / "model.json"
    dumpfn({"filetype": MODEL_FILETYPE, "format_version": MODEL_FORMAT_VERSION, **payload}, path)
    return path


@pytest.mark.unit
def test_subclass_from_file_loads_its_own_class(tmp_path):
    model_file = tmp_path / "model.json"
    _barrier_model().to(str(model_file))
    assert isinstance(RuleBarrierModel.from_file(model_file), RuleBarrierModel)
    assert loadfn(model_file, cls=None)["@class"] == "RuleBarrierModel"
