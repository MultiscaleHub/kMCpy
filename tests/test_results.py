"""Results, the HDF5 result file, trajectories, settings and old input files."""

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
from monty.serialization import dumpfn

import kmcpy
from kmcpy.cli.main import main as kmcpy_main
from kmcpy.io.files import load_raw_data
from kmcpy.simulator import SimulationSettings
from kmcpy.simulator.result_file import RESULTS_FILETYPE, RESULTS_FORMAT_VERSION, LatticeResultsWriter
from kmcpy.cli.convert import upgrade_input
from kmcpy.simulator.input_file import INPUT_FORMAT_VERSION
from kmcpy.simulator.tracker import CallbackExecutionError
from kmcpy.structure import Occupation

FILES = Path(__file__).parent / "files"
CIF = FILES / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif"
EVENTS = dict(cutoffs={("Na+", "Na+"): 4.0, ("Na+", "Si4+"): 4.0}, site="Na1")


@pytest.fixture(scope="module")
def supercell():
    return kmcpy.LatticeStructure.from_cif(
        CIF, {"Na": ["Na", "X"], "Si": ["Si", "P"]}, primitive=True
    ).make_supercell((2, 1, 1))


def _simulation(supercell, model=None, **settings):
    run = dict(temperature=573.0, kmc_passes=6, equilibration_passes=1, random_seed=3, attempt_frequency=5e12)
    run.update(settings)
    return kmcpy.Simulation(
        supercell,
        events=kmcpy.HopEvents(**EVENTS),
        model=model if model is not None else kmcpy.RuleBarrierModel.constant_barrier(300.0),
        occupation=Occupation.random(supercell, {"Na": 0.75}, seed=1),
        **run,
    )


def _occupied_fraction(state, step, time):
    return float(np.mean(np.asarray(state.occupations) == 0))


def _assert_same(loaded, results):
    assert loaded.series.equals(results.series)
    assert loaded.properties == results.properties
    assert loaded.final_occupation == results.final_occupation
    np.testing.assert_array_equal(loaded.final_displacement, results.final_displacement)
    np.testing.assert_array_equal(loaded.final_hop_counter, results.final_hop_counter)
    assert (loaded.final_step, loaded.final_time) == (results.final_step, results.final_time)
    assert loaded.settings == results.settings
    assert loaded.units == results.units
    assert loaded.complete and results.complete


# --- Settings ----------------------------------------------------------------


@pytest.mark.unit
def test_settings_are_validated_and_round_trip():
    settings = SimulationSettings(
        temperature=300.0,
        kmc_passes=10,
        builtin_properties=["msd", "conductivity"],
        property_callbacks=[{"callable": "tests.test_results:_occupied_fraction", "interval": 5}],
        trajectory_keyframe_interval=100,
        trajectory_events=True,
    )
    assert settings.builtin_properties == ("msd", "conductivity")
    assert settings.builtin_enabled["msd"] and not settings.builtin_enabled["havens_ratio"]
    assert SimulationSettings.from_dict(settings.as_dict()) == settings

    for bad, error in (
        (dict(temperature=-1.0), "temperature must be positive"),
        (dict(kmc_passes=-1), "kmc_passes"),
        (dict(rate_sum="pairwise"), "rate_sum"),
        (dict(builtin_properties=["msd", "speed"]), "speed"),
        (dict(trajectory_events=True), "trajectory_keyframe_interval"),
    ):
        with pytest.raises(ValueError, match=error):
            SimulationSettings(**{"temperature": 300.0, "kmc_passes": 1, **bad})


# --- Results and the result file ---------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("model", ["rules", "lce"])
def test_result_file_holds_what_the_run_returns(supercell, tmp_path, model):
    simulation = _simulation(
        supercell,
        model=FILES / "input" / "model.json" if model == "lce" else None,
        trajectory_keyframe_interval=10,
        trajectory_events=True,
    )
    simulation.attach(_occupied_fraction, interval=5)
    simulation.attach(lambda state, step, time: {"step": step, "sites": [0, 1]}, interval=9, name="as_json")
    results = simulation.run(output=tmp_path / "run.h5")

    assert results.path == tmp_path / "run.h5"
    assert results.random_seed == 3 and results.time > 0
    assert len(results.series) == 6  # once per pass by default
    assert results.transport("start").conductivity == results.series["conductivity"].iloc[-1]
    assert len(results.blocks) == 6  # one block per pass: 6 passes, n_blocks=10
    assert results.conductivity == results.transport("blocks").conductivity
    assert np.isfinite(results.conductivity_error)
    assert [record["value"] for record in results.properties["as_json"]][-1]["sites"] == [0, 1]
    assert isinstance(results.final_occupation, Occupation)
    assert results.final_occupation.counts()["Na"] == 12

    with h5py.File(tmp_path / "run.h5") as handle:
        assert handle.attrs["filetype"] == RESULTS_FILETYPE
        assert handle.attrs["format_version"] == RESULTS_FORMAT_VERSION
        assert handle.attrs["complete"]
        assert handle.attrs["random_seed"] == 3
        assert handle["trajectory/event"].dtype == np.int32
        assert handle["events/sites"].shape == (len(simulation.resolved_events()), 2)  # to replay the log
        assert "values_in" in json.loads(handle["simulation"][()])["occupation"]  # a dataset, not JSON text

    loaded = kmcpy.Results.from_file(tmp_path / "run.h5")
    _assert_same(loaded, results)
    assert loaded.simulation["occupation"] == results.simulation["occupation"]
    assert loaded.versions["kmcpy"] == kmcpy.__version__
    np.testing.assert_array_equal(loaded.trajectory.events, results.trajectory.events)

    # Results.to writes the same file from memory.
    results.to(tmp_path / "copy.h5")
    copy = kmcpy.Results.from_file(tmp_path / "copy.h5")
    _assert_same(copy, results)
    np.testing.assert_array_equal(copy.trajectory.times, results.trajectory.times)


@pytest.mark.unit
def test_index_datasets_are_int64_beyond_2_31(tmp_path):
    settings = SimulationSettings(temperature=300.0, kmc_passes=1)
    big = 2**31 + 1
    writer = LatticeResultsWriter(tmp_path / "big.h5", settings=settings, simulation={}, event_sites=np.array([[0, big]]))
    writer.start_trajectory(keyframe_interval=1, start_step=0, n_sites=2, n_events=big)
    writer.append_events(np.array([big - 1]), np.array([0.5]))
    writer.close()
    with h5py.File(tmp_path / "big.h5") as handle:
        assert handle["events/sites"].dtype == np.int64 and handle["events/sites"][0, 1] == big
        assert handle["trajectory/event"].dtype == np.int64 and handle["trajectory/event"][0] == big - 1


@pytest.mark.integration
def test_keyframes_alone_store_no_event_sites(supercell, tmp_path):
    results = _simulation(supercell, trajectory_keyframe_interval=10).run(output=tmp_path / "run.h5")
    with h5py.File(tmp_path / "run.h5") as handle:
        assert "events/sites" not in handle and len(handle["trajectory/keyframe_step"]) > 1
    loaded = kmcpy.Results.from_file(tmp_path / "run.h5")
    assert not loaded.trajectory.has_events
    assert loaded.trajectory.occupation_at(int(loaded.trajectory.keyframe_steps[-1])) == results.trajectory.occupation_at(
        int(results.trajectory.keyframe_steps[-1])
    )


@pytest.mark.integration
def test_trajectory_replays_every_step(supercell, tmp_path):
    simulation = _simulation(supercell, trajectory_keyframe_interval=25, trajectory_events=True)
    simulation.attach(lambda state, step, time: (list(state.occupations), time), interval=7, name="occ")
    results = simulation.run(output=tmp_path / "run.h5")

    for trajectory in (results.trajectory, kmcpy.Results.from_file(tmp_path / "run.h5").trajectory):
        start = trajectory.start_step
        # The start of production, then every step that is a multiple of 25.
        assert trajectory.keyframe_steps[0] == start
        assert np.all(trajectory.keyframe_steps[1:] % 25 == 0)
        assert np.all(np.diff(trajectory.keyframe_steps[1:]) == 25)
        assert trajectory.last_step == results.final_step
        assert len(trajectory.events) == results.final_step - start
        for record in results.properties["occ"]:
            occupations, time = record["value"]
            assert list(trajectory.occupation_at(record["step"])) == occupations
            assert trajectory.times[record["step"] - start - 1] == time
        assert trajectory.occupation_at(trajectory.last_step) == results.final_occupation

        frames = list(trajectory.frames(every=7))
        assert [step for step, _, _ in frames] == list(range(start, trajectory.last_step + 1, 7))
        for step, time, occupation in frames[1:]:
            assert occupation == trajectory.occupation_at(step)
        assert len(list(trajectory.frames())) == len(trajectory.keyframe_steps)
        with pytest.raises(ValueError, match="outside the recorded steps"):
            trajectory.occupation_at(start - 1)


@pytest.mark.integration
def test_trajectory_with_keyframes_only(supercell):
    results = _simulation(supercell, trajectory_keyframe_interval=20).run()
    trajectory = results.trajectory

    assert not trajectory.has_events
    step = int(trajectory.keyframe_steps[1])
    assert len(trajectory.occupation_at(step)) == supercell.n_active_sites
    with pytest.raises(ValueError, match="keyframes only"):
        trajectory.occupation_at(step + 1)
    assert _simulation(supercell).run().trajectory is None


@pytest.mark.integration
def test_recorded_simulation_runs_again_the_same_way(supercell, tmp_path):
    results = _simulation(supercell, equilibration_passes=2).run(output=tmp_path / "run.h5")

    recorded = kmcpy.Results.from_file(tmp_path / "run.h5").simulation
    # The occupation the run started from, before equilibration.
    start = Occupation.random(supercell, {"Na": 0.75}, seed=1).as_dict()
    assert recorded["occupation"] == {key: start[key] for key in ("values", "active_site_fingerprint")}
    again = kmcpy.Simulation.from_dict(recorded).run()
    assert again.series.equals(results.series)
    assert again.final_occupation == results.final_occupation



@pytest.mark.integration
def test_an_event_library_is_stored_as_datasets_and_runs_again(supercell, tmp_path):
    import json

    library = kmcpy.HopEvents(**EVENTS).generate(supercell)
    simulation = _simulation(supercell)
    simulation.events = library
    results = simulation.run(output=tmp_path / "run.h5")
    with h5py.File(tmp_path / "run.h5") as handle:
        assert json.loads(handle["simulation"][()])["events"]["arrays_in"] == "events/library"
        np.testing.assert_array_equal(handle["events/library/local_sites"][()], library.local_sites)
    loaded = kmcpy.Results.from_file(tmp_path / "run.h5")
    again = kmcpy.Simulation.from_dict(loaded.simulation)
    np.testing.assert_array_equal(again.events.mobile_site_indices, library.mobile_site_indices)
    np.testing.assert_array_equal(again.events.local_offsets, library.local_offsets)
    rerun = again.run()
    assert rerun.series.equals(results.series)
    assert rerun.final_occupation == results.final_occupation
    loaded.to(tmp_path / "copy.h5")  # written again from the loaded arrays
    assert kmcpy.Results.from_file(tmp_path / "copy.h5").simulation["events"].keys() == loaded.simulation["events"].keys()

@pytest.mark.integration
def test_simulation_input_file_round_trip(supercell, tmp_path):
    simulation = _simulation(supercell, builtin_properties=["msd", "conductivity"])
    simulation.to(tmp_path / "input.yaml")

    reloaded = kmcpy.Simulation.from_file(tmp_path / "input.yaml")
    assert reloaded.settings == simulation.settings
    assert reloaded.lattice_structure.n_active_sites == supercell.n_active_sites
    first, second = simulation.run(), reloaded.run()
    assert first.series.equals(second.series)
    assert first.series["havens_ratio"].isna().all() and not np.isnan(first.msd)


@pytest.mark.integration
def test_stopped_run_keeps_what_was_written(supercell, tmp_path):
    def fail_late(state, step, time):
        if step > 60:
            raise RuntimeError("stop")

    simulation = _simulation(supercell, kmc_passes=20)
    simulation.attach(fail_late, interval=1, store=False)
    with pytest.raises(CallbackExecutionError):
        simulation.run(output=tmp_path / "run.h5")

    stopped = kmcpy.Results.from_file(tmp_path / "run.h5")
    assert not stopped.complete
    assert 0 < len(stopped.series) < 20


@pytest.mark.integration
def test_write_interval_sets_how_often_the_file_is_written(supercell, tmp_path, monkeypatch):
    from kmcpy.simulator.result_file import ResultsWriter

    writes = []
    append = ResultsWriter.append_series
    monkeypatch.setattr(ResultsWriter, "append_series", lambda self, rows: (writes.append(1), append(self, rows))[1])
    every_pass = _simulation(supercell, kmc_passes=12, write_interval=0).run(output=tmp_path / "every.h5")
    assert len(writes) == 12 + 1  # after each pass, and at the end
    writes.clear()
    _simulation(supercell, kmc_passes=12, write_interval=1e9).run(output=tmp_path / "end.h5")
    assert len(writes) == 1  # only at the end
    end = kmcpy.Results.from_file(tmp_path / "end.h5")
    assert end.complete and end.series.equals(every_pass.series)
    assert end.final_occupation == every_pass.final_occupation
    np.testing.assert_array_equal(end.final_displacement, every_pass.final_displacement)
    np.testing.assert_array_equal(end.final_hop_counter, every_pass.final_hop_counter)
    with pytest.raises(ValueError, match="write_interval"):
        SimulationSettings(temperature=300.0, kmc_passes=1, write_interval=-1)


@pytest.mark.integration
def test_a_run_with_a_file_keeps_only_unwritten_samples(supercell, monkeypatch):
    from kmcpy.simulator import tracker as tracker_module
    from kmcpy.simulator.engine import KMCEngine

    monkeypatch.setattr(tracker_module, "EVENT_BUFFER_STEPS", 50)
    simulation = _simulation(
        supercell, kmc_passes=12, name="nameless", write_interval=0,
        trajectory_keyframe_interval=20, trajectory_events=True,
    )
    simulation.attach(_occupied_fraction, interval=5, name="na")
    engine = KMCEngine(simulation)
    results = engine.run(output="nameless.h5")
    assert results.path == Path("nameless.h5") and Path("nameless.h5").exists()
    # Written samples and records left memory; the results hold them all.
    tracker = engine._active_tracker
    assert all(len(values) == 1 for values in tracker.series.values())
    assert len(tracker._property_records["na"]) == 1
    assert len(results.series) == 12 and len(results.properties["na"]) > 1
    assert results.series.equals(kmcpy.Results.from_file("nameless.h5").series)
    # Events were written in blocks as the buffer filled, none lost.
    assert len(results.trajectory.events) == 12 * engine.pass_length()

    # Without a file nothing is written and every sample stays in memory.
    in_memory = _simulation(supercell, kmc_passes=12, name="in_memory").run()
    assert in_memory.path is None and not Path("in_memory.h5").exists()
    assert in_memory.series.equals(results.series)


@pytest.mark.integration
def test_settings_callbacks_are_recorded(supercell):
    results = _simulation(
        supercell,
        property_callbacks=[{"callable": "tests.test_results:_occupied_fraction", "name": "na", "interval": 10}],
    ).run()
    assert results.properties["na"][0]["step"] % 10 == 0
    # Species index 0 is Na on the 16 Na sites (12 occupied) and Si on the 12 Si sites.
    assert results.properties["na"][-1]["value"] == pytest.approx(24 / 28)


# --- kMCpy 0.3/0.4 input files -------------------------------------------------


@pytest.mark.unit
def test_upgrade_input_converts_old_inputs():
    flat = dict(
        structure_file="nasicon.cif",
        site_mapping={"Na": ["Na", "X"]},
        supercell_shape=[2, 1, 1],
        convert_to_primitive_cell=True,
        event_file="events.json",
        model_file="model.json",
        initial_state_file="state.json",
        mobile_ion_specie="Na",
        mobile_ion_charge=1.0,
        elementary_hop_distance=3.5,
        temperature=573.0,
        name="old",
        builtin_property_enabled={"havens_ratio": False},
    )
    expected = {
        "format_version": INPUT_FORMAT_VERSION,
        "lattice_structure": {
            "structure": "nasicon.cif", "site_mapping": {"Na": ["Na", "X"]},
            "supercell_shape": [2, 1, 1], "primitive": True,
        },
        "events": "events.json",
        "model": "model.json",
        "occupation": "state.json",
        "run": {
            "temperature": 573.0, "name": "old", "kmc_passes": 10000, "output": "old.h5",
            "mobile_species": "Na", "mobile_charge": 1.0,
            "builtin_properties": [
                "msd", "jump_diffusivity", "tracer_diffusivity", "conductivity", "correlation_factor",
            ],
        },
    }
    for data in (flat, {"kmc": {"type": "lce", "lce": flat}}):
        converted, notes = upgrade_input(data)
        assert converted == expected and "flat Configuration fields -> sections" in notes

    sections = {
        "lattice_structure": {"structure": "x.cif", "basis_type": "chebyshev"},
        "model": "model.json",
        "state": "state.json",
        "run": {"temperature": 300, "output_dir": "results", "name": "a"},
    }
    upgraded, notes = upgrade_input(sections)
    assert "state: -> occupation:" in notes
    assert upgraded["occupation"] == "state.json" and "state" not in upgraded
    assert upgraded["lattice_structure"] == {"structure": "x.cif"}
    assert upgraded["run"] == {"temperature": 300, "output": str(Path("results") / "a.h5"), "name": "a"}

    assert upgrade_input(upgraded) == (upgraded, [])
    with pytest.raises(ValueError, match="format_version 99"):
        kmcpy.Simulation.from_dict({**upgraded, "format_version": 99})
    with pytest.raises(ValueError, match="kmcpy convert"):
        kmcpy.Simulation.from_dict(sections)
    with pytest.raises(ValueError, match="Unknown input fields"):
        upgrade_input({"temperatur": 300})


@pytest.mark.unit
def test_convert_command_writes_a_current_input(tmp_path):
    old = tmp_path / "old.yaml"
    dumpfn({"structure_file": "x.cif", "model_file": "m.json", "initial_state_file": "s.json",
            "temperature": 400.0, "output_dir": "out"} | {"name": "conv"}, old)
    # output_dir was not a flat 0.4 field; flat inputs keep their own fields only.
    with pytest.raises(ValueError, match="Unknown input fields"):
        kmcpy_main(["convert", str(old), "-o", str(tmp_path / "new.yaml")])

    dumpfn({"structure_file": "x.cif", "model_file": "m.json", "initial_state_file": "s.json",
            "temperature": 400.0, "name": "conv"}, old)
    assert kmcpy_main(["convert", str(old), "-o", str(tmp_path / "new.yaml")]) == 0
    converted = load_raw_data(tmp_path / "new.yaml")
    assert upgrade_input(converted) == (converted, [])
    assert converted["occupation"] == "s.json" and converted["run"]["output"] == "conv.h5"
    with pytest.raises(FileExistsError):
        kmcpy_main(["convert", str(old), "-o", str(tmp_path / "new.yaml")])


@pytest.mark.unit
def test_shared_writer_has_no_lattice_parts(tmp_path):
    from kmcpy.simulator import SimulationSettings
    from kmcpy.simulator.result_file import ResultsWriter

    writer = ResultsWriter(tmp_path / "shared.h5", settings=SimulationSettings(temperature=300, kmc_passes=1), simulation={})
    writer.append_series({"time": [1.0], "msd": [2.0]})
    writer.write_final_displacements(np.zeros((2, 3)), np.zeros(2), step=3, time=1.0, squared_hop_sum=np.ones(2))
    writer.finish()
    writer.close()
    with h5py.File(tmp_path / "shared.h5") as handle:
        assert handle.attrs["complete"]
        assert "events" not in handle and "trajectory" not in handle
        assert sorted(handle["final"]) == ["displacement", "hop_counter", "squared_hop_sum"]
        assert handle["series/msd"][()].tolist() == [2.0]


def test_a_run_and_its_transport_do_not_load_pandas(tmp_path):
    """pandas is slow to load; only the ``series`` and ``blocks`` tables need it."""
    code = f"""
import logging, sys
logging.basicConfig(level=logging.INFO)
import kmcpy
from kmcpy.structure import Occupation
lattice = kmcpy.LatticeStructure.from_cif(
    {str(CIF)!r}, {{"Na": ["Na", "X"], "Si": ["Si", "P"]}}, primitive=True
).make_supercell((2, 1, 1))
simulation = kmcpy.Simulation(
    lattice,
    events=kmcpy.HopEvents(**{EVENTS!r}),
    model=kmcpy.RuleBarrierModel.constant_barrier(300.0),
    occupation=Occupation.random(lattice, {{"Na": 0.75}}, seed=1),
    temperature=573.0, kmc_passes=4, random_seed=3, attempt_frequency=5e12,
)
simulation.run({str(tmp_path / "run.h5")!r})
results = kmcpy.Results.from_file({str(tmp_path / "run.h5")!r})
results.transport("blocks"), results.transport("start")
assert "pandas" not in sys.modules
assert list(results.series["time"]) == list(results.series_data["time"])
assert list(results.blocks["end_time"]) == list(results.block_data["end_time"])
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).parents[1])
    assert run.returncode == 0, run.stderr
    assert "Tracker Summary" in run.stderr
