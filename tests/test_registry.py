"""kmcpy.registry.Registry: the names input and model files use for classes and functions."""

import pytest

from kmcpy.registry import Registry


class First:
    pass


class Second:
    pass


def test_load_imports_paths_and_names_unknown_entries():
    registry = Registry("thing", {"ordered": "collections.OrderedDict", "first": First})
    import collections

    assert registry.load("ordered") is collections.OrderedDict
    assert registry.load("first") is First
    with pytest.raises(ValueError, match=r"Unknown thing 'third'\. Available: \['first', 'ordered'\]"):
        registry.load("third")
    with pytest.raises(ValueError, match="Cannot import thing 'missing'"):
        Registry("thing", {"missing": "kmcpy.nowhere.Nothing"}).load("missing")


def test_name_of_gives_the_first_name_of_a_class_or_its_path():
    registry = Registry("thing", {"new": f"{__name__}.First", "old": First, "second": Second})
    assert registry.name_of(First) == "new"
    assert registry.name_of(Second) == "second"
    assert registry.name_of(int) is None


def test_register_refuses_another_entry_under_a_taken_name():
    registry = Registry("thing")
    registry.register("first")(First)
    registry.register("first")(First)  # the same class again is fine
    with pytest.raises(ValueError, match="Thing 'first' is already registered"):
        registry.register("first")(Second)
    registry.register("first", replace=True)(Second)
    assert registry.load("first") is Second
