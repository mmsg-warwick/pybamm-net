import ast
import importlib
from pathlib import Path

import pytest

import homogenised_sei

# Bottom to top: each layer may import only from the layers before it.
LAYERS = ["geometry", "species", "constitutive", "reactions", "assembly"]
SRC = Path(homogenised_sei.__file__).parent


def test_version():
    assert isinstance(homogenised_sei.__version__, str)


@pytest.mark.parametrize("layer", LAYERS)
def test_layers_import(layer):
    importlib.import_module(f"homogenised_sei.{layer}")


@pytest.mark.parametrize("group", ["models", "parameter_sets"])
def test_entry_points(group):
    entries = getattr(homogenised_sei, group)
    assert entries.group == group
    for name in entries:
        assert entries[name] is not None
    with pytest.raises(KeyError):
        entries["not registered"]


def test_registered_entry_points():
    from homogenised_sei.assembly import FullCell
    from homogenised_sei.parameters.lgm50_net import get_parameter_values

    assert homogenised_sei.models["FullCell"] is FullCell
    assert homogenised_sei.parameter_sets["LGM50_NET"] is get_parameter_values


def _imported_layers(path: Path) -> set[str]:
    """Layers of this package imported by the module at ``path``."""
    package = ["homogenised_sei", *path.relative_to(SRC).parts[:-1]]
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            module = ".".join([*base, *filter(None, [node.module])])
            modules = [module, *(f"{module}.{alias.name}" for alias in node.names)]
        else:
            continue
        for module in modules:
            parts = module.split(".")
            if parts[0] == "homogenised_sei" and len(parts) > 1 and parts[1] in LAYERS:
                found.add(parts[1])
    return found


@pytest.mark.parametrize("layer", LAYERS)
def test_layers_depend_downward_only(layer):
    allowed = set(LAYERS[: LAYERS.index(layer) + 1])
    for path in (SRC / layer).rglob("*.py"):
        upward = _imported_layers(path) - allowed
        assert not upward, f"{path.relative_to(SRC)} imports from {sorted(upward)}"


def test_layer_check_sees_relative_imports(tmp_path, monkeypatch):
    module = tmp_path / "species" / "bad.py"
    module.parent.mkdir()
    module.write_text("from ..assembly import x\nfrom .. import reactions\n")
    monkeypatch.setattr(f"{__name__}.SRC", tmp_path)
    assert _imported_layers(module) == {"assembly", "reactions"}
