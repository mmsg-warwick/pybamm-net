# pybamm-net

Non-equilibrium thermodynamics (NET) in [PyBaMM](https://pybamm.org): battery
models assembled from declared species, phases and reactions. The first is the
homogenised model of Manmi, Pohl, Landstorfer and Brosa Planella, *A Homogenised Model for SEI
Growth in Porous Electrodes*.

A model is declared, not written: species and the phases they make, the
layers those phases are mixed in, the reactions between them and the
constitutive laws. What is not arguable, such as
conservation, is built in; what is arguable is specified; the equations are
derived from there. The design and scope are in
[docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md), and a summary of the API in
[docs/API_SUMMARY.md](docs/API_SUMMARY.md).

Two cells are ready to solve: `FullCell`, without an SEI, and
`FullCellWithSEI`, with a growing SEI on the graphite.

```python
import pybamm
import pybamm_net as net

solution = pybamm.Simulation(net.FullCell()).solve([0, 600])
solution.plot(["Voltage [V]", "Electrolyte concentration of Li+ [mol.m-3]"])

with_sei = pybamm.Simulation(net.FullCellWithSEI()).solve([0, 600])
print(with_sei["X-averaged SEI thickness [m]"].entries[-1])
```

## Examples

The notebooks in [examples/](examples/) show each feature, with their outputs:

| Notebook | What it shows |
| --- | --- |
| [01-quick-start](examples/01-quick-start.ipynb) | the prebuilt cells: a discharge, parameters, experiments, a month of SEI growth |
| [02-declaring-a-model](examples/02-declaring-a-model.ipynb) | species, phases, the layers they are mixed in, and reactions written as equations |
| [03-the-laws-of-a-model](examples/03-the-laws-of-a-model.ipynb) | the constitutive laws of each phase and reaction, by slot, and what they leave to solve for |
| [04-building-a-cell](examples/04-building-a-cell.ipynb) | the cell from its blocks: porous layers, the scale separation, terminals, parameters, experiments |
| [05-a-layer-that-grows](examples/05-a-layer-that-grows.ipynb) | the SEI as an addition to the cell: a third phase in shells, four reactions, growth and volume |
| [06-a-cell-and-the-dfn](examples/06-a-cell-and-the-dfn.ipynb) | the Doyle-Fuller-Newman model that a cell amounts to, and a free energy of mixing read off an open-circuit potential |
| [07-a-phase-separating-electrode](examples/07-a-phase-separating-electrode.ipynb) | an active material that separates into two phases (`net.CahnHilliard`), with the parameter set `LFP_like_NET` |

## Install

```bash
uv sync
```

Requires Python 3.11 to 3.15 and PyBaMM 26.12 or later.

## Develop

```bash
uv run pytest        # tests
uv run ruff check .  # lint
uv run ruff format .  # format, also the code in the notebooks and in the docs
uv run pytest --nbmake examples  # run the example notebooks
uv run pre-commit install  # once: lint and format on every commit
```

The same checks run on GitHub for every pull request and on `main`
(`.github/workflows/tests.yml`): lint and format, the tests on Linux with
Python 3.11 and 3.15, the two ends of the range that PyBaMM supports, the
fast tests on macOS and Windows, and the example notebooks.

## Layout

| Package | Responsibility |
| --- | --- |
| `pybamm_net.definition` | species, phases, reactions and laws, and the geometry (layers, the phases mixed in each, which of them meet): the definition of a model, as data that does not use PyBaMM |
| `pybamm_net.representation` | the scale separation: how each phase is resolved (spheres, shells, an effective medium) and on which scale each species moves |
| `pybamm_net.builder` | `Model`: a definition and a representation built into a PyBaMM model |
| `pybamm_net.prebuilt` | the cells that are ready to solve, and the DFN that a cell amounts to |
| `pybamm_net.parameters` | parameter sets |

Underneath the builder are internal layers, each importing only from those
below it: `reactions` (kinetics), `constitutive` (thermodynamics, transport,
effective properties), `species` (generic balances) and `geometry` (domains).

## Licence

BSD-3-Clause, see [LICENSE](LICENSE).
