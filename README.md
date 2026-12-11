# pybamm-net

Non-equilibrium thermodynamics (NET) in [PyBaMM](https://pybamm.org): battery
models assembled from declared species, phases and reactions. The first is the
homogenised model of Manmi, Pohl, Landstorfer and Brosa Planella, *A Homogenised Model for SEI
Growth in Porous Electrodes*.

There are two models of the cell: `FullCell`, without an SEI, and `FullCellWithSEI`,
with a growing SEI on the negative particles. `GrowthLimitedSEI` is the reduced
model B of one particle and its layer, a check on the second. An electrode of `FullCell`
can have an active material that changes phase, as LiFePO4 does
(`phase_separating="positive"`, with the example parameter set `LFP_like_NET`). The design
and scope are in [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).

```python
import pybamm
from pybamm_net.assembly import FullCell, FullCellWithSEI

solution = pybamm.Simulation(FullCell()).solve([0, 600])
solution.plot()

with_sei = pybamm.Simulation(FullCellWithSEI()).solve([0, 600])
print(with_sei["X-averaged SEI thickness [m]"].entries[-1])
```

## Examples

The notebooks in [examples/](examples/) show each feature, with their outputs:

| Notebook | What it shows |
| --- | --- |
| [01-mixing-functions](examples/01-mixing-functions.ipynb) | lattice gas, solvation mixture, Redlich-Kister, mixing functions from an open-circuit potential, adding your own |
| [02-building-a-model](examples/02-building-a-model.ipynb) | species, phases, domains, transport closures, effective properties and a generated balance |
| [03-full-cell](examples/03-full-cell.ipynb) | the SEI-free full cell, lithium conservation, kinetics, pluggable rules and mixing functions |
| [04-experiments](examples/04-experiments.ipynb) | constant current, voltage and power steps, and rests |
| [05-measured-properties-and-dfn](examples/05-measured-properties-and-dfn.ipynb) | measured property functions, the comparison with PyBaMM's DFN, potentials against lithium |
| [06-reactions](examples/06-reactions.ipynb) | declaring reactions over species, equilibrium potentials, the reactions of the SEI, one-sided kinetics |
| [07-building-the-dfn](examples/07-building-the-dfn.ipynb) | the DFN-equivalent model assembled by hand from declarations, against `FullCell` and PyBaMM's DFN |
| [08-a-layer-on-a-particle](examples/08-a-layer-on-a-particle.ipynb) | a shell on a particle: diffusion across it, a layer that grows, its potential solved as a field, layers that grow out of the electrolyte and close the pore |
| [09-a-cell-with-sei](examples/09-a-cell-with-sei.ipynb) | the full cell with a growing SEI: a discharge, storage, cycling, and the layer switched off |
| [10-figures-of-the-paper](examples/10-figures-of-the-paper.ipynb) | the three figures of the paper: the limit of a DFN model, lithium over a month of daily use, a year of storage against the reduced model B |
| [11-a-phase-separating-electrode](examples/11-a-phase-separating-electrode.ipynb) | an active material that changes phase: the miscibility gap and the gradient energy, a front moving through a particle, and an LFP-like cell against one that does not separate |

## Install

```bash
uv sync
```

Requires Python 3.11 to 3.15 and PyBaMM 26.12 or later.

## Develop

```bash
uv run pytest        # tests
uv run ruff check .  # lint
uv run pytest --nbmake examples  # run the example notebooks
```

## Layout

The package is layered, and each layer imports only from the layers below it:

| Layer | Package | Responsibility |
| --- | --- | --- |
| 5 | `pybamm_net.assembly` | submodels, cell boundary conditions, PyBaMM models |
| 4 | `pybamm_net.reactions` | stoichiometry, kinetics, interface conditions |
| 3 | `pybamm_net.constitutive` | thermodynamics, transport closures, effective properties |
| 2 | `pybamm_net.species` | species and phase declarations, generic conservation |
| 1 | `pybamm_net.geometry` | domains, meshes, transport scales |

## Licence

BSD-3-Clause, see [LICENSE](LICENSE).
