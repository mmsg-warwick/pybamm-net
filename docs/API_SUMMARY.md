# How models are built in pybamm-net: API summary

Rewritten Dec 26, 2026, after the redesign of the API (step 14 of the brief).
The examples were run when this was written.

## The idea

What is not arguable is built in. What is arguable is specified. Everything
is built consistently from there.

A model is made in six steps:

| Step | You write | What it says |
| --- | --- | --- |
| 1. Geometry | `Region` | where things are, with no shape yet |
| 2. Species | `Species`, `Phase` | what is in each region; each species has a balance |
| 3. Couplings | `Reaction` | what turns into what, as an equation |
| 4. Constitutive | `PhaseLaws`, `ReactionLaws`, `Constitutive` | the laws that are arguable, by slot |
| 5. Parameters | `pybamm.ParameterValues` | values, under names that the model generates |
| 6. Model | `Model`, with a representation | a PyBaMM model, built when it is made |

Steps 1 to 4 are the definition of a model. It is data, and does not use
PyBaMM. The representation says what shape the regions have (`SingleParticle`,
`PorousStack`), and `Model` writes the equations for it: the balances, their
boundary conditions, the initial conditions, the events and the output
variables.

## Basic use: the prebuilt cells

```python
import pybamm
import pybamm_net as net

model = net.FullCell()  # or net.FullCellWithSEI()
solution = pybamm.Simulation(model).solve([0, 600])

experiment = pybamm.Experiment(["Discharge at C/2 for 20 minutes", "Rest for 10 minutes"])
values = model.default_parameter_values
values["Electrolyte reference diffusivity [m2.s-1]"] = 0.5e-10
solution = pybamm.Simulation(model, parameter_values=values, experiment=experiment).solve()
```

- `net.FullCell()`: graphite, NMC and electrolyte, with one intercalation
  reaction in each electrode. Default parameters: `LGM50_NET`.
- `net.FullCellWithSEI()`: the same with a growing layer on the negative
  particles. Default parameters: `LGM50_NET_SEI`.
- `net.models` and `net.parameter_sets` list them, by entry point.
- `print(model)` shows what a model is made of; `model.describe_parameters()`
  lists its parameters with what each one is.
- `net.dfn_parameter_values(model)`: the parameters with which PyBaMM's DFN
  is a cell without a layer.

## Advanced use: a model from its blocks

The cell without an SEI, in full:

```python
import pybamm_net as net

# 1. Geometry
negative_particle = net.Region("negative particle")
positive_particle = net.Region("positive particle")
pores = net.Region("pores")

# 2. Species, and the phase they make in each region
lattice = net.Species("lattice", charge=1)
Li = net.Species("Li")
e = net.Species("e-", charge=-1)
solvent = net.Species("solvent")
Li_ion = net.Species("Li+", charge=1)
anion = net.Species("anion", charge=-1)

graphite = net.Phase("graphite", negative_particle, [lattice, Li, e])
nmc = net.Phase("NMC", positive_particle, [lattice, Li, e])
electrolyte = net.Phase("electrolyte", pores, [solvent, Li_ion, anion])

# 3. Couplings
negative = net.Reaction(
    "negative intercalation", graphite[Li] >> electrolyte[Li_ion] + graphite[e]
)
positive = net.Reaction("positive intercalation", nmc[Li] >> electrolyte[Li_ion] + nmc[e])


# 4. Constitutive laws, by slot
def active_material(terms):
    return net.PhaseLaws(
        mixing=net.RedlichKister(Li, lattice, terms=terms),
        transport=[net.LatticeDiffusion(Li), net.Conduction(e), net.Immobile(lattice)],
    )


laws = net.Constitutive(
    {
        graphite: active_material(13),
        nmc: active_material(9),
        electrolyte: net.PhaseLaws(
            mixing=net.SolvationMixture(solvent, Li_ion, anion),
            transport=net.TwoCarrierTransport(Li_ion, anion, medium=solvent),
        ),
    },
    defaults=net.Defaults(
        mechanics=net.Incompressible(),
        charge=net.Electroneutral(),
        kinetics=net.ButlerVolmer(),
        volume=net.VolumeConserving(),
    ),
)

# 6. The model, for a representation of its geometry
model = net.Model(
    phases=[graphite, nmc, electrolyte],
    reactions=[negative, positive],
    constitutive=laws,
    representation=net.PorousStack(
        layers=["negative electrode", "separator", "positive electrode"],
        pores=pores,
        spheres={
            negative_particle: "negative electrode",
            positive_particle: "positive electrode",
        },
        uniform_in_particle=[e],
    ),
    terminals=(graphite[e], nmc[e]),
)

# 5. Parameters: the names are those that the model generated
values = net.parameter_sets["LGM50_NET"]()
```

The SEI is an addition to this script: a region, a phase, four reactions in
place of negative intercalation, their laws, and `shells={layer:
negative_particle}` in the representation. See
`src/pybamm_net/prebuilt/cells.py`, which is both cells written this way.

## The blocks

**Declarations** (`pybamm_net.definition`)

- `Region(name)`.
- `Species(name, charge=0)`.
- `Phase(name, region, species)`. `phase[species]` is a species of a phase,
  for reactions and terminals.
- `Reaction(name, equation)`, with the equation written with `>>`, `+` and
  integer multiples. `reaction.charge_into(phase)` is the charge that it puts
  into a phase each time it runs forwards. The direction of writing sets the
  sign of its rate, of its Gibbs energy and of its equilibrium potential, and
  nothing else.

**Laws of a phase** (`PhaseLaws`), by slot

| Slot | Laws | What it fixes |
| --- | --- | --- |
| `mixing` | `LatticeGas`, `RedlichKister`, `SolvationMixture`, `MeasuredMixing` | the free energy of mixing, and which species carry volume |
| `mechanics` | `Incompressible` | the species that fills the rest |
| `charge` | `Electroneutral` | the species that balances the charge |
| `transport` | `LatticeDiffusion`, `TwoCarrierTransport`, `Conduction`, `Immobile` | the flux of every species |

**Laws of a reaction** (`ReactionLaws`), by slot

| Slot | Laws |
| --- | --- |
| `kinetics` | `ButlerVolmer`, `OneWay(law, direction)`, `Equilibrium` |
| `volume` | `VolumeConserving` |

`Constitutive(laws, defaults=Defaults(...))` holds them. A definition is
checked when it is made: every species must be accounted for, by a balance or
by a law that fixes it, and `IncompleteModelError` says which one is not.

**Representations** (`pybamm_net.representation`)

- `SingleParticle(sphere, reservoir)`: one particle in a reservoir that keeps
  its composition, at a given potential.
- `PorousStack(layers, pores, spheres, shells, uniform_in_particle,
  effective)`: porous layers between two collectors, with spherical particles
  and, optionally, a shell on them that grows. `Bruggeman` is the rule for
  effective properties.

**Model** (`pybamm_net.Model`)

- `Model(phases, reactions, constitutive, representation, terminals=None,
  name=None, default_parameter_values=None)`. It is a
  `pybamm.lithium_ion.BaseModel`.
- `model.definition`, `model.representation`, `model.placements` (where each
  reaction takes place, deduced from the geometry),
  `model.parameter_descriptions`, `model.describe_parameters()`.
- `Definition(phases, reactions, constitutive, terminals)` makes a definition
  without building it, and `Model.from_definition(definition, representation)`
  builds one for several representations.

## Conventions that matter when giving parameters

- A reaction parameter is for the equation as written. Turning the equation
  round changes the sign of its Gibbs energy and swaps its charge-transfer
  coefficients. The description of each parameter states the equation.
- For a reaction that puts the charge q > 0 into phase b and takes it from
  phase a, the overpotential is (phi_a - phi_b) - U, with
  U = (R T / (q F)) (delta_g + sum of nu ln a).
- Potentials are electrostatic. The potential of the electrolyte against
  lithium, as in the DFN, is phi + (R T / F) (f(y) - f(y_ref)).
- A coefficient of a law (a diffusivity, a mobility, an exchange-current
  density) may be a number or a function of the composition.
- The laws take mobilities, not measured diffusivities or conductivities:
  those contain a thermodynamic factor that the free energy already fixes.
  `MeasuredMixing` is the one law that reads a measurement, an open-circuit
  potential, because that curve is the free energy itself.

## What is underneath

The builder writes the equations with internal layers, which depend downward
only and are not part of the API: `geometry` (domains, the growing shell),
`species` (the structure of a balance, the homogenisation rule),
`constitutive` (the functions behind each law, effective properties, bounded
unknowns and events) and `reactions` (kinetics).

## Not built yet

A model says so when it meets one of these:

- a reaction among three phases, or within one (plating, gas generation);
- two phases that meet in more than one place;
- a shell that is not a mixed conductor on a lattice, or more than one
  product;
- a reaction that does not conserve volume, which makes the electrolyte flow;
- a potential that varies within a particle;
- `solve_for=`, the choice of the variables that are solved for.

## Examples

`examples/01-quick-start.ipynb` to `examples/07-a-cell-and-the-dfn.ipynb`,
listed in the README.
