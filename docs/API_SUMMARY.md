# How models are built in pybamm-net: API summary

Rewritten Dec 26, 2026, after the redesign of the API (step 14 of the brief),
with the geometry as layers of mixed phases, a separate scale separation
(step 14h) and `ForwardOnly` (step 14g).
The examples were run when this was written.

## The idea

What is not arguable is built in. What is arguable is specified. Everything
is built consistently from there.

A model is made in six steps:

| Step | You write | What it says |
| --- | --- | --- |
| 1. Species and phases | `Species`, `Phase` | what there is; each species has a balance |
| 2. Geometry | `PorousLayer`, `BulkLayer`, `Stack` | the layers, the phases mixed in each, and which of them meet |
| 3. Reactions | `Reaction` | what turns into what, as an equation |
| 4. Constitutive | `PhaseLaws`, `ReactionLaws`, `Constitutive` | the laws that are arguable, by slot |
| 5. Scale separation | `Multiscale`, with `Spheres`, `Shells`, `EffectiveMedium` | how each phase is resolved, and on which scale each species moves |
| 6. Model, then parameters | `Model`, `pybamm.ParameterValues` | a PyBaMM model, built when it is made; values under names that it generates |

There are three kinds of data, told apart by which kind of model needs them:

| Data | Says | Needed by |
| --- | --- | --- |
| Definition (steps 1, 3, 4) | species, phases, reactions, laws | every model |
| Geometry (step 2) | the layers, the phases in each, which meet | every model |
| Scale separation (step 5) | the idealised microstructure of each phase, and the scale of each species | models on two scales, in one dimension or three; not a model that resolves the microstructure |

The definition and the geometry are data, and do not use PyBaMM. `Model`
writes the equations: the balances, their boundary conditions, the initial
conditions, the events and the output variables.

## Basic use: the prebuilt cells

```python
import pybamm
import pybamm_net as net

model = net.FullCell()  # or net.FullCellWithSEI()
solution = pybamm.Simulation(model).solve([0, 600])

experiment = pybamm.Experiment(
    ["Discharge at C/2 for 20 minutes", "Rest for 10 minutes"]
)
values = model.default_parameter_values
values["Electrolyte reference diffusivity [m2.s-1]"] = 0.5e-10
solution = pybamm.Simulation(
    model, parameter_values=values, experiment=experiment
).solve()
```

- `net.FullCell()`: graphite, NMC and electrolyte, with one intercalation
  reaction in each electrode. Default parameters: `LGM50_NET`.
- `net.FullCellWithSEI()`: the same with a growing layer on the graphite. Default parameters: `LGM50_NET_SEI`.
- `net.models` and `net.parameter_sets` list them, by entry point.
- `print(model)` shows what a model is made of; `model.describe_parameters()`
  lists its parameters with what each one is.
- `net.dfn_parameter_values(model)`: the parameters with which PyBaMM's DFN
  is a cell without a layer.

A third parameter set, `LFP_like_NET`, has no prebuilt cell. It is for a cell
built from blocks whose positive active material, a phase called "LFP",
separates into two phases (`net.CahnHilliard`); its values are illustrative.
`examples/07-a-phase-separating-electrode.ipynb` builds that cell.

## Advanced use: a model from its blocks

The cell without an SEI, in full:

```python
import pybamm_net as net

# 1. Species and phases: what there is
lattice = net.Species("lattice", charge=1)
Li = net.Species("Li")
e = net.Species("e-", charge=-1)
solvent = net.Species("solvent")
Li_ion = net.Species("Li+", charge=1)
anion = net.Species("anion", charge=-1)

graphite = net.Phase("graphite", [lattice, Li, e])
nmc = net.Phase("NMC", [lattice, Li, e])
electrolyte = net.Phase("electrolyte", [solvent, Li_ion, anion])

# 2. Geometry: the layers, and the phases mixed in each. Two phases meet
separator = net.PorousLayer("separator", [electrolyte])
positive_electrode = net.PorousLayer("positive electrode", [nmc, electrolyte])
geometry = net.Stack(
    net.PorousLayer("negative electrode", [graphite, electrolyte]),
    separator,
    positive_electrode,
)

# 3. Reactions
negative = net.Reaction(
    "negative intercalation", graphite[Li] >> electrolyte[Li_ion] + graphite[e]
)
positive = net.Reaction(
    "positive intercalation", nmc[Li] >> electrolyte[Li_ion] + nmc[e]
)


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

# 5. Scale separation: how each phase is resolved, and where each species moves
resolution = {
    graphite: net.Spheres(micro=[Li], macro=[e]),
    nmc: net.Spheres(micro=[Li], macro=[e]),
    electrolyte: net.EffectiveMedium(macro=[Li_ion, anion]),
}

# 6. The model, then its parameters: the names are those that it generated
model = net.Model(
    geometry=geometry,
    reactions=[negative, positive],
    constitutive=laws,
    representation=net.Multiscale(resolution, macroscale="1D"),
    terminals=(graphite[e], nmc[e]),
)
values = net.parameter_sets["LGM50_NET"]()
```

The SEI is one more phase of the negative electrode, with its interfaces, its
reactions, its laws and its entry in the scale separation:

```python
product = net.Species("SEI product")
sei = net.Phase("SEI", [product, Li_ion, e])

# three phases in a layer: the pairs that meet are stated
geometry = net.Stack(
    net.PorousLayer(
        "negative electrode",
        [graphite, sei, electrolyte],
        interfaces=[(graphite, sei), (sei, electrolyte)],
    ),
    separator,
    positive_electrode,
)

# four reactions in place of negative intercalation
sei_intercalation = net.Reaction(
    "SEI intercalation", graphite[Li] >> sei[Li_ion] + graphite[e]
)
electron_transfer = net.Reaction("electron transfer", sei[e] >> graphite[e])
ion_transfer = net.Reaction("ion transfer", sei[Li_ion] >> electrolyte[Li_ion])
formation = net.Reaction(
    "formation", electrolyte[Li_ion] + electrolyte[solvent] + sei[e] >> sei[product]
)

# laws added to those of the cell
sei_laws = {
    sei: net.PhaseLaws(
        mixing=net.LatticeGas(Li_ion, product),
        transport=[net.TwoCarrierTransport(Li_ion, e), net.Immobile(product)],
    ),
    electron_transfer: net.ReactionLaws(kinetics=net.Equilibrium()),
    formation: net.ReactionLaws(kinetics=net.ForwardOnly(net.ButlerVolmer())),
}

# the layer is in shells, and both of its carriers move across a shell
resolution = resolution | {sei: net.Shells(micro=[Li_ion, e])}
```

Which spheres the shells are on is read from the interfaces, and `model.shape`
says so. A printed model lists every interface with the reactions on it:

```
graphite | SEI, in the negative electrode
    SEI intercalation, electron transfer
SEI | electrolyte, in the negative electrode
    ion transfer, formation
NMC | electrolyte, in the positive electrode
    positive intercalation
```

See `src/pybamm_net/prebuilt/cells.py`, which is both cells written this way.

## The blocks

**Declarations** (`pybamm_net.definition`)

- `Species(name, charge=0)`.
- `Phase(name, species)`: a material. It does not say where it is.
  `phase[species]` is a species of a phase, for reactions and terminals.
- `Reaction(name, equation)`, with the equation written with `>>`, `+` and
  integer multiples. `reaction.charge_into(phase)` is the charge that it puts
  into a phase each time it runs forwards. The direction of writing sets the
  sign of its rate, of its Gibbs energy and of its equilibrium potential, and
  nothing else. A reaction that runs both ways is written in the anodic
  direction; one that runs one way only is written the way it runs.

**Geometry** (`pybamm_net.definition`)

- `PorousLayer(name, phases, interfaces=None)`: a mixture of phases, each of
  which fills a part of the layer. It is symmetric: no phase is "the pores" or
  "the particles", and nothing says which is solid. The phases need not fill
  the layer; the rest is inert. Two phases meet. With three or more, the pairs
  that meet are stated in `interfaces`; a cracked layer is one more pair.
- `BulkLayer(name, phase)`: a layer filled by one phase, such as a lithium
  foil. It meets every phase of the layer next to it.
- `Stack(*layers)`: the layers, in order. The same phase in layers next to
  each other is one body. `stack.phases`, `stack.interfaces`,
  `stack.meet(a, b)`, `stack.neighbours(phase)`.
- A reaction between two phases takes place on their interface, and a face of
  a phase is known by what is on its other side: the definition never says
  "inner" or "outer".

**Laws of a phase** (`PhaseLaws`), by slot

| Slot | Laws | What it fixes |
| --- | --- | --- |
| `mixing` | `LatticeGas`, `CahnHilliard`, `RedlichKister`, `SolvationMixture`, `MeasuredMixing` | the free energy of mixing, and which species carry volume |
| `mechanics` | `Incompressible` | the species that fills the rest |
| `charge` | `Electroneutral` | the species that balances the charge |
| `transport` | `LatticeDiffusion`, `TwoCarrierTransport`, `Conduction`, `Immobile` | the flux of every species |

**Laws of a reaction** (`ReactionLaws`), by slot

| Slot | Laws |
| --- | --- |
| `kinetics` | `ButlerVolmer`, `ForwardOnly(law)`, `Equilibrium` |
| `volume` | `VolumeConserving` |

`ForwardOnly(law)` lets a reaction run only in the direction in which it is
written. Its rate is that of `law` while the driving force is forwards and
falls smoothly to zero where the reaction would turn round, so it is zero at
equilibrium and never runs against its driving force. It is not a Tafel law,
which runs forwards whatever the driving force.

`Constitutive(laws, defaults=Defaults(...))` holds them. A definition is
checked when it is made: every species must be accounted for, by a balance or
by a law that fixes it, and `IncompleteModelError` says which one is not. A
reaction between phases that have no interface is refused.

**Scale separation and representations** (`pybamm_net.representation`)

- `Multiscale(resolution, macroscale="1D", effective=Bruggeman())`: a model
  on two scales. `resolution` has one entry for each phase of the geometry:
  - `Spheres(micro=[...], macro=[...])`: the phase is in spherical particles;
  - `Shells(micro=[...], macro=[...])`: it is in shells on the spheres of the
    phase that it meets, with a thickness that is an unknown;
  - `EffectiveMedium(macro=[...])`: it is not resolved on the microscale, and
    has effective properties (`Bruggeman`).
- **Nothing about the scales is assumed.** `micro` lists the species that move
  within a particle or across a shell, and `macro` those that move through the
  layers. A species that a law moves and that has no scale is an error; an
  immobile species has none.
- Built today: in spheres, diffusion on the microscale and conduction on the
  macroscale (a potential that is uniform within a particle); in shells, both
  carriers on the microscale; in the effective medium, both on the
  macroscale. Other statements are refused by name.
- Reduced models (SPMe, SPM) are not built: the library builds DFN-type
  models.

**Model** (`pybamm_net.Model`)

- `Model(geometry, reactions, constitutive, representation, terminals=None,
  name=None, default_parameter_values=None)`. Its phases are those of the
  geometry. It is a `pybamm.lithium_ion.BaseModel`.
- `model.definition`, `model.representation`, `model.shape` (the
  representation resolved for the geometry, such as which spheres the shells
  are on), `model.placements` (where each reaction takes place: the interface
  of its phases),
  `model.parameter_descriptions`, `model.describe_parameters()`.
- `Definition(geometry, reactions, constitutive, terminals)` makes a definition
  without building it, and `Model.from_definition(definition, representation)`
  builds one for several representations.

## Conventions that matter when giving parameters

- The current density and the rate of a reaction are positive in the
  direction in which it is written. Formation is written as the layer forming,
  so its current density is positive while the layer grows.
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
- `LatticeDiffusion` is the flux -c_max D0 y (1 - y) grad mu of a guest on a
  lattice, with D0 the diffusivity of one guest on an empty lattice. SEI 1
  and SEI 2 print it with a factor y more, which is taken for a slip.
- `CahnHilliard` is a lattice gas with a gradient energy, for a material
  that separates into two phases. The chemical potential of its guest is
  then an unknown in each particle, and reactions take it at the surface.
  It is built for spheres. `LatticeGas` is for one phase: with an
  interaction parameter below -2 it is ill-posed.

## What is underneath

The builder writes the equations with internal layers, which depend downward
only and are not part of the API: `geometry` (domains, the growing shell),
`species` (the structure of a balance, the homogenisation rule),
`constitutive` (the functions behind each law, effective properties, bounded
unknowns and events) and `reactions` (kinetics).

## Not built yet

A model says so when it meets one of these:

- a reaction among three phases, or within one (plating, gas generation);
- a bulk layer, and a macroscale in more than one dimension;
- two phases of spheres in one layer (a blend);
- spheres that are covered in part (they meet the effective medium and the
  shells on them), and shells on shells;
- a shell that is not a mixed conductor on a lattice, or more than one
  product;
- a reaction that does not conserve volume, which makes the electrolyte flow;
- a potential that varies within a particle, or a species on both scales;
- `CahnHilliard` in a phase that is not resolved as spheres, or in spheres
  under a shell;
- `solve_for=`, the choice of the variables that are solved for.

## Examples

`examples/01-quick-start.ipynb` to
`examples/07-a-phase-separating-electrode.ipynb`,
listed in the README.
