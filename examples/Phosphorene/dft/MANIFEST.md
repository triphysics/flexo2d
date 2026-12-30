# Phosphorene — matched ripple / nanotube sets

Puckered, h = 0.105 nm. Bending the armchair (b = 4.62 A) axis. The zigzag (a = 3.30 A) axis is inequivalent and is a separate run. Monatomic, so a per-element charge model gives exactly zero -- this needs per-atom charges from DFT.

## The sheet

```
lattice      : rectangular
  a, b       : 0.33000, 0.46200 nm  (b/a = 1.40000)
  gamma      : 90.000 deg
  cell area  : 0.152460 nm^2, 4 atoms
  primitive  : yes (no centring translation found)
  metric     : r1 = 0, r2 = 49/25
  tubes      : every (n, m) is commensurate
               but the metric needs a denominator of 25, so the axial period of a chiral tube is long and its cell has many hundreds of atoms. tube_candidates() prints the cost of each direction.
```

Bending direction: `C = (0, 1)` in units of (a1, a2), `T = (-1, 0)`. The ripple axis and the chiral vector are this same direction, which is what makes the two sets comparable.

## Ripples — `ripples/POSCAR_NN.vasp`

Cell: 20 atoms, 2.3100 x 0.3300 x 2.20 nm (4-atom rectangular cell x 5).
Flat P-P bond: 0.2220 nm.

| file | A (nm) | A/L | curvature at crest (1/nm) | equivalent R (nm) | projected Lx (nm) | bond range (nm) | gap |
|---|---|---|---|---|---|---|---|
| POSCAR_00.vasp | 0.0000 | 0.0000 | 0.0000 | flat | 2.3100 | 0.2220–0.2256 | 1.463 |
| POSCAR_01.vasp | 0.0368 | 0.0159 | 0.2720 | 3.676 | 2.3042 | 0.2193–0.2257 | 1.462 |
| POSCAR_02.vasp | 0.0735 | 0.0318 | 0.5440 | 1.838 | 2.2868 | 0.2166–0.2275 | 1.451 |
| POSCAR_03.vasp | 0.1103 | 0.0477 | 0.8160 | 1.225 | 2.2577 | 0.2139–0.2304 | 1.433 |
| POSCAR_04.vasp | 0.1471 | 0.0637 | 1.0880 | 0.919 | 2.2166 | 0.2110–0.2335 | 1.414 |
| POSCAR_05.vasp | 0.1838 | 0.0796 | 1.3600 | 0.735 | 2.1632 | 0.2080–0.2368 | 1.393 |

`gap` is the ratio of the (n+1)-th to the n-th neighbour distance, minimised over atoms: it stays well above 1, so the bond network is the flat one throughout. It is computed with the neighbour search wrapping in **both** in-plane directions, which is the test that catches a cell leaning along the ripple axis.

## Nanotubes — `nanotubes/POSCAR_NN.vasp`

| file | (n,m) | kind | R (nm) | 1/R (1/nm) | h/R | axial period (nm) | atoms | box (nm) | bond range (nm) | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| POSCAR_00.vasp | (0,10) | axial | 0.7353 | 1.3600 | 0.143 | 0.3300 | 40 | 3.681 | 0.2083–0.2365 | 1.392 |
| POSCAR_01.vasp | (0,11) | axial | 0.8088 | 1.2364 | 0.130 | 0.3300 | 44 | 3.828 | 0.2095–0.2351 | 1.403 |
| POSCAR_02.vasp | (0,13) | axial | 0.9559 | 1.0462 | 0.110 | 0.3300 | 52 | 4.122 | 0.2113–0.2331 | 1.416 |
| POSCAR_03.vasp | (0,14) | axial | 1.0294 | 0.9714 | 0.102 | 0.3300 | 56 | 4.269 | 0.2121–0.2323 | 1.421 |
| POSCAR_04.vasp | (0,17) | axial | 1.2500 | 0.8000 | 0.084 | 0.3300 | 68 | 4.710 | 0.2138–0.2304 | 1.432 |
| POSCAR_05.vasp | (0,20) | axial | 1.4706 | 0.6800 | 0.071 | 0.3300 | 80 | 5.151 | 0.2150–0.2292 | 1.440 |

Tube curvatures span 0.680–1.360 /nm; the ripples span 0–1.360 /nm, so the tube range sits inside the ripple range.

The tube axis is **c** and the vacuum is along a and b, so only the c direction needs k-points. The ripple cells are the other way round: periodic in a and b, vacuum along c.

## A third run you should also do

The flat primitive cell once more with `LEPSILON = .TRUE.`, into `BEC/`. Two atoms for a
monolayer, a minute or two, and it is what sets the absolute scale: Born effective
charges are the only charges that turn a displacement into a dipole by definition.
For h-BN they move the coefficient by a factor of 4.1 against a Bader partition,
because the Born tensor is ten times smaller out of plane than in it and bending
displaces atoms along the normal. `analyse_dft_sets.py` picks `BEC/OUTCAR` up
automatically and reports both charge models side by side.

## After the DFT

```python
import flexo2d as fx

ripples = fx.read_poscar_series(
    [f'ripples/CONTCAR_{i:02d}' for i in range(6)],
    amplitudes=[0.0, 0.03676, 0.07353, 0.11029, 0.14706, 0.18382],
)
charges = fx.FixedCharges({...})   # or fx.TabulatedCharges(...)
# rectangular cell: BornCharges refuses its anisotropic
#   in-plane tensor -- use fx.TabulatedCharges per atom
shell = fx.NeighbourShell('P', ['P'], cutoff=...)
r = fx.FlexoCalculation(series=ripples, charge_model=charges,
                        cluster_scheme=shell).run()
print(r.report())
f_ripple = r.intensive('f3131')

tubes = fx.read_poscar_series([f'nanotubes/CONTCAR_{i:02d}' for i in range(6)])
# rebuild the TubeSeries with the same chiralities, then:
# t = fx.tube_flexo(series, charges, shell)
# compare t.f_modes_convention against f_ripple
```

Both are rigid-ion estimates from the relaxed geometry. They should agree; the residual is the measure of how well either route has reached its zero-curvature limit. That residual is independent of the charge model as long as the charges are scalars, since the coefficient is linear in them -- so route agreement validates the geometry and says nothing about the charges.
