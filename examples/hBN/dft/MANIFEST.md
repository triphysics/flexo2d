# hBN — matched ripple / nanotube sets

h-BN, a = 2.504 A. Flat (h = 0), so no tube is too tight; the radii are set by wanting a factor of two in 1/R.

## The sheet

```
lattice      : hexagonal
  a, b       : 0.25040, 0.25040 nm  (b/a = 1.00000)
  gamma      : 60.000 deg
  cell area  : 0.054300 nm^2, 2 atoms
  primitive  : yes (no centring translation found)
  metric     : r1 = 1/2, r2 = 1
  tubes      : every (n, m) is commensurate
  convention : gamma = 60.0 deg as given, so (n,0) is zigzag and (n,n) is armchair -- the textbook setting
```

Bending direction: `C = (1, 1)` in units of (a1, a2), `T = (-1, 1)`. The ripple axis and the chiral vector are this same direction, which is what makes the two sets comparable.

## Ripples — `ripples/POSCAR_NN.vasp`

Cell: 20 atoms, 2.1685 x 0.2504 x 2.00 nm (4-atom rectangular cell x 5).
Flat B-N bond: 0.1446 nm.

| file | A (nm) | A/L | curvature at crest (1/nm) | equivalent R (nm) | projected Lx (nm) | bond range (nm) | gap |
|---|---|---|---|---|---|---|---|
| POSCAR_00.vasp | 0.0000 | 0.0000 | 0.0000 | flat | 2.1685 | 0.1446–0.1446 | 2.000 |
| POSCAR_01.vasp | 0.0345 | 0.0159 | 0.2897 | 3.451 | 2.1631 | 0.1446–0.1446 | 1.999 |
| POSCAR_02.vasp | 0.0690 | 0.0318 | 0.5795 | 1.726 | 2.1468 | 0.1445–0.1446 | 1.998 |
| POSCAR_03.vasp | 0.1035 | 0.0477 | 0.8692 | 1.150 | 2.1195 | 0.1445–0.1446 | 1.995 |
| POSCAR_04.vasp | 0.1381 | 0.0637 | 1.1590 | 0.863 | 2.0809 | 0.1444–0.1446 | 1.990 |
| POSCAR_05.vasp | 0.1726 | 0.0796 | 1.4487 | 0.690 | 2.0307 | 0.1442–0.1446 | 1.983 |

`gap` is the ratio of the (n+1)-th to the n-th neighbour distance, minimised over atoms: it stays well above 1, so the bond network is the flat one throughout. It is computed with the neighbour search wrapping in **both** in-plane directions, which is the test that catches a cell leaning along the ripple axis.

## Nanotubes — `nanotubes/POSCAR_NN.vasp`

| file | (n,m) | kind | R (nm) | 1/R (1/nm) | h/R | axial period (nm) | atoms | box (nm) | bond range (nm) | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| POSCAR_00.vasp | (10,10) | armchair | 0.6903 | 1.4487 | 0.000 | 0.2504 | 40 | 3.381 | 0.1443–0.1446 | 1.986 |
| POSCAR_01.vasp | (11,11) | armchair | 0.7593 | 1.3170 | 0.000 | 0.2504 | 44 | 3.519 | 0.1444–0.1446 | 1.988 |
| POSCAR_02.vasp | (13,13) | armchair | 0.8973 | 1.1144 | 0.000 | 0.2504 | 52 | 3.795 | 0.1444–0.1446 | 1.991 |
| POSCAR_03.vasp | (14,14) | armchair | 0.9664 | 1.0348 | 0.000 | 0.2504 | 56 | 3.933 | 0.1444–0.1446 | 1.993 |
| POSCAR_04.vasp | (17,17) | armchair | 1.1734 | 0.8522 | 0.000 | 0.2504 | 68 | 4.347 | 0.1445–0.1446 | 1.995 |
| POSCAR_05.vasp | (20,20) | armchair | 1.3805 | 0.7244 | 0.000 | 0.2504 | 80 | 4.761 | 0.1445–0.1446 | 1.996 |

Tube curvatures span 0.724–1.449 /nm; the ripples span 0–1.449 /nm, so the tube range sits inside the ripple range.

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
    amplitudes=[0.0, 0.03451, 0.06903, 0.10354, 0.13805, 0.17257],
)
flat = fx.read_poscar('BEC/POSCAR')
charges = fx.BornCharges(
    fx.born_charges_by_species('BEC/OUTCAR', flat.species),
    normal_species=None,   # name the mid-surface sublattice for a multilayer
)
shell = fx.NeighbourShell('B', ['N'], cutoff=...)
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
