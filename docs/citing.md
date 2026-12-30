# Citing

## Citing flexo2d

If you use this package, please cite it. The machine-readable form is
[`../CITATION.cff`](../CITATION.cff), which is the source of truth; the
BibTeX below is generated from the same fields and is checked against them
by the test suite.

> T. Pandey, *flexo2d: the flexoelectric response of a 2D material, from
> nanotube DFT output*, version 0.1.0 (2026).

```bibtex
@software{flexo2d,
  title   = {{flexo2d}: the flexoelectric response of a 2D material,
             from nanotube {DFT} output},
  author  = {Pandey, Tribhuwan},
  year    = {2026},
  version = {0.1.0},
  license = {BSD-3-Clause}
}
```

There is no DOI for the software yet, and no public repository to link, so
the entry carries neither. Both will be added here when they exist.

## Citing the work it is validated against

Every comparison in this repository is against Springolo, Royo and Stengel.
Please cite it alongside the software:

> M. Springolo, M. Royo and M. Stengel, *Direct and converse flexoelectricity
> in two-dimensional materials*, Phys. Rev. Lett. **127**, 216801 (2021).
> [doi:10.1103/PhysRevLett.127.216801](https://doi.org/10.1103/PhysRevLett.127.216801)

**Which table.** That paper has two, and they are different
exchange-correlation functionals: main-text Table I is **LDA**, and Table 5
of the Supplemental Material is **PBE/GGA**. This package computes PBE, so
Table 5 is the like-for-like row and is what every number here is scored
against. Quoting Table I for a PBE calculation measures the functional and
attributes it to the method; it is the kind of misquote that survives
because it looks right.

The in-plane block is:

> M. Springolo, M. Royo and M. Stengel, *In-plane flexoelectricity in
> two-dimensional D3d crystals*, Phys. Rev. Lett. **131**, 236203 (2023).
> [doi:10.1103/PhysRevLett.131.236203](https://doi.org/10.1103/PhysRevLett.131.236203)

## The literature

A short, deliberately incomplete entry into the field. Every entry below was
checked against the publisher record; where a reference could not be
confirmed it is marked as a preprint rather than given a journal it may not
have appeared in.

### Flexoelectricity: the theory this rests on

> A. K. Tagantsev, *Piezoelectricity and flexoelectricity in crystalline
> dielectrics*, Phys. Rev. B **34**, 5883–5889 (1986).
> [doi:10.1103/PhysRevB.34.5883](https://doi.org/10.1103/PhysRevB.34.5883)
>
> The paper that set out the problem: the separation of bulk and surface
> contributions, and why a flexoelectric coefficient is harder to define
> than a piezoelectric one.

> R. Resta, *Towards a Bulk Theory of Flexoelectricity*, Phys. Rev. Lett.
> **105**, 127601 (2010).
> [doi:10.1103/PhysRevLett.105.127601](https://doi.org/10.1103/PhysRevLett.105.127601)

> M. Stengel, *Flexoelectricity from density-functional perturbation
> theory*, Phys. Rev. B **88**, 174106 (2013).
> [doi:10.1103/PhysRevB.88.174106](https://doi.org/10.1103/PhysRevB.88.174106)

> J. Hong and D. Vanderbilt, *First-principles theory and calculation of
> flexoelectricity*, Phys. Rev. B **88**, 174107 (2013).
> [doi:10.1103/PhysRevB.88.174107](https://doi.org/10.1103/PhysRevB.88.174107)
>
> The companion pair that made first-principles flexoelectricity
> computable, and the clamped-ion / lattice-mediated decomposition this
> package reproduces by subtraction.

> P. Zubko, G. Catalan and A. K. Tagantsev, *Flexoelectric Effect in
> Solids*, Annu. Rev. Mater. Res. **43**, 387–421 (2013).
> [doi:10.1146/annurev-matsci-071312-121634](https://doi.org/10.1146/annurev-matsci-071312-121634)
>
> The review to read first if the field is new to you.

### Curvature and two dimensions

> T. Dumitrică, C. M. Landis and B. I. Yakobson, *Curvature-induced
> polarization in carbon nanoshells*, Chem. Phys. Lett. **360**, 182–188
> (2002).
> [doi:10.1016/S0009-2614(02)00820-5](https://doi.org/10.1016/S0009-2614(02)00820-5)
>
> Where the nanotube-as-bent-sheet construction this package uses comes
> from.

> S. V. Kalinin and V. Meunier, *Electronic flexoelectricity in
> low-dimensional systems*, Phys. Rev. B **77**, 033403 (2008).
> [doi:10.1103/PhysRevB.77.033403](https://doi.org/10.1103/PhysRevB.77.033403)

> A. G. Kvashnin, P. B. Sorokin and B. I. Yakobson, *Flexoelectricity in
> Carbon Nanostructures: Nanotubes, Fullerenes, and Nanocones*, J. Phys.
> Chem. Lett. **6**, 2740–2744 (2015).
> [doi:10.1021/acs.jpclett.5b01041](https://doi.org/10.1021/acs.jpclett.5b01041)

> S. Kumar, D. Codony, I. Arias and P. Suryanarayana, *Flexoelectricity in
> atomic monolayers from first principles*, Nanoscale **13**, 1600–1607
> (2021).
> [doi:10.1039/d0nr07803d](https://doi.org/10.1039/d0nr07803d)

> D. Codony, I. Arias and P. Suryanarayana, *Transversal flexoelectric
> coefficient for nanostructures at finite deformation*, Phys. Rev.
> Materials **5**, L030801 (2021).
> [doi:10.1103/PhysRevMaterials.5.L030801](https://doi.org/10.1103/PhysRevMaterials.5.L030801)

> S. Kumar, D. Codony, I. Arias and P. Suryanarayana, *Transversal
> flexoelectric coefficients for fifty select atomic monolayers from first
> principles*, **preprint**, arXiv:2010.13899 (2020).
> [arXiv:2010.13899](https://arxiv.org/abs/2010.13899)
>
> The table this package reproduces to 3 % on purpose, as the check that
> pins the order-of-magnitude disagreement in the literature to the
> *definition* rather than to anybody's numerics -- see
> [validation.md](validation.md). It is listed as a preprint because its
> arXiv record carries no DOI and no journal reference; the Nanoscale paper
> above is a different work by the same authors, not its published version.

> S. Kumar and P. Suryanarayana, *Bending moduli for forty-four select
> atomic monolayers from first principles*, Nanotechnology **31**, 43LT01
> (2020).
> [doi:10.1088/1361-6528/aba2a2](https://doi.org/10.1088/1361-6528/aba2a2)
>
> Not flexoelectricity, but the bending moduli this package measures as one
> of its machine-learned-potential gates are comparable against it.
