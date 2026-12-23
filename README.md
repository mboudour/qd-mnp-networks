# Network-Induced Bistability and Self-Oscillations in Exciton–Biexciton Plexcitonic Ensembles

Code and results for the manuscript

> **Dimitrios P. Alevizos** (Materials Science Department, University of Patras, Greece) and
> **Moses Boudourides** (School of Professional Studies, Northwestern University, USA),
> *Network-Induced Bistability and Self-Oscillations in Exciton–Biexciton Plexcitonic Ensembles*,
> manuscript in preparation.

## Description

The paper studies the continuous-wave optical response of two-dimensional arrays of hybrid
nanostructures. Each hybrid consists of a semiconductor quantum dot with a ground–exciton–biexciton
ladder, described by density-matrix equations, and a gold nanospheroid placed a few nanometers away.
All dots and nanoparticles interact through quasistatic dipolar fields.

The array is treated as a nonlinear dynamical system on a network. Eliminating the nanoparticle
dipoles exactly gives a complex symmetric coupling matrix between the dots, whose imaginary part is
positive semidefinite, so the effective description is passive. For periodic arrays, the uniform
steady states reduce to those of a single hybrid with renormalized feedback, and their linear
stability reduces to a master stability function evaluated at the eigenvalues of the coupling
matrix. These predictions are checked by direct time integration of the full equations.

## Summary of findings

1. **Single hybrids.** Prolate gold nanospheroids produce optical bistability (S-shaped response) of a
   single quantum dot; oblate spheroids, with much weaker self-action, do not.
2. **Collective oscillations of bare dots.** With a small biexciton shift and weak dephasing, an
   array of bare quantum dots develops a collective instability: neighboring rows along the field
   oscillate in antiphase, with a period of a few hundred picoseconds. It disappears once
   the dephasing rate reaches about 1/500 ps⁻¹.
3. **Plasmonic suppression.** Nanospheroids close to their dots suppress this oscillation. The
   suppression depends on shape and orientation: it is complete for prolate particles aligned with
   the field at distances up to about 14 nm, partial for prolate particles oriented across it, and weak for
   oblate particles. In no configuration do the nanoparticles widen the oscillation window beyond
   that of bare dots.
4. **Bistability and coexistence.** The nanoparticles add bistability of the uniform state over a wide
   range of pump intensities. At larger dot–particle distances, a stationary and an oscillating state
   of the array coexist at the same pump.
5. **Disorder.** Arrays of bare dots keep oscillating under random displacements of up to 30% of the
   lattice spacing, almost unweakened. Arrays of hybrids at R = 17.5 nm are more fragile: with the scalar
   kernel all realizations oscillate with reduced amplitude, but with the full in-plane dyadic kernel only
   7 of 10 do at 20% disorder and 4 of 10 at 30%. Disorder does not restore the oscillation in suppressed
   arrays.

The results rely on a small biexciton shift and low dephasing, point-dipole nanoparticles, the
quasistatic (non-retarded) dipolar kernel, and projection of all dipoles on the field direction;
these assumptions are discussed in the manuscript.

## Repository structure

```
code/
  hybrid.py                   single hybrid: parameters, density-matrix equations, steady states, linearization
  coupling.py                 exact quasistatic coupling of dots and nanoparticles (nanoparticles eliminated)
  network.py                  time integration of arrays of dots
  step1_single_hybrid.py      single-hybrid steady-state curves and folds
  step2_stability_maps.py     stability maps over the complex feedback parameter
  step3_lattices.py           uniform states of periodic arrays and their stability
  step4_time_integration.py   direct time integration of 8 x 8 arrays
  step5_disorder.py           effect of positional disorder (with statistics)
  step6_shape.py              nanoparticle shape, orientation and distance
  step7_regime_map.py         regime map in distance and pump
  step8_mechanism.py          mechanism of the recovery of the oscillation window with distance
  step9_dyadic.py             full in-plane dyadic kernel versus the scalar one, ordered and disordered
  step10_dephasing.py         dephasing that the instabilities tolerate
  style.py                    common figure style (figures drawn at printed size)
results/                      figures (PDF) and tables (CSV) produced by the scripts
```

## Scripts and manuscript figures

| Script | Output | Manuscript |
|---|---|---|
| `step1_single_hybrid.py` | `results/step1_scurves.pdf`, `step1_folds.csv` | Fig. 1 |
| `step2_stability_maps.py` | `results/step2_stability_maps.pdf` | not used |
| `step3_lattices.py` | `results/step3_lattices.pdf`, `.csv`, `step3_bands.csv` | Fig. 2 |
| `step4_time_integration.py` | `results/step4_time_integration.pdf` | Fig. 3 |
| `step6_shape.py` | `results/step6_shape.pdf`, `.csv` | Fig. 4 |
| `step7_regime_map.py` | `results/step7_regime_map.pdf`, `.csv` | Fig. 6 |
| `step5_disorder.py` | `results/step5_disorder.pdf`, `.csv` | Fig. 7 |
| `step8_mechanism.py` | `results/step8_mechanism.pdf`, `.csv` | Fig. 5 |
| `step9_dyadic.py` | `results/step9_dyadic_window.csv`, `step9_dyadic_disorder.csv`, `step9_dyadic.pdf` | Sec. V (text) |
| `step10_dephasing.py` | `results/step10_dephasing.csv` | Secs. IV A, V (text) |

## Reproducing the results

Requirements: Python 3 with `numpy`, `scipy` and `matplotlib`.

```bash
cd code
python step1_single_hybrid.py
python step2_stability_maps.py
python step3_lattices.py
python step4_time_integration.py
python step5_disorder.py        # about 4 minutes
python step6_shape.py
python step7_regime_map.py
python step8_mechanism.py       # about 2 minutes
python step9_dyadic.py          # about 5 minutes
python step10_dephasing.py
```

All other scripts run in under a minute on a laptop. Outputs are written to `results/`.

## Contact

Moses Boudourides — Moses.Boudourides@northwestern.edu
