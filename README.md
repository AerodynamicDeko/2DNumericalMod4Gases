# 2DNumericalMod4Gases — 2D Supersonic Nozzle CFD

**Development and Verification of a Finite Volume Solver for Two-Dimensional Supersonic Flows in Divergent Nozzles**

Undergraduate research project | Aeronautical Engineering | Universidade do Vale do Paraíba (UNIVAP), Brazil | 2026

## Overview

This Python-based research solver investigates compressible, inviscid flow through the divergent section of a Laval nozzle. It discretizes the conservative two-dimensional Euler equations on unstructured triangular meshes and captures expansion waves, contact discontinuities and shocks without prescribing their internal location.

The computational domain is planar, inspired by the conical nozzle geometry in NACA RM E54H25. The planar area ratio is H/H*, not the axisymmetric ratio (D/D*)².

## Numerical methodology

| Component | Approach |
| --- | --- |
| Governing equations | Conservative 2D Euler; calorically perfect gas |
| Spatial discretization | Cell-centered finite volume method; Delaunay triangulation |
| Reconstruction | MUSCL; weighted least-squares gradients |
| Limiting | Venkatakrishnan limiter |
| Interface flux | HLLC approximate Riemann solver; HLL robustness fallback |
| Time integration | SSP-RK2; local pseudo-time stepping for steady cases |
| Stability | Face-based CFL, positivity safeguards, continuation and restart diagnostics |
| Boundaries | Prescribed supersonic inlet, inviscid slip walls, extrapolative supersonic outlet; pressure condition for subsonic outlet in back-pressure study |

## Numerical verification

The thesis reports comparisons against quasi-one-dimensional isentropic flow, Prandtl–Meyer expansion theory, an independent planar Method of Characteristics (MOC) solution, and the exact Sod shock-tube solution. A back-pressure case demonstrates internal shock formation.

| Reported metric | Result |
| --- | ---: |
| Errors in mean outlet properties (smooth expansion) | < 0.72% |
| Mach mean absolute relative error (FVM vs MOC) | 0.511% |
| Mach relative RMSE (FVM vs MOC) | 0.633% |
| Mean absolute flow-direction error (FVM vs MOC) | 0.148° |
| Mach absolute relative error, 95th percentile | 1.262% |

Source: undergraduate thesis, RevG, November 2026. These are thesis-reported results, not automated regression test results for the specific snapshot in this repository.

## Repository layout

- [solver/solver_naca_diagnostic.py](solver/solver_naca_diagnostic.py): later research snapshot for the refined-mesh MUSCL convergence diagnostic; configuration is defined at the top of the script.
- [TesteAreaDiv3](TesteAreaDiv3): original historical implementation, retained unchanged.
- [requirements.txt](requirements.txt): Python dependencies.
- [License](License): original license.

## Running the research snapshot

```bash
git clone https://github.com/AerodynamicDeko/2DNumericalMod4Gases.git
cd 2DNumericalMod4Gases
python -m pip install -r requirements.txt
```

The diagnostic script requires the Excel point cloud specified by EXCEL_PATH (X and Y in millimetres) and a matching cell-centered restart CSV when RESTART_REQUIRED is True. These research inputs are not included in the repository at present. Place them in the expected location or adjust the paths in the script before executing:

```bash
python solver/solver_naca_diagnostic.py
```

Numba is optional but recommended for performance. The snapshot is a diagnostic configuration, not a turnkey reproduction package for all thesis benchmarks. Dependency versions are not locked.

## Scope and limitations

The model neglects viscous stresses, heat conduction and axisymmetric source terms. The NACA experiment is therefore a contextual comparison, not a geometrically identical validation case. The refinement study did not establish rigorous steady convergence or grid independence. The reported agreement with compatible theoretical references should not be interpreted as certified predictive accuracy for real three-dimensional nozzles.

## References

- LeVeque, R. J. *Finite Volume Methods for Hyperbolic Problems*. Cambridge University Press, 2002.
- Hirsch, C. *Numerical Computation of Internal and External Flows*, Vol. 1. Elsevier, 2007.
- Venkatakrishnan, V. (1995). [Convergence to steady state solutions of the Euler equations on unstructured grids with limiters](https://doi.org/10.1006/jcph.1995.1084).
- Gottlieb, S.; Shu, C.-W.; Tadmor, E. (2001). [Strong stability-preserving high-order time discretization methods](https://doi.org/10.1137/S003614450036757X).
- Sod, G. A. (1978). [A survey of several finite difference methods for systems of nonlinear hyperbolic conservation laws](https://doi.org/10.1016/0021-9991(78)90023-2).
- Steffen, F. W.; Krull, H. G.; Schmiedlin, R. F. (1954). [NACA RM E54H25](https://ntrs.nasa.gov/citations/19930089328).

## Sobre o projeto (PT-BR)

Trabalho de graduação: **Desenvolvimento e Verificação de um Solver de Volumes Finitos para Escoamentos Supersônicos Bidimensionais em Tubeiras Divergentes**.

O projeto apresenta um solver Euler 2D planar com volumes finitos, MUSCL, limitador de Venkatakrishnan, HLLC e SSP-RK2. A verificação contempla expansão isentrópica, método das características, tubo de Sod e formação de choque interno por contrapressão. Os resultados indicam boa concordância com referências teóricas compatíveis, sem demonstrar independência de malha ou convergência estacionária rigorosa.

## License

[Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/). See the original [license file](License).
