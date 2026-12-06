# 2DNumericalMod4Gases — Supersonic Nozzle CFD

[Português (Brasil)](README.pt-BR.md)

Undergraduate thesis, Aeronautical Engineering, Universidade do Vale do Paraíba (UNIVAP), 2026.

**Development and Verification of a Finite Volume Solver for Two-Dimensional Supersonic Flows in Divergent Nozzles**

## Scientific scope

A cell-centered finite volume solver for the conservative planar Euler equations, using unstructured triangular meshes, weighted least-squares gradients, MUSCL reconstruction, Venkatakrishnan limiting, HLLC with HLL-Davis fallback, and SSP-RK2. Steady nozzle calculations use local pseudo-time stepping; the Sod benchmark uses global physical time.

The NACA RM E54H25-inspired divergent section has throat diameter 153.670 mm, exit diameter 199.644 mm, half-angle 5°55′ and length approximately 221.810 mm. The planar area ratio is H/H*, approximately 1.299, rather than the axisymmetric squared diameter ratio.

## Repository map

| Directory | Contents |
|---|---|
| [solver](solver/) | Experiments A, B, C and internal shock restart |
| [verification/sod](verification/sod/) | Transient solver, exact Riemann solution, original Gmsh geometry and ASCII mesh |
| [verification/moc](verification/moc/) | Classical planar characteristic network and characteristic backtracking verifier |
| [verification/quasi1d](verification/quasi1d/) | Isentropic reference and transverse quadrature |

## Installation

Python 3.10 or later is recommended.

    python -m pip install -r requirements.txt

### Sod benchmark

    cd verification/sod
    python Solver_Euler2D_Sod_HLLC_MUSCL_RK2.py

The included mesh contains 3,381 nodes and 6,400 triangular cells. The initial discontinuity is at x=0.5, gamma=1.4, final physical time=0.2. The interface is internal, not a wall. See the [original instructions](verification/sod/README.txt).

### Nozzle experiments

| Script | Purpose |
|---|---|
| Solver_NACA_TESTE_A.py | Full MUSCL, CFL 0.02 |
| Solver_NACA_TESTE_B.py | Full MUSCL, CFL 0.005 |
| Solver_NACA_TESTE_C.py | CFL 0.005 with frozen limiter |
| Solver_NACA_Choque_RESTART_280k_ATE_680k.py | Internal shock under back pressure; continuation from 280,000 to 680,000 iterations |

Run from the solver directory after supplying the original Excel point cloud and matching restart CSV specified in each script. Do not substitute a different mesh for a cell-wise restart. The shock reference at x_s/L=0.60 is used to determine back pressure and compare results, not to impose an internal shock location during evolution. Its initial pressure-forcing procedure is distinct from the usual characteristic subsonic outlet condition.

### MOC and quasi-1D verification

Place the appropriate CFD field CSV and, for quasi-1D, centerline CSV in the respective verification directory or configure the paths in the scripts. Run the relevant Python file from its directory. Use the same planar geometry and stagnation conditions for comparisons. The two MOC implementations are distinct numerical approaches, not interchangeable reference outputs.

## Thesis-reported verification results

| Metric | Result |
|---|---:|
| Mean outlet property errors vs quasi-1D | < 0.72% |
| Mach mean absolute relative error vs MOC | 0.511% |
| Mach relative RMSE vs MOC | 0.633% |
| Mean absolute flow-direction error | 0.148° |
| Mach absolute relative error, 95th percentile | 1.262% |

Source: thesis RevG, November 2026. These are reported research results, not newly executed regression tests.

The mesh refinement study did not demonstrate rigorous steady convergence or mesh independence. The planar inviscid model does not reproduce axisymmetric source terms, viscous stresses or heat conduction. The NACA experiment provides context, not a geometrically identical validation.

## Reproducibility status

The original Sod mesh and geometry are included. The nozzle Excel point clouds and matching restart/field CSV files, full result plots and thesis manuscript are not yet included. No claim of full end-to-end reproducibility is made. Dependency versions are not locked.

## References

- LeVeque, R. J. (2002). Finite Volume Methods for Hyperbolic Problems.
- Hirsch, C. (2007). Numerical Computation of Internal and External Flows, Vol. 1.
- Venkatakrishnan (1995). https://doi.org/10.1006/jcph.1995.1084
- Gottlieb, Shu and Tadmor (2001). https://doi.org/10.1137/S003614450036757X
- Sod (1978). https://doi.org/10.1016/0021-9991(78)90023-2
- NACA RM E54H25 (1954). https://ntrs.nasa.gov/citations/19930089328

## License

[CC BY-NC 4.0](License), original project license.
