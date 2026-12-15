"""Rayleigh damping sponge layer and atmospheric buoyancy turbulence fvOptions.

Writes background fields (0/tauSponge, 0/U_bg, 0/T_bg) as standard OpenFOAM volFields
so `decomposePar` automatically distributes them across MPI ranks, and builds
`constant/fvOptions` using OpenFOAM v2412 semi-implicit codedSource + atmBuoyancyTurbSource.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import foamio
from .mesh import StratifiedGeometry


def compute_sponge_tau(
    cell_x: np.ndarray,
    cell_z: np.ndarray,
    z_start: float,
    z_top: float,
    tau_max: float,
    x_out_start: float | None = None,
    x_out_end: float | None = None,
) -> np.ndarray:
    """Smooth sin^2 Rayleigh damping rate tau(x, z) [1/s] on cell centres (nz, ny, nx)."""
    tau = np.zeros_like(cell_z, dtype=np.float64)
    if tau_max <= 0.0:
        return tau
    if z_top > z_start:
        sz = np.clip((cell_z - z_start) / (z_top - z_start), 0.0, 1.0)
        tau = np.maximum(tau, tau_max * np.sin(0.5 * np.pi * sz) ** 2)
    if x_out_start is not None and x_out_end is not None and x_out_end > x_out_start:
        sx = np.clip((cell_x - x_out_start) / (x_out_end - x_out_start), 0.0, 1.0)
        tau = np.maximum(tau, tau_max * np.sin(0.5 * np.pi * sx) ** 2)
    return tau


def write_sponge_fields(
    case_dir: Path,
    tau: np.ndarray,
    U_bg: np.ndarray,
    T_bg: np.ndarray,
    geom: StratifiedGeometry,
) -> None:
    """Write 0/tauSponge, 0/U_bg, and 0/T_bg for MPI-safe Rayleigh damping."""
    sides_bc = "sides  { type empty; }" if geom.is_2d else "sides  { type symmetry; }"
    common_bc = f"""
    inlet  {{ type zeroGradient; }}
    outlet {{ type zeroGradient; }}
    ground {{ type zeroGradient; }}
    top    {{ type zeroGradient; }}
    {sides_bc}"""
    foamio.write_field(
        case_dir / "0/tauSponge",
        "volScalarField",
        "tauSponge",
        "[0 0 -1 0 0 0 0]",
        foamio.nonuniform(tau.reshape(-1)),
        common_bc,
    )
    foamio.write_field(
        case_dir / "0/U_bg",
        "volVectorField",
        "U_bg",
        "[0 1 -1 0 0 0 0]",
        foamio.nonuniform(U_bg.reshape(-1, 3)),
        common_bc,
    )
    foamio.write_field(
        case_dir / "0/T_bg",
        "volScalarField",
        "T_bg",
        "[0 0 0 1 0 0 0]",
        foamio.nonuniform(T_bg.reshape(-1)),
        common_bc,
    )


def _coded_sponge_block(name: str, field: str, bg_field: str, is_vector: bool) -> str:
    """Semi-implicit Rayleigh damping source: S(psi) = -tau * (psi - bg) = tau*bg + Sp(-tau, psi)."""
    ctype = "vectorCodedSource" if is_vector else "scalarCodedSource"
    vtype = "volVectorField" if is_vector else "volScalarField"
    return f"""
{name}
{{
    type            {ctype};
    active          true;

    {ctype}Coeffs
    {{
        selectionMode   all;
        fields          ({field});
        name            {name};

        codeInclude
        #{{
            #include "fvCFD.H"
            #include "fvmSup.H"
        #}};

        codeAddSup
        #{{
            const fvMesh& mesh = this->mesh();
            if (!mesh.foundObject<volScalarField>("tauSponge"))
            {{
                regIOobject::store
                (
                    new volScalarField
                    (
                        IOobject("tauSponge", "0", mesh, IOobject::MUST_READ, IOobject::NO_WRITE),
                        mesh
                    )
                );
            }}
            if (!mesh.foundObject<{vtype}>("{bg_field}"))
            {{
                regIOobject::store
                (
                    new {vtype}
                    (
                        IOobject("{bg_field}", "0", mesh, IOobject::MUST_READ, IOobject::NO_WRITE),
                        mesh
                    )
                );
            }}
            const auto& tau = mesh.lookupObject<volScalarField>("tauSponge");
            const auto& bg  = mesh.lookupObject<{vtype}>("{bg_field}");
            // RHS == fvOptions(psi) -> LHS - eqn = 0, so Sp(-tau) adds +tau to LHS diagonal.
            eqn += tau * bg + fvm::Sp(-tau, eqn.psi());
        #}};

        codeCorrect
        #{{
        #}};

        codeConstrain
        #{{
        #}};
    }}
}}
"""


def fv_options_dict(cfg, beta: float, has_turbulence: bool) -> str:
    """Generate constant/fvOptions body combining Rayleigh sponge and atmBuoyancyTurbSource."""
    sp = cfg["sponge"]
    fl = cfg["flow"]
    blocks: list[str] = []

    if sp.get("enabled", True) and float(sp.get("tau_max", 0.0)) > 0.0:
        if sp.get("damp_U", True):
            blocks.append(_coded_sponge_block("rayleighSpongeU", "U", "U_bg", is_vector=True))
        if sp.get("damp_T", True):
            blocks.append(_coded_sponge_block("rayleighSpongeT", "T", "T_bg", is_vector=False))

    if has_turbulence and fl.get("buoyancy_turb_source", True):
        lmax = float(fl.get("Lmax", 80.0))
        rho_field = str(fl.get("buoyancy_rho_field", "rhok"))
        blocks.append(f"""
atmBuoyancyTurbSource1
{{
    type            atmBuoyancyTurbSource;
    active          true;

    atmBuoyancyTurbSourceCoeffs
    {{
        selectionMode   all;
        rho             {rho_field};
        Lmax            {lmax:.6g};
        beta            {beta:.8g};
    }}
}}
""")

    return "\n".join(b.strip() for b in blocks) + ("\n" if blocks else "")
