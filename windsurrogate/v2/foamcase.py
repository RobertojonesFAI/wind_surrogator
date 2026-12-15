"""OpenFOAM v2412 case writer for dry stratified Boussinesq flows (steady & transient).

Supports:
  - buoyantBoussinesqSimpleFoam (steady SIMPLE with probe-based stopping & iteration average)
  - buoyantBoussinesqPimpleFoam (transient PIMPLE with adaptive maxCo & time-mean/variance)
  - laminar (Tier-1 analytical Euler/low-nu benchmarks), ABL kEpsilon, and kOmegaSST
  - exact hydrostatic p_rgh initialization & outlet profile
  - semi-implicit Rayleigh sponge + atmBuoyancyTurbSource
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .. import foamio
from ..foamcase import POLY_FILES
from .mesh import (
    GROUND_ORDER,
    INLET_ORDER,
    OUTLET_ORDER,
    StratifiedGeometry,
    build_mesh_points,
    cell_centres_from_points,
    patch_face_z,
)
from .profiles import AtmosphericProfile
from .sponge import compute_sponge_tau, fv_options_dict, write_sponge_fields


def solver_name(cfg) -> str:
    mode = cfg["solver"].get("mode", "steady")
    if mode == "steady":
        return "buoyantBoussinesqSimpleFoam"
    if mode == "transient":
        return "buoyantBoussinesqPimpleFoam"
    raise ValueError(f"unknown v2 solver mode: {mode}")


def _turbulence_properties(cfg) -> tuple[str, str]:
    fl = cfg["flow"]
    model = fl["turbulence_model"]
    if model == "laminar":
        return model, "simulationType laminar;\n"
    if model == "kEpsilon":
        C1, C2 = 1.44, 1.92
        sigma_eps = fl["kappa"] ** 2 / ((C2 - C1) * math.sqrt(fl["Cmu"]))
        coeffs = (
            f"kEpsilonCoeffs {{ Cmu {fl['Cmu']}; C1 {C1}; C2 {C2}; C3 0; "
            f"sigmak 1.0; sigmaEps {sigma_eps:.4f}; }}"
        )
    elif model == "kOmegaSST":
        coeffs = ""
    else:
        raise ValueError(f"unsupported v2 turbulence_model: {model}")
    body = (
        f"simulationType RAS;\nRAS\n{{\n    RASModel {model};\n    turbulence on;\n"
        f"    printCoeffs on;\n    {coeffs}\n}}\n"
    )
    return model, body


def _fv_schemes(mode: str, model: str, safe: bool = False) -> str:
    ddt = "steadyState" if mode == "steady" else ("Euler" if safe else "backward")
    b = "bounded " if mode == "steady" else ""
    turb_div = ""
    if model == "kEpsilon":
        turb_div = "    div(phi,k)      $turbulence;\n    div(phi,epsilon) $turbulence;"
    elif model == "kOmegaSST":
        turb_div = "    div(phi,k)      $turbulence;\n    div(phi,omega)  $turbulence;"

    if safe:
        return f"""
ddtSchemes {{ default {ddt}; }}
gradSchemes {{ default cellLimited Gauss linear 1; }}
divSchemes
{{
    default         none;
    div(phi,U)      {b}Gauss limitedLinearV 1;
    div(phi,T)      {b}Gauss upwind;
    turbulence      {b}Gauss upwind;
{turb_div}
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}}
laplacianSchemes {{ default Gauss linear limited corrected 0.33; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default limited corrected 0.33; }}
wallDist {{ method meshWave; }}
"""
    div_u = f"{b}Gauss linearUpwind grad(U);" if mode == "steady" else "Gauss limitedLinearV 1;"
    div_t = f"{b}Gauss linearUpwind grad(T);" if mode == "steady" else "Gauss limitedLinear 1;"
    return f"""
ddtSchemes {{ default {ddt}; }}
gradSchemes
{{
    default         Gauss linear;
    grad(U)         cellLimited Gauss linear 1;
    grad(T)         cellLimited Gauss linear 1;
}}
divSchemes
{{
    default         none;
    div(phi,U)      {div_u}
    div(phi,T)      {div_t}
    turbulence      {b}Gauss limitedLinear 1;
{turb_div}
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}}
laplacianSchemes {{ default Gauss linear limited corrected 0.5; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default limited corrected 0.5; }}
wallDist {{ method meshWave; }}
"""


def _fv_solution(cfg, model: str, n_corr: int = 0, safe: bool = False) -> str:
    s = cfg["solver"]
    mode = s.get("mode", "steady")
    turb_pat = "|k|omega" if model == "kOmegaSST" else ("|k|epsilon" if model == "kEpsilon" else "")

    if mode == "transient":
        p_relax = 0.3 if safe else 0.5
        eq_relax = 0.5 if safe else 0.7
        return f"""
solvers
{{
    p_rgh
    {{
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-7;
        relTol          0.01;
    }}
    p_rghFinal
    {{
        $p_rgh;
        relTol          0;
    }}
    "(U|T{turb_pat})"
    {{
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-8;
        relTol          0.1;
    }}
    "(U|T{turb_pat})Final"
    {{
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-8;
        relTol          0;
    }}
}}
PIMPLE
{{
    nOuterCorrectors        {int(s.get('n_outer_correctors', 2))};
    nCorrectors             {int(s.get('n_correctors', 2))};
    nNonOrthogonalCorrectors {n_corr};
    momentumPredictor       yes;
}}
relaxationFactors
{{
    fields {{ p_rgh {p_relax}; p_rghFinal 1.0; }}
    equations
    {{
        "(U|T{turb_pat})"       {eq_relax};
        "(U|T{turb_pat})Final"  1.0;
    }}
}}
"""

    # Steady SIMPLE (standard SIMPLE with explicit p_rgh relaxation for buoyancy stability).
    p_relax = 0.2 if safe else 0.3
    u_relax = 0.5 if safe else 0.7
    t_relax = 0.5 if safe else 0.7
    k_relax = 0.4 if safe else 0.5
    turb_res = ""
    if model == "kEpsilon":
        turb_res = f'        "(k|epsilon)"   {s["residual_turb"]};'
    elif model == "kOmegaSST":
        turb_res = f'        "(k|omega)"     {s["residual_turb"]};'
    return f"""
solvers
{{
    p_rgh
    {{
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-7;
        relTol          0.05;
    }}
    "(U|T{turb_pat})"
    {{
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-8;
        relTol          0.1;
    }}
}}
SIMPLE
{{
    nNonOrthogonalCorrectors {n_corr};
    consistent      false;
    residualControl
    {{
        p_rgh           {s['residual_p_rgh']};
        U               {s['residual_U']};
        T               {s['residual_T']};
{turb_res}
    }}
}}
relaxationFactors
{{
    fields {{ p_rgh {p_relax}; }}
    equations
    {{
        U               {u_relax};
        T               {t_relax};
        "(k|epsilon|omega)" {k_relax};
    }}
}}
cache {{ grad(U); grad(T); }}
"""


def _probe_locations(geom: StratifiedGeometry, h_nodes: np.ndarray, top: float) -> np.ndarray:
    """Grid of probe points inside the fine physical region below the sponge layer."""
    xs = np.linspace(geom.fine_x_min * 0.8, geom.fine_x_max * 0.8, 7)
    ys = np.array([0.0]) if geom.is_2d else np.linspace(geom.fine_y_min * 0.8, geom.fine_y_max * 0.8, 5)
    z_cap = min(0.45 * top, 3000.0)
    agls = [50.0, 500.0, min(1500.0, z_cap)]
    pts = []
    for y in ys:
        j = int(np.argmin(np.abs(geom.y_nodes - y)))
        for x in xs:
            i = int(np.argmin(np.abs(geom.x_nodes - x)))
            hg = float(h_nodes[min(j, h_nodes.shape[0] - 1), min(i, h_nodes.shape[1] - 1)])
            for a in agls:
                z = hg + a
                if z < 0.85 * top:
                    pts.append((float(x), float(y), z))
    return np.asarray(pts, dtype=np.float64)


def _control_dict_v2(cfg, geom: StratifiedGeometry, h_nodes: np.ndarray, top: float, has_turb: bool) -> str:
    s = cfg["solver"]
    mode = s.get("mode", "steady")
    app = solver_name(cfg)
    locs = _probe_locations(geom, h_nodes, top)
    loc_str = " ".join(f"({x:.2f} {y:.2f} {z:.2f})" for x, y, z in locs)
    k_avg = "\n            k { mean on; prime2Mean off; base time; }" if has_turb else ""
    k_avg_it = "\n            k { mean on; prime2Mean off; base iteration; }" if has_turb else ""

    if mode == "transient":
        end_t = float(s.get("end_time_s", 3600.0))
        spinup = float(s.get("spinup_s", 0.5 * end_t))
        dt = float(s.get("delta_t_s", 2.0))
        max_co = float(s.get("max_co", 0.9))
        max_dt = float(s.get("max_delta_t_s", 15.0))
        w_int = float(s.get("write_interval_s", max(end_t / 4.0, 60.0)))
        return f"""
libs            (atmosphericModels);
application     {app};
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {end_t:.6g};
deltaT          {dt:.6g};
adjustTimeStep  yes;
maxCo           {max_co:.6g};
maxDeltaT       {max_dt:.6g};
writeControl    adjustableRunTime;
writeInterval   {w_int:.6g};
purgeWrite      2;
writeFormat     ascii;
writePrecision  7;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

functions
{{
    fieldAverage1
    {{
        type            fieldAverage;
        libs            (fieldFunctionObjects);
        timeStart       {spinup:.6g};
        writeControl    writeTime;
        fields
        (
            U {{ mean on; prime2Mean on; base time; }}
            T {{ mean on; prime2Mean on; base time; }}{k_avg}
        );
    }}
    probes
    {{
        type            probes;
        libs            (sampling);
        writeControl    timeStep;
        writeInterval   10;
        fields          (U T);
        fixedLocations  true;
        probeLocations  ({loc_str});
    }}
}}
"""

    max_it = int(s.get("max_iter", 2000))
    avg_start = int(s.get("avg_start_iter", 1200))
    return f"""
libs            (atmosphericModels);
application     {app};
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {max_it};
deltaT          1;
writeControl    timeStep;
writeInterval   {max_it};
purgeWrite      1;
writeFormat     ascii;
writePrecision  7;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

functions
{{
    fieldAverage1
    {{
        type            fieldAverage;
        libs            (fieldFunctionObjects);
        timeStart       {avg_start};
        writeControl    writeTime;
        fields
        (
            U {{ mean on; prime2Mean off; base iteration; }}
            T {{ mean on; prime2Mean off; base iteration; }}{k_avg_it}
        );
    }}
    probes
    {{
        type            probes;
        libs            (sampling);
        writeControl    timeStep;
        writeInterval   10;
        fields          (U T);
        fixedLocations  true;
        probeLocations  ({loc_str});
    }}
}}
"""


def set_non_orth_v2(cfg, case_dir: Path, n_corr: int, safe: bool = False) -> None:
    model = cfg["flow"]["turbulence_model"]
    foamio.write_dict(case_dir / "system/fvSolution", "fvSolution", _fv_solution(cfg, model, n_corr, safe))


def write_v2_case(
    cfg,
    geom: StratifiedGeometry,
    h_nodes: np.ndarray,
    profile: AtmosphericProfile,
    case_dir: Path,
    topo_dir: Path,
    top: float | None = None,
    z0_ground: np.ndarray | None = None,
    safe: bool = False,
) -> dict:
    """Write a complete OpenFOAM v2412 stratified Boussinesq case directory."""
    fl, s, sp = cfg["flow"], cfg["solver"], cfg["sponge"]
    H = float(geom.domain_top_m if top is None else top)
    model, turb_body = _turbulence_properties(cfg)
    has_turb = model != "laminar"
    mode = s.get("mode", "steady")
    ground_bc = fl.get("ground_bc", "noSlip")
    z0_val = float(profile.z0 if profile.z0 is not None else fl.get("z0", 0.1))

    case_dir.mkdir(parents=True, exist_ok=True)
    poly = case_dir / "constant/polyMesh"
    poly.mkdir(parents=True, exist_ok=True)
    for name in POLY_FILES:
        dst = poly / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to((topo_dir / "constant/polyMesh" / name).resolve())

    pts = build_mesh_points(geom, h_nodes, top=H)
    foamio.write_points(poly / "points", pts)

    # Cell centres & vertical patch face z-coordinates.
    xc, yc, zc, agl = cell_centres_from_points(pts)
    inlet_order = np.load(topo_dir / INLET_ORDER)
    outlet_order = np.load(topo_dir / OUTLET_ORDER)
    z_inlet = patch_face_z(pts, "inlet").reshape(-1)[inlet_order]
    z_outlet = patch_face_z(pts, "outlet").reshape(-1)[outlet_order]

    # Constant dictionaries.
    (case_dir / "constant").mkdir(parents=True, exist_ok=True)
    (case_dir / "constant/g").write_text(
        foamio.header("uniformDimensionedVectorField", "g", "constant")
        + f"dimensions      [0 1 -2 0 0 0 0];\nvalue           (0 0 -{profile.g:.6g});\n"
    )
    foamio.write_dict(
        case_dir / "constant/transportProperties",
        "transportProperties",
        f"""
transportModel  Newtonian;
nu              [0 2 -1 0 0 0 0] {fl['nu']:.6g};
beta            [0 0 0 -1 0 0 0] {profile.beta:.10g};
TRef            [0 0 0 1 0 0 0] {profile.T_ref:.6g};
Pr              [0 0 0 0 0 0 0] {fl['Pr']:.6g};
Prt             [0 0 0 0 0 0 0] {fl['Prt']:.6g};
""",
        location="constant",
    )
    foamio.write_dict(
        case_dir / "constant/turbulenceProperties",
        "turbulenceProperties",
        turb_body,
        location="constant",
    )
    foamio.write_dict(
        case_dir / "constant/radiationProperties",
        "radiationProperties",
        "radiation       off;\nradiationModel  none;\n",
        location="constant",
    )

    # Sponge layer fields & constant/fvOptions.
    U_bg = profile.U_vec(zc)
    T_bg = profile.theta(zc)
    if sp.get("enabled", True) and float(sp.get("tau_max", 0.0)) > 0.0:
        z_start = float(sp.get("top_start_frac", 0.55)) * H
        out_w = float(sp.get("outlet_width_m", 0.0))
        x_max = float(geom.domain_bounds[1])
        x_out_start = (x_max - out_w) if out_w > 0.0 else None
        tau = compute_sponge_tau(
            xc, zc, z_start=z_start, z_top=H, tau_max=float(sp["tau_max"]),
            x_out_start=x_out_start, x_out_end=x_max if out_w > 0.0 else None,
        )
        write_sponge_fields(case_dir, tau, U_bg, T_bg, geom)
    else:
        tau = np.zeros_like(zc)

    fv_opt = fv_options_dict(cfg, beta=profile.beta, has_turbulence=has_turb)
    if fv_opt.strip():
        foamio.write_dict(case_dir / "constant/fvOptions", "fvOptions", fv_opt, location="constant")

    # System dictionaries.
    foamio.write_dict(
        case_dir / "system/controlDict",
        "controlDict",
        _control_dict_v2(cfg, geom, h_nodes, H, has_turb=has_turb),
        location="system",
    )
    foamio.write_dict(
        case_dir / "system/fvSchemes",
        "fvSchemes",
        _fv_schemes(mode, model, safe=safe),
        location="system",
    )
    nc = s.get("non_orth_correctors", "auto")
    set_non_orth_v2(cfg, case_dir, 0 if nc == "auto" else int(nc), safe=safe)
    nproc = int(s.get("procs_per_case", 1))
    foamio.write_dict(
        case_dir / "system/decomposeParDict",
        "decomposeParDict",
        f"numberOfSubdomains {nproc};\nmethod scotch;\n",
        location="system",
    )

    # Initial fields and boundary conditions.
    sides_bc = "sides  { type empty; }" if geom.is_2d else "sides  { type symmetry; }"
    U_in_patch = foamio.nonuniform(profile.U_vec(z_inlet))
    U_out_patch = foamio.nonuniform(profile.U_vec(z_outlet))
    T_in_patch = foamio.nonuniform(profile.theta(z_inlet))
    T_out_patch = foamio.nonuniform(profile.theta(z_outlet))
    T_top_val = float(profile.theta(H))
    p_rgh_0 = profile.p_rgh_bg(zc)
    p_rgh_out = foamio.nonuniform(profile.p_rgh_bg(z_outlet))

    ground_U_bc = "type noSlip;" if ground_bc == "noSlip" else "type slip;"
    foamio.write_field(
        case_dir / "0/U",
        "volVectorField",
        "U",
        "[0 1 -1 0 0 0 0]",
        foamio.nonuniform(U_bg.reshape(-1, 3)),
        f"""
    inlet  {{ type fixedValue; value {U_in_patch}; }}
    outlet {{ type inletOutlet; inletValue {U_out_patch}; value {U_out_patch}; }}
    ground {{ {ground_U_bc} }}
    top    {{ type slip; }}
    {sides_bc}""",
    )
    foamio.write_field(
        case_dir / "0/T",
        "volScalarField",
        "T",
        "[0 0 0 1 0 0 0]",
        foamio.nonuniform(T_bg.reshape(-1)),
        f"""
    inlet  {{ type fixedValue; value {T_in_patch}; }}
    outlet {{ type inletOutlet; inletValue {T_out_patch}; value {T_out_patch}; }}
    ground {{ type zeroGradient; }}
    top    {{ type fixedValue; value uniform {T_top_val:.6g}; }}
    {sides_bc}""",
    )
    foamio.write_field(
        case_dir / "0/p_rgh",
        "volScalarField",
        "p_rgh",
        "[0 2 -2 0 0 0 0]",
        foamio.nonuniform(p_rgh_0.reshape(-1)),
        f"""
    inlet  {{ type fixedFluxPressure; value uniform 0; }}
    outlet {{ type fixedValue; value {p_rgh_out}; }}
    ground {{ type fixedFluxPressure; value uniform 0; }}
    top    {{ type fixedFluxPressure; value uniform 0; }}
    {sides_bc}""",
    )

    alphat_ground = (
        f"type alphatJayatillekeWallFunction; Prt {fl['Prt']:.6g}; value uniform 0;"
        if (has_turb and ground_bc == "noSlip")
        else "type calculated; value uniform 0;"
    )
    foamio.write_field(
        case_dir / "0/alphat",
        "volScalarField",
        "alphat",
        "[0 2 -1 0 0 0 0]",
        "uniform 0",
        f"""
    inlet  {{ type calculated; value uniform 0; }}
    outlet {{ type calculated; value uniform 0; }}
    ground {{ {alphat_ground} }}
    top    {{ type calculated; value uniform 0; }}
    {sides_bc}""",
    )

    if has_turb:
        if z0_ground is not None:
            g_order = np.load(topo_dir / GROUND_ORDER)
            z0_wall = foamio.nonuniform(z0_ground.reshape(-1)[g_order])
        else:
            z0_wall = f"uniform {z0_val:.6g}"
        k0 = profile.k(agl)
        k_in_patch = foamio.nonuniform(profile.k(z_inlet))
        k_floor = float(np.min(k0))
        foamio.write_field(
            case_dir / "0/k",
            "volScalarField",
            "k",
            "[0 2 -2 0 0 0 0]",
            foamio.nonuniform(k0.reshape(-1)),
            f"""
    inlet  {{ type fixedValue; value {k_in_patch}; }}
    outlet {{ type inletOutlet; inletValue uniform {k_floor:.6g}; value uniform {k_floor:.6g}; }}
    ground {{ type {'kqRWallFunction' if ground_bc == 'noSlip' else 'zeroGradient'}; value uniform {k_floor:.6g}; }}
    top    {{ type zeroGradient; }}
    {sides_bc}""",
        )
        if model == "kOmegaSST":
            w0 = profile.omega(agl)
            w_in_patch = foamio.nonuniform(profile.omega(z_inlet))
            w_min = float(np.min(w0))
            g_w = (
                f"type atmOmegaWallFunction; z0 {z0_wall}; value uniform 1;"
                if ground_bc == "noSlip"
                else "type zeroGradient;"
            )
            foamio.write_field(
                case_dir / "0/omega",
                "volScalarField",
                "omega",
                "[0 0 -1 0 0 0 0]",
                foamio.nonuniform(w0.reshape(-1)),
                f"""
    inlet  {{ type fixedValue; value {w_in_patch}; }}
    outlet {{ type inletOutlet; inletValue uniform {w_min:.6g}; value uniform {w_min:.6g}; }}
    ground {{ {g_w} }}
    top    {{ type zeroGradient; }}
    {sides_bc}""",
            )
        else:
            e0 = profile.epsilon(agl)
            e_in_patch = foamio.nonuniform(profile.epsilon(z_inlet))
            e_min = float(np.min(e0))
            g_e = (
                f"type atmEpsilonWallFunction; z0 {z0_wall}; Cmu {fl['Cmu']}; kappa {fl['kappa']}; value uniform 1;"
                if ground_bc == "noSlip"
                else "type zeroGradient;"
            )
            foamio.write_field(
                case_dir / "0/epsilon",
                "volScalarField",
                "epsilon",
                "[0 2 -3 0 0 0 0]",
                foamio.nonuniform(e0.reshape(-1)),
                f"""
    inlet  {{ type fixedValue; value {e_in_patch}; }}
    outlet {{ type inletOutlet; inletValue uniform {e_min:.6g}; value uniform {e_min:.6g}; }}
    ground {{ {g_e} }}
    top    {{ type zeroGradient; }}
    {sides_bc}""",
            )
        g_nut = (
            f"type atmNutkWallFunction; z0 {z0_wall}; Cmu {fl['Cmu']}; kappa {fl['kappa']}; boundNut true; value uniform 0;"
            if ground_bc == "noSlip"
            else "type calculated; value uniform 0;"
        )
        foamio.write_field(
            case_dir / "0/nut",
            "volScalarField",
            "nut",
            "[0 2 -1 0 0 0 0]",
            "uniform 0",
            f"""
    inlet  {{ type calculated; value uniform 0; }}
    outlet {{ type calculated; value uniform 0; }}
    ground {{ {g_nut} }}
    top    {{ type calculated; value uniform 0; }}
    {sides_bc}""",
        )

    return dict(
        solver=solver_name(cfg),
        mode=mode,
        turbulence_model=model,
        domain_top_m=H,
        sponge_max_tau=float(tau.max()),
        n_cells=geom.n_cells,
    )
