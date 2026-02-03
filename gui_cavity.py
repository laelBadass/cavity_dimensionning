# app.py
# Streamlit GUI for ideal PEC cavity sizing + basic mode field magnitude plots + mode separation + exports
#
# Scope:
# - First-pass (ideal) dimensions from closed-form eigenfrequency formulas
# - Field magnitude slices |E| and |H| for a curated set of "basic modes"
# - Mode-separation report (nearest modes in frequency)
# - Export PNG plots + a PDF report
#
# Important:
# - This is an IDEALIZED eigenmode visualizer (uniform fill, PEC walls, no couplers/loads).
# - Couplers/receiver/loading will shift f0 and distort fields -> validate with EM solver/VNA.

import io
import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from scipy.constants import c, mu_0, epsilon_0
from scipy.special import jv, jvp, jn_zeros, jnp_zeros  # Bessel J_m and its derivative
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader


# ----------------------------
# Medium definitions (extendable)
# ----------------------------
MEDIA = {
    "Vacuum (εr=1.0)": {"er": 1.0},
    "Air (εr≈1.0006)": {"er": 1.0006},
    "PTFE (εr≈2.1)": {"er": 2.1},
    "FR4 (εr≈4.3)": {"er": 4.3},
    "Water (εr≈78)": {"er": 78.0},
    "Alumina ceramic Al₂O₃ (εr≈9.8)": {"er": 9.8},
    "Zirconia ceramic ZrO₂ (εr≈25)": {"er": 25.0},
    "Barium titanate BaTiO₃ (εr≈1200)": {"er": 1200.0},
}

# ----------------------------
# Supported "basic modes" (curated)
# ----------------------------
RECT_MODES = {
    "TE101": {"family": "TE", "m": 1, "n": 0, "p": 1},
    "TE102": {"family": "TE", "m": 1, "n": 0, "p": 2},
    "TE011": {"family": "TE", "m": 0, "n": 1, "p": 1},
    "TM111": {"family": "TM", "m": 1, "n": 1, "p": 1},
}

CYL_MODES = {
    "TM010": {"family": "TM", "m": 0, "n": 1, "p": 0},
    "TM011": {"family": "TM", "m": 0, "n": 1, "p": 1},
    "TE011": {"family": "TE", "m": 0, "n": 1, "p": 1},
    "TE111": {"family": "TE", "m": 1, "n": 1, "p": 1},
}

# ----------------------------
# Existence checks
# ----------------------------
def rect_mode_exists(family: str, m: int, n: int, p: int) -> (bool, str):
    if family == "TM":
        # For rectangular cavity TM_z with Ez ~ sin(mπx/a)sin(nπy/b)sin(pπz/d),
        # if any of m,n,p is 0 => Ez collapses to zero everywhere.
        if m < 1 or n < 1 or p < 1:
            return False, "TM modes in a rectangular cavity require m,n,p ≥ 1 (otherwise Ez becomes identically zero)."
    elif family == "TE":
        # TE allows zeros, but not all zero
        if m == 0 and n == 0 and p == 0:
            return False, "TE000 is not a physical cavity mode (all indices zero)."
    return True, ""

def cyl_mode_exists(family: str, m: int, n: int, p: int) -> (bool, str):
    # In cylindrical cavity: m≥0, n≥1, p≥0 (basic validity).
    if m < 0:
        return False, "Azimuthal index m must be ≥ 0."
    if n < 1:
        return False, "Radial index n must be ≥ 1."
    if p < 0:
        return False, "Axial index p must be ≥ 0."
    # No additional hard restriction for these basic modes.
    return True, ""

# ----------------------------
# Frequency formulas
# ----------------------------
def rect_freq(a, b, d, m, n, p, er):
    return (c / (2 * np.sqrt(er))) * np.sqrt((m / a) ** 2 + (n / b) ** 2 + (p / d) ** 2)

def cyl_freq(R, d, family, m, n, p, er):
    if family == "TM":
        chi = jn_zeros(m, n)[-1]  # zeros of J_m
    else:
        chi = jnp_zeros(m, n)[-1]  # zeros of J'_m
    term = (chi / R) ** 2 + (p * np.pi / d) ** 2
    return (c / (2 * np.pi * np.sqrt(er))) * np.sqrt(term)

# ----------------------------
# Dimension solve options
# ----------------------------
def rect_solve_dimension(f0, er, m, n, p, solve_for, a=None, b=None, d=None):
    # Solve for one dimension given the other two
    K2 = (2 * f0 * np.sqrt(er) / c) ** 2
    if solve_for == "d":
        if a is None or b is None or p == 0:
            return None, "To solve for d, you must provide a and b, and p must be nonzero."
        rhs = K2 - (m / a) ** 2 - (n / b) ** 2
        if rhs <= 0:
            return None, "No real solution (increase a/b or choose a lower-order mode)."
        return p / np.sqrt(rhs), ""
    if solve_for == "a":
        if b is None or d is None or m == 0:
            return None, "To solve for a, you must provide b and d, and m must be nonzero."
        rhs = K2 - (n / b) ** 2 - (p / d) ** 2
        if rhs <= 0:
            return None, "No real solution (increase b/d or choose a lower-order mode)."
        return m / np.sqrt(rhs), ""
    if solve_for == "b":
        if a is None or d is None or n == 0:
            return None, "To solve for b, you must provide a and d, and n must be nonzero."
        rhs = K2 - (m / a) ** 2 - (p / d) ** 2
        if rhs <= 0:
            return None, "No real solution (increase a/d or choose a lower-order mode)."
        return n / np.sqrt(rhs), ""
    return None, "Unknown solve_for."

def cyl_solve_dimension(f0, er, family, m, n, p, solve_for, R=None, d=None):
    # Solve for R or d given the other one
    if family == "TM":
        chi = jn_zeros(m, n)[-1]
    else:
        chi = jnp_zeros(m, n)[-1]

    K2 = (2 * np.pi * f0 * np.sqrt(er) / c) ** 2

    if solve_for == "R":
        if d is None:
            return None, "To solve for R, you must provide d."
        rhs = K2 - (p * np.pi / d) ** 2
        if rhs <= 0:
            return None, "No real solution (increase d or choose smaller p)."
        return chi / np.sqrt(rhs), ""
    if solve_for == "d":
        if R is None:
            return None, "To solve for d, you must provide R."
        if p == 0:
            return None, "Cannot solve for d when p=0 (frequency becomes independent of d for this ideal mode)."
        rhs = K2 - (chi / R) ** 2
        if rhs <= 0:
            return None, "No real solution (increase R or choose smaller radial order)."
        return (p * np.pi) / np.sqrt(rhs), ""
    return None, "Unknown solve_for."

# ----------------------------
# Field models (ideal, educational)
# Rectangular: TE from Hz, TM from Ez using waveguide-like relations
# Cylindrical: curated modes with dominant longitudinal component + key transverse component
# ----------------------------
def rect_fields(a, b, d, er, f0, family, m, n, p, grid=(140, 140, 140)):
    nx, ny, nz = grid
    x = np.linspace(0, a, nx)
    y = np.linspace(0, b, ny)
    z = np.linspace(0, d, nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    w = 2 * np.pi * f0
    eps = er * epsilon_0
    mu = mu_0
    k = w * np.sqrt(mu * eps)

    # Separation constants
    kc2 = (m * np.pi / a) ** 2 + (n * np.pi / b) ** 2
    beta = (p * np.pi / d)  # axial standing-wave spatial frequency

    # Avoid divide-by-zero in degenerate cases
    kc2_safe = kc2 if kc2 > 1e-18 else 1e-18

    if family == "TM":
        # Ez satisfies Dirichlet on all walls: sin-sin-sin
        Ez = np.sin(m * np.pi * X / a) * np.sin(n * np.pi * Y / b) * np.sin(p * np.pi * Z / d)

        dEz_dx = (m * np.pi / a) * np.cos(m * np.pi * X / a) * np.sin(n * np.pi * Y / b) * np.sin(p * np.pi * Z / d)
        dEz_dy = (n * np.pi / b) * np.sin(m * np.pi * X / a) * np.cos(n * np.pi * Y / b) * np.sin(p * np.pi * Z / d)

        # Waveguide-like relations (pattern-correct; amplitudes scaled for visualization)
        Ex = -(1j * beta / kc2_safe) * dEz_dx
        Ey = -(1j * beta / kc2_safe) * dEz_dy
        Hx = (1j * w * eps / kc2_safe) * dEz_dy
        Hy = -(1j * w * eps / kc2_safe) * dEz_dx
        Hz = 0 * Ez

    else:
        # TE: Ez = 0, choose Hz with cosine in x,y and sine in z (common for p>=1 modes used here)
        Hz = np.cos(m * np.pi * X / a) * np.cos(n * np.pi * Y / b) * np.sin(p * np.pi * Z / d)

        dHz_dx = -(m * np.pi / a) * np.sin(m * np.pi * X / a) * np.cos(n * np.pi * Y / b) * np.sin(p * np.pi * Z / d)
        dHz_dy = -(n * np.pi / b) * np.cos(m * np.pi * X / a) * np.sin(n * np.pi * Y / b) * np.sin(p * np.pi * Z / d)

        # Waveguide-like relations
        Ex = -(1j * w * mu / kc2_safe) * dHz_dy
        Ey = (1j * w * mu / kc2_safe) * dHz_dx
        Ez = 0 * Hz
        Hx = -(1j * beta / kc2_safe) * dHz_dx
        Hy = -(1j * beta / kc2_safe) * dHz_dy

    Emag = np.sqrt(np.abs(Ex) ** 2 + np.abs(Ey) ** 2 + np.abs(Ez) ** 2).real
    Hmag = np.sqrt(np.abs(Hx) ** 2 + np.abs(Hy) ** 2 + np.abs(Hz) ** 2).real
    return x, y, z, Emag, Hmag

def cyl_fields(R, d, er, f0, family, m, n, p, plane="xy", nxy=240, nz=200):
    """
    Curated cylindrical field visualization:
    - TM: Ez ~ J_m(chi r/R) cos(m phi) cos(p pi z/d)
         Hphi derived from radial derivative (dominant for m=0, good for TM010/TM011)
    - TE: Hz ~ J_m(chi' r/R) cos(m phi) sin(p pi z/d)
         Ephi derived from radial derivative (dominant visualization)
    This gives physically meaningful magnitude maps for the supported "basic modes".
    """
    w = 2 * np.pi * f0
    eps = er * epsilon_0
    mu = mu_0

    if family == "TM":
        chi = jn_zeros(m, n)[-1]
        Zfac = (np.cos(p * np.pi * (0.5 * d) / d) if p != 0 else 1.0)  # used for XY mid-plane; overwritten in XZ
    else:
        chi = jnp_zeros(m, n)[-1]
        Zfac = np.sin(p * np.pi * (0.5 * d) / d)  # TE uses sin so Hz=0 at endplates

    # helpers
    def Ez_rphi(r, phi, z):
        # TM longitudinal electric component
        return jv(m, chi * r / R) * np.cos(m * phi) * np.cos(p * np.pi * z / d)

    def Hz_rphi(r, phi, z):
        # TE longitudinal magnetic component
        return jv(m, chi * r / R) * np.cos(m * phi) * np.sin(p * np.pi * z / d)

    if plane == "xy":
        # z fixed at mid-plane
        z0 = 0.5 * d
        lim = R
        x = np.linspace(-lim, lim, nxy)
        y = np.linspace(-lim, lim, nxy)
        X, Y = np.meshgrid(x, y, indexing="ij")
        r = np.sqrt(X ** 2 + Y ** 2)
        phi = np.arctan2(Y, X)
        inside = r <= R

        if family == "TM":
            Ez = np.zeros_like(r)
            Ez[inside] = Ez_rphi(r[inside], phi[inside], z0)

            # radial derivative: d/dr J_m(chi r/R) = (chi/R) * J'_m(...)
            dJ_dr = np.zeros_like(r)
            dJ_dr[inside] = (chi / R) * jvp(m, chi * r[inside] / R, 1)

            # Dominant magnetic component around phi (pattern-correct scaling)
            Hphi = np.zeros_like(r)
            Hphi[inside] = np.abs(dJ_dr[inside] * np.cos(m * phi[inside]) * np.cos(p * np.pi * z0 / d)) / (w * mu + 1e-30)

            Emag = np.abs(Ez)
            Hmag = np.abs(Hphi)

        else:
            Hz = np.zeros_like(r)
            Hz[inside] = Hz_rphi(r[inside], phi[inside], z0)

            dJ_dr = np.zeros_like(r)
            dJ_dr[inside] = (chi / R) * jvp(m, chi * r[inside] / R, 1)

            # Dominant transverse electric component (pattern-correct scaling)
            Ephi = np.zeros_like(r)
            Ephi[inside] = np.abs(dJ_dr[inside] * np.cos(m * phi[inside]) * np.sin(p * np.pi * z0 / d)) * (w * mu) / (chi ** 2 + 1e-30)

            Emag = np.abs(Ephi)
            Hmag = np.abs(Hz)

        return X, Y, Emag, Hmag

    elif plane == "xz":
        # y=0 slice, vary z
        x = np.linspace(-R, R, nxy)
        z = np.linspace(0, d, nz)
        X, Z = np.meshgrid(x, z, indexing="ij")
        r = np.abs(X)
        phi = np.zeros_like(r)  # y=0 => phi = 0 or pi; cos(m phi) handles sign, for magnitude doesn't matter
        inside = r <= R

        if family == "TM":
            Ez = np.zeros_like(r)
            Ez[inside] = Ez_rphi(r[inside], phi[inside], Z[inside])

            dJ_dr = np.zeros_like(r)
            dJ_dr[inside] = (chi / R) * jvp(m, chi * r[inside] / R, 1)

            Hphi = np.zeros_like(r)
            Hphi[inside] = np.abs(dJ_dr[inside] * np.cos(m * phi[inside]) * np.cos(p * np.pi * Z[inside] / d)) / (w * mu + 1e-30)

            Emag = np.abs(Ez)
            Hmag = np.abs(Hphi)

        else:
            Hz = np.zeros_like(r)
            Hz[inside] = Hz_rphi(r[inside], phi[inside], Z[inside])

            dJ_dr = np.zeros_like(r)
            dJ_dr[inside] = (chi / R) * jvp(m, chi * r[inside] / R, 1)

            Ephi = np.zeros_like(r)
            Ephi[inside] = np.abs(dJ_dr[inside] * np.cos(m * phi[inside]) * np.sin(p * np.pi * Z[inside] / d)) * (w * mu) / (chi ** 2 + 1e-30)

            Emag = np.abs(Ephi)
            Hmag = np.abs(Hz)

        return X, Z, Emag, Hmag

    else:
        raise ValueError("plane must be 'xy' or 'xz' (YZ is not directly meaningful in cylindrical coordinates without mapping).")

# ----------------------------
# Mode separation report
# ----------------------------
def mode_separation_rect(a, b, d, er, family_target, m_t, n_t, p_t, f0_target, QL, max_index=3, topk=10):
    rows = []
    for fam in ["TE", "TM"]:
        for m in range(0, max_index + 1):
            for n in range(0, max_index + 1):
                for p in range(0, max_index + 1):
                    ok, _ = rect_mode_exists(fam, m, n, p)
                    if not ok:
                        continue
                    if m == 0 and n == 0 and p == 0:
                        continue
                    f = rect_freq(a, b, d, m, n, p, er)
                    rows.append({"family": fam, "mode": f"{fam}{m}{n}{p}", "m": m, "n": n, "p": p, "f_Hz": f})

    df = pd.DataFrame(rows)
    df["delta_Hz"] = np.abs(df["f_Hz"] - f0_target)

    # remove target mode itself (exact match by indices/family)
    df = df[~((df["family"] == family_target) & (df["m"] == m_t) & (df["n"] == n_t) & (df["p"] == p_t))]

    df = df.sort_values("delta_Hz").head(topk).reset_index(drop=True)

    BW = f0_target / max(QL, 1e-9)
    threshold = 5.0 * BW
    df["flag_close"] = df["delta_Hz"] < threshold
    return df, BW, threshold

def mode_separation_cyl(R, d, er, family_target, m_t, n_t, p_t, f0_target, QL, max_m=3, max_n=3, max_p=3, topk=10):
    rows = []
    for fam in ["TE", "TM"]:
        for m in range(0, max_m + 1):
            for n in range(1, max_n + 1):
                for p in range(0, max_p + 1):
                    ok, _ = cyl_mode_exists(fam, m, n, p)
                    if not ok:
                        continue
                    f = cyl_freq(R, d, fam, m, n, p, er)
                    rows.append({"family": fam, "mode": f"{fam}_{m}{n}{p}", "m": m, "n": n, "p": p, "f_Hz": f})

    df = pd.DataFrame(rows)
    df["delta_Hz"] = np.abs(df["f_Hz"] - f0_target)

    df = df[~((df["family"] == family_target) & (df["m"] == m_t) & (df["n"] == n_t) & (df["p"] == p_t))]

    df = df.sort_values("delta_Hz").head(topk).reset_index(drop=True)

    BW = f0_target / max(QL, 1e-9)
    threshold = 5.0 * BW
    df["flag_close"] = df["delta_Hz"] < threshold
    return df, BW, threshold

# ----------------------------
# Plotting helpers + export
# ----------------------------
def fig_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()

def render_map(title, X, Y, Z, xlabel, ylabel):
    fig, ax = plt.subplots()
    im = ax.imshow(
        Z.T if Z.shape == X.shape else Z,
        origin="lower",
        extent=[X.min(), X.max(), Y.min(), Y.max()],
        aspect="auto",
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return fig


def build_pdf_report(meta_lines, images: dict) -> bytes:
    buf = io.BytesIO()
    cpdf = canvas.Canvas(buf, pagesize=A4)
    w, h = A4

    x0, y0 = 18 * mm, h - 18 * mm
    cpdf.setFont("Helvetica-Bold", 14)
    cpdf.drawString(x0, y0, "Cavity Resonator Design Report (Ideal Eigenmode)")
    cpdf.setFont("Helvetica", 10)

    y = y0 - 10 * mm
    for line in meta_lines:
        cpdf.drawString(x0, y, line[:120])
        y -= 6 * mm
        if y < 20 * mm:
            cpdf.showPage()
            y = h - 20 * mm
            cpdf.setFont("Helvetica", 10)

    for name, png_bytes in images.items():
        cpdf.showPage()
        cpdf.setFont("Helvetica-Bold", 12)
        cpdf.drawString(x0, h - 18 * mm, name)

        img_reader = ImageReader(io.BytesIO(png_bytes))

        img_w = w - 2 * x0
        img_h = h - 40 * mm
        cpdf.drawImage(
            img_reader,
            x0, 18 * mm,
            width=img_w,
            height=img_h,
            preserveAspectRatio=True,
            anchor='c'
        )

    cpdf.save()
    buf.seek(0)
    return buf.getvalue()


# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Cavity GUI (Ideal Modes)", layout="wide")
st.title("Cavity Resonator GUI")

colA, colB = st.columns([1, 1])

with colA:
    f0 = st.number_input("Target frequency f0 (Hz)", min_value=1e6, value=2.45e9, step=1e6, format="%.0f")
    medium_name = st.selectbox("Medium inside cavity (uniform fill)", list(MEDIA.keys()))
    er = MEDIA[medium_name]["er"]
    QL = st.number_input("Assumed loaded Q (for mode-separation check)", min_value=10.0, value=500.0, step=10.0)

with colB:
    geom = st.radio("Geometry", ["Rectangular", "Cylindrical"], horizontal=True)
    st.write(f"Selected **εr = {er}**")

# Mode picker that adapts to geometry
if geom == "Rectangular":
    mode_name = st.selectbox("Choose mode (rectangular)", list(RECT_MODES.keys()))
    mode = RECT_MODES[mode_name]
    family, m, n, p = mode["family"], mode["m"], mode["n"], mode["p"]
    ok, reason = rect_mode_exists(family, m, n, p)
else:
    mode_name = st.selectbox("Choose mode (cylindrical)", list(CYL_MODES.keys()))
    mode = CYL_MODES[mode_name]
    family, m, n, p = mode["family"], mode["m"], mode["n"], mode["p"]
    ok, reason = cyl_mode_exists(family, m, n, p)

if not ok:
    st.error(f"Selected mode is not valid for this geometry: {reason}")
    st.stop()

st.subheader("1) Dimensioning")

if geom == "Rectangular":
    solve_for = st.selectbox("Solve for", ["d", "a", "b"])
    c1, c2, c3 = st.columns(3)

    with c1:
        a_in = st.number_input("a (m)", min_value=0.01, value=0.20, step=0.01, format="%.3f")
    with c2:
        b_in = st.number_input("b (m)", min_value=0.01, value=0.10, step=0.01, format="%.3f")
    with c3:
        d_in = st.number_input("d (m)", min_value=0.01, value=0.15, step=0.01, format="%.3f")

    # Depending on solve_for, treat one as unknown (still shown but overwritten)
    a, b, d = a_in, b_in, d_in
    if solve_for == "d":
        d, msg = rect_solve_dimension(f0, er, m, n, p, "d", a=a, b=b)
    elif solve_for == "a":
        a, msg = rect_solve_dimension(f0, er, m, n, p, "a", b=b, d=d)
    else:
        b, msg = rect_solve_dimension(f0, er, m, n, p, "b", a=a, d=d)

    if msg:
        st.error(msg)
        st.stop()

    f_check = rect_freq(a, b, d, m, n, p, er)
    st.success(f"Solved dimensions: a={a:.4f} m, b={b:.4f} m, d={d:.4f} m")
    st.write(f"Frequency check: f = {f_check:.6e} Hz (target {f0:.6e} Hz)")

else:
    solve_for = st.selectbox("Solve for", ["R", "d"])
    c1, c2 = st.columns(2)
    with c1:
        R_in = st.number_input("R (m)", min_value=0.01, value=0.10, step=0.01, format="%.3f")
    with c2:
        d_in = st.number_input("d (m)", min_value=0.01, value=0.20, step=0.01, format="%.3f")

    R, d = R_in, d_in
    if solve_for == "R":
        R, msg = cyl_solve_dimension(f0, er, family, m, n, p, "R", d=d)
    else:
        d, msg = cyl_solve_dimension(f0, er, family, m, n, p, "d", R=R)

    if msg:
        st.error(msg)
        st.stop()

    f_check = cyl_freq(R, d, family, m, n, p, er)
    st.success(f"Solved dimensions: R={R:.4f} m, d={d:.4f} m")
    st.write(f"Frequency check: f = {f_check:.6e} Hz (target {f0:.6e} Hz)")

st.subheader("2) Field magnitude plots (|E| and |H|)")

# Compute and plot fields
plot_images = {}  # name -> png_bytes

if geom == "Rectangular":
    # Field grid
    x, y, z, Emag, Hmag = rect_fields(a, b, d, er, f0, family, m, n, p)
    ix, iy, iz = len(x) // 2, len(y) // 2, len(z) // 2

    # XY at z=mid
    Xxy, Yxy = np.meshgrid(x, y, indexing="ij")
    figE_xy = render_map("|E| (XY plane, z=d/2)", Xxy, Yxy, Emag[:, :, iz], "x (m)", "y (m)")
    figH_xy = render_map("|H| (XY plane, z=d/2)", Xxy, Yxy, Hmag[:, :, iz], "x (m)", "y (m)")

    # XZ at y=mid
    Xxz, Zxz = np.meshgrid(x, z, indexing="ij")
    figE_xz = render_map("|E| (XZ plane, y=b/2)", Xxz, Zxz, Emag[:, iy, :], "x (m)", "z (m)")
    figH_xz = render_map("|H| (XZ plane, y=b/2)", Xxz, Zxz, Hmag[:, iy, :], "x (m)", "z (m)")

    # YZ at x=mid
    Yyz, Zyz = np.meshgrid(y, z, indexing="ij")
    figE_yz = render_map("|E| (YZ plane, x=a/2)", Yyz, Zyz, Emag[ix, :, :].T, "y (m)", "z (m)")
    figH_yz = render_map("|H| (YZ plane, x=a/2)", Yyz, Zyz, Hmag[ix, :, :].T, "y (m)", "z (m)")

    # Layout
    r1, r2 = st.columns(2)
    with r1:
        st.pyplot(figE_xy)
        st.pyplot(figE_xz)
        st.pyplot(figE_yz)
    with r2:
        st.pyplot(figH_xy)
        st.pyplot(figH_xz)
        st.pyplot(figH_yz)

    # Export PNG
    plot_images["E_XY.png"] = fig_to_png_bytes(figE_xy)
    plot_images["H_XY.png"] = fig_to_png_bytes(figH_xy)
    plot_images["E_XZ.png"] = fig_to_png_bytes(figE_xz)
    plot_images["H_XZ.png"] = fig_to_png_bytes(figH_xz)
    plot_images["E_YZ.png"] = fig_to_png_bytes(figE_yz)
    plot_images["H_YZ.png"] = fig_to_png_bytes(figH_yz)

else:
    # Cylindrical: show XY at z=d/2 and XZ at y=0 (YZ can be treated similarly, but redundant due to symmetry)
    X, Y, Em_xy, Hm_xy = cyl_fields(R, d, er, f0, family, m, n, p, plane="xy")
    X2, Z2, Em_xz, Hm_xz = cyl_fields(R, d, er, f0, family, m, n, p, plane="xz")

    figE_xy = render_map("|E| (XY plane, z=d/2)", X, Y, Em_xy, "x (m)", "y (m)")
    figH_xy = render_map("|H| (XY plane, z=d/2)", X, Y, Hm_xy, "x (m)", "y (m)")
    figE_xz = render_map("|E| (XZ plane, y=0)", X2, Z2, Em_xz, "x (m)", "z (m)")
    figH_xz = render_map("|H| (XZ plane, y=0)", X2, Z2, Hm_xz, "x (m)", "z (m)")

    r1, r2 = st.columns(2)
    with r1:
        st.pyplot(figE_xy)
        st.pyplot(figE_xz)
    with r2:
        st.pyplot(figH_xy)
        st.pyplot(figH_xz)

    plot_images["E_XY.png"] = fig_to_png_bytes(figE_xy)
    plot_images["H_XY.png"] = fig_to_png_bytes(figH_xy)
    plot_images["E_XZ.png"] = fig_to_png_bytes(figE_xz)
    plot_images["H_XZ.png"] = fig_to_png_bytes(figH_xz)

st.subheader("3) Mode separation report")

if geom == "Rectangular":
    df_sep, BW, thr = mode_separation_rect(a, b, d, er, family, m, n, p, f0, QL)
else:
    df_sep, BW, thr = mode_separation_cyl(R, d, er, family, m, n, p, f0, QL)

st.write(f"Estimated bandwidth: **BW ≈ f0/QL = {BW:.3e} Hz**")
st.write(f"Flag threshold: **Δf < 5×BW = {thr:.3e} Hz** (modes this close are likely to interfere)")

df_show = df_sep.copy()
df_show["f_Hz"] = df_show["f_Hz"].map(lambda v: f"{v:.6e}")
df_show["delta_Hz"] = df_show["delta_Hz"].map(lambda v: f"{v:.6e}")
st.dataframe(df_show, width='content')

if df_sep["flag_close"].any():
    st.warning("One or more neighboring modes are within 5×BW. Consider adjusting dimensions or choosing a different mode.")
else:
    st.success("Nearest modes are well separated relative to the assumed bandwidth.")

st.subheader("4) Export (PNG + PDF)")

# PNG download buttons
png_cols = st.columns(4)
png_items = list(plot_images.items())
for i, (name, data) in enumerate(png_items):
    with png_cols[i % 4]:
        st.download_button(
            label=f"Download {name}",
            data=data,
            file_name=name,
            mime="image/png",
        )

# PDF report (meta + include plots)
meta = [
    f"Geometry: {geom}",
    f"Mode: {mode_name} (family={family}, indices m={m}, n={n}, p={p})",
    f"Target frequency f0: {f0:.6e} Hz",
    f"Medium: {medium_name}, εr={er}",
    f"Assumed loaded QL: {QL}",
]
if geom == "Rectangular":
    meta += [f"Solved dimensions: a={a:.6f} m, b={b:.6f} m, d={d:.6f} m"]
else:
    meta += [f"Solved dimensions: R={R:.6f} m, d={d:.6f} m"]

meta += [
    f"Mode-separation estimate: BW≈{BW:.6e} Hz, threshold 5×BW≈{thr:.6e} Hz",
    "Note: Ideal PEC eigenmode model (no couplers/loads). Real hardware shifts f0 and alters fields.",
]

# Put selected images into PDF (limit for size; include all current plots)
pdf_bytes = build_pdf_report(meta, {k: v for k, v in plot_images.items()})

st.download_button(
    label="Download PDF report",
    data=pdf_bytes,
    file_name="cavity_report.pdf",
    mime="application/pdf",
)

st.caption(
    "If you select a mode that is not valid for the chosen geometry, the app will stop and explain why. "
    "For cylindrical cavities, XY and XZ are shown; YZ is redundant by symmetry in many cases."
)
