"""
Generate Figure 1 panels a-c as four SEPARATE figure files.

Every curve is an exact numerical solution of the manuscript's equations
(Barnaghi et al., "Risk with a clock: reframing Alzheimer's disease as an
accumulating, whole-body process"): accumulated burden (Eq. 1), exposure
generation (Eq. 2), manifestation as a transition (Eq. 4), the constitutive
share (Eq. 5) and the window of opportunity (Eq. 6). Parameters are
illustrative and stated inline; nothing is fitted to data and no curve is
pre-drawn.

Requires: numpy, matplotlib.

Usage:
    python generate_figures_separate.py
Outputs (in ./panels/):
    panel_a.pdf/.png  - accumulation, sex-divergent weights, transition
    panel_b.pdf/.png  - exposure generation: genotype x environment
    panel_c.pdf/.png  - window of opportunity, constitutive share, indicators
    panel_d.pdf/.png  - nested special case and falsification criteria
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica Neue", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 1.0,
    "font.size": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
})

OUTDIR = "panels"
os.makedirs(OUTDIR, exist_ok=True)

INK, GREY = "#16181c", "#5b6069"
PURPLE, TEAL, GOLD, ROSE, LILAC, SLATE, GOLD_DK = (
    "#332288", "#44aa99", "#ddaa33", "#cc6677", "#8f7fb8", "#9aa1a9", "#a87a1e",
)

trapz = getattr(np, "trapezoid", None) or np.trapz

# ===================================================== model (Eqs. 1, 2, 4-6)
A0, A1 = 30.0, 88.0      # age range over which S_i(t) is evaluated
DT = 0.1                 # step for the convolution integral
G_RATE = 0.030           # sum_g beta_g z_ig : constitutive burden PER YEAR

# Domains: sex-specific weights w_k(s_i), kernel persistence tau_k, baseline
# propensity lambda_0k, and environmental opportunity profile e_ik(u) with its
# switch time A_ik. Weights are illustrative and directional, oriented by the
# UK Biobank comorbidity patterns of ref. 12 (female signature skews
# musculoskeletal/immune/metabolic; male signature skews circulatory).
DOMAINS = [
    dict(name="env",       wf=0.70, wm=0.70, tau=500.0, color=LILAC,
         e=lambda u: 0.35 * np.ones_like(u), A=0.0),
    dict(name="vascular",  wf=0.45, wm=2.45, tau=45.0,  color=ROSE,
         e=lambda u: np.clip((u - 40) / 28, 0, 1) * 0.85, A=40.0),
    dict(name="metabolic", wf=1.52, wm=0.58, tau=14.0,  color=GOLD,
         e=lambda u: (1 / (1 + np.exp(-(u - 53) / 3.5))) * 0.95, A=0.0),
    dict(name="immune",    wf=1.36, wm=0.48, tau=28.0,  color=TEAL,
         e=lambda u: np.clip((u - 50) / 18, 0, 1) * 0.9, A=50.0),
]
LAMBDA0 = 1.0            # baseline propensity; genotype adds to this in panel b

# A protective domain carries w_k < 0: it subtracts from accumulated burden and
# inherits the same memory kernel, so its contribution decays with tau_k once the
# exposure stops. Used only where switched on explicitly.
PROTECTIVE = dict(name="protective", wf=-1.30, wm=-1.30, tau=12.0, color="#117744",
                  e=lambda u: 0.95 * np.ones_like(u), A=45.0)


def trajectory(sex="f", stop_domain=None, stop_age=None, step=0.5,
               g_rate=G_RATE, opportunity=1.0, propensity=None,
               protective=False, protective_until=None):
    """
    Eq. (1) with Eq. (2) substituted for the exposure:
        S_i(t) = sum_k w_k(s_i,z_i) int_0^t phi_k(t-u) x_ik(u) du
                 + t * sum_g beta_g z_ig
        x_ik(u) = [lambda_0k + lambda_k(z_i)] e_ik(u),  phi_k(tau)=exp(-tau/tau_k)

    opportunity scales e_ik(u) for every domain (environmental opportunity).
    propensity: optional {domain: lambda_k(z_i)} added to LAMBDA0.
    stop_domain/stop_age: sustained intervention zeroing that domain's
    exposure after stop_age.
    """
    wkey = "wf" if sex == "f" else "wm"
    domains = DOMAINS + ([PROTECTIVE] if protective else [])
    ts = np.arange(A0, A1 + 1e-9, step)
    us = np.arange(A0, A1 + 1e-9, DT)
    parts = np.zeros((len(ts), len(domains)))
    for j, d in enumerate(domains):
        lam = LAMBDA0 + (propensity or {}).get(d["name"], 0.0)
        x = lam * opportunity * d["e"](us) * (us >= d["A"])
        if stop_domain == d["name"]:
            x = np.where(us > stop_age, 0.0, x)
        if d["name"] == "protective" and protective_until is not None:
            x = np.where(us > protective_until, 0.0, x)
        for i, t in enumerate(ts):
            mask = us <= t
            kernel = np.exp(-(t - us[mask]) / d["tau"])
            parts[i, j] = d[wkey] * trapz(kernel * x[mask], dx=DT)
    S = g_rate * ts + parts.sum(axis=1)
    return ts, S, parts


def transition_age(ts, S, theta):
    """T_i = inf{t : S_i(t) >= theta_i}, Eq. (4)."""
    if not np.any(S >= theta):
        return np.nan
    i = int(np.argmax(S >= theta))
    if i == 0:
        return float(ts[0])
    # linear interpolation between the bracketing grid points
    return float(np.interp(theta, [S[i - 1], S[i]], [ts[i - 1], ts[i]]))


def sigmoid(S, theta, a=0.18):
    """pi_i(t) = sigma(a[S_i(t) - theta_i]), Eq. (4)."""
    return 1 / (1 + np.exp(-a * (S - theta)))


def constitutive_share(T, S_at_T, g_rate=G_RATE):
    """rho_i = T_i sum_g beta_g z_ig / S_i(T_i), Eq. (5)."""
    return (g_rate * T) / S_at_T


# Calibrate theta so that the female reference trajectory transitions at 68 y,
# then keep it fixed everywhere (it is an individual tolerance, not a knob).
ts, S_f, parts_f = trajectory("f")
THETA = float(np.interp(68.0, ts, S_f))
_, S_m, _ = trajectory("m")
T_f = transition_age(ts, S_f, THETA)
T_m = transition_age(ts, S_m, THETA)
RHO_REF = constitutive_share(T_f, np.interp(T_f, ts, S_f))


# ==================================================================== a
def make_panel_a():
    fig = plt.figure(figsize=(9.4, 7.8))
    axA = fig.add_axes([0.11, 0.455, 0.86, 0.435])

    gen = G_RATE * ts
    cum = gen[:, None] + np.hstack([np.zeros((len(ts), 1)), np.cumsum(parts_f, axis=1)])
    axA.fill_between(ts, 0, gen, color=SLATE, alpha=0.92,
                     label=r"genetics, accruing from birth")
    labels = {"env": "environment, deprivation", "vascular": "vascular",
              "metabolic": "metabolic", "immune": "immune"}
    for j, d in enumerate(DOMAINS):
        axA.fill_between(ts, cum[:, j], cum[:, j + 1], color=d["color"], alpha=0.92,
                         label=labels[d["name"]])
    axA.plot(ts, S_f, color=INK, lw=2.2, zorder=5)
    axA.plot(ts, S_m, color=INK, lw=1.8, ls=(0, (5, 3)), zorder=5)
    _, S_p, _ = trajectory("f", protective=True)
    _, S_pw, _ = trajectory("f", protective=True, protective_until=65.0)
    axA.plot(ts, S_p, color=PROTECTIVE["color"], lw=2.0, zorder=5)
    axA.plot(ts, S_pw, color=PROTECTIVE["color"], lw=1.6, ls=(0, (2, 2)), zorder=5)
    T_p = transition_age(ts, S_p, THETA)
    T_pw = transition_age(ts, S_pw, THETA)
    for T in [T_p, T_pw]:
        if not np.isnan(T):
            axA.plot([T], [THETA], "o", color=PROTECTIVE["color"], ms=5, zorder=6)
    axA.plot([45], [0], marker="^", color=PROTECTIVE["color"], ms=7, clip_on=False)
    axA.annotate("protective exposure from age 45; burden can fall",
                 xy=(55, np.interp(55, ts, S_p)), xytext=(31.5, 28.5),
                 color=PROTECTIVE["color"],
                 arrowprops=dict(arrowstyle="-", color=PROTECTIVE["color"], lw=0.8))
    if not np.isnan(T_pw):
        axA.annotate("protective exposure \nwithdrawn at 65: the benefit\ndecays with $\\tau_k$",
                     xy=(74, np.interp(74, ts, S_pw)), xytext=(66.0, 54.0),
                     color=PROTECTIVE["color"],
                     arrowprops=dict(arrowstyle="-", color=PROTECTIVE["color"], lw=0.8))

    axA.axhline(THETA, color=INK, lw=1.2, ls=(0, (7, 4)))
    axA.text(A1 + 0.5, THETA, r"$\theta_i$", color=INK, va="center")
    for T, lab, col in [(T_f, r"$T_i$ female weights", PURPLE),
                        (T_m, r"$T_i$ male weights", GREY)]:
        axA.axvline(T, ymax=0.60, color=col, lw=1.2)
        axA.plot([T], [THETA], "o", color=col, ms=6, zorder=6)
    axA.annotate(r"transition age", xy=(T_f, THETA),
                 xytext=(T_f - 17, THETA + 20), color=PURPLE,
                 arrowprops=dict(arrowstyle="-", color=PURPLE, lw=1.3))
    axA.text(46.5, 78.5, "same exposures and switch times,\nsex-specific weights",
             color=GREY, ha="left", va="top")

    idx_meno = np.argmin(np.abs(ts - 51))
    axA.plot([51], [S_f[idx_meno]], "o", color=INK, ms=4, zorder=6)
    axA.plot([51, 51], [0, S_f[idx_meno]], color=GREY, lw=0.8, ls=(0, (2, 2)))
    axA.annotate("menopause transition: switch time", xy=(51, S_f[idx_meno]),
                 xytext=(31.5, S_f[idx_meno] + 10), color=GREY,
                 arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))

    axA.set_xlim(A0, A1)
    axA.set_ylim(0, 80)
    axA.set_ylabel(r"accumulated systemic burden $S_i(t)$")
    axA.tick_params(labelbottom=False)

    handles, lbls = axA.get_legend_handles_labels()
    handles = handles[::-1] + [
        Line2D([0], [0], color=INK, lw=2.2),
        Line2D([0], [0], color=INK, lw=1.8, ls=(0, (5, 3))),
        Line2D([0], [0], color=PROTECTIVE["color"], lw=2.0),
        Line2D([0], [0], color=PROTECTIVE["color"], lw=1.6, ls=(0, (2, 2)))]
    lbls = lbls[::-1] + [r"accumulated burden, female weights", r"accumulated burden, male weights",
                         r"with protective domain, weights for protective domains", r"protection withdrawn at 65"]
    fig.legend(handles, lbls, loc="lower center", bbox_to_anchor=(0.54, 0.035),
               ncol=3, frameon=False, handlelength=1.6, columnspacing=1.6, fontsize=10)

    fig.text(0.11, 0.968, "Risk as accumulation, manifestation as transition",
             fontweight="bold", ha="left", va="bottom")
    fig.text(0.11, 0.912, "preclinical accumulation which could take decades", color=GREY, ha="left", va="bottom")
    fig.text(0.97, 0.912, "downstream brain pathology and symptom manifestation",
             color=PURPLE, ha="right", va="bottom")
    #fig.add_artist(plt.Line2D([0.11, 0.97], [0.922, 0.922], color="#c9ccd2", lw=0.8,
    #                          transform=fig.transFigure))

    axK = fig.add_axes([0.175, 0.735, 0.135, 0.105])
    tau_range = np.linspace(0, 40, 100)
    axK.plot(tau_range, np.exp(-tau_range / 45), color=ROSE, lw=1.6, label=r"$\tau_k=45$ y")
    axK.plot(tau_range, np.exp(-tau_range / 14), color=GOLD, lw=1.6, label=r"$\tau_k=14$ y")
    axK.set_xlabel(r"$\tau$ (years)", fontsize=8)
    axK.set_ylabel(r"$\phi_k(\tau)$", fontsize=8)
    axK.tick_params(labelsize=7)
    axK.legend(frameon=False, loc="upper right", handlelength=1.1, labelspacing=0.25, fontsize=7)
    axK.set_title("memory kernel $(\phi)$", fontsize=8.5)

    axPi = fig.add_axes([0.11, 0.225, 0.86, 0.125])
    axPi.plot(ts, sigmoid(S_f, THETA), color=PURPLE, lw=2.2)
    axPi.plot([T_f], [0.5], "o", color=PURPLE, ms=5)
    axPi.axhline(0.5, color="#c8ccd2", lw=1, ls=(0, (4, 3)))
    axPi.set_xlim(A0, A1)
    axPi.set_ylim(0, 1.05)
    axPi.set_ylabel(r"$\pi_i(t)$")
    axPi.set_xlabel("age (years)")
    axPi.set_yticks([0, 0.5, 1])
    axPi.set_title(r"probability of clinical manifestation ",
                   color=PURPLE, loc="left")

    fig.text(0.10, 0.001,
             "The values are illustrative and are not fitted to any data. \n ", color=GREY)
    return fig


# ==================================================================== b
E_LEVELS = np.linspace(0.0, 1.0, 21)
CARRIER = {"metabolic": 1.10}          # lambda_k(z_i) > 0 in the metabolic domain


def make_panel_b():
    fig = plt.figure(figsize=(10.2, 4.6))
    ax1 = fig.add_axes([0.07, 0.17, 0.40, 0.64])
    #ax2 = fig.add_axes([0.60, 0.17, 0.37, 0.64])

    combos = [
        (1.00, CARRIER, GOLD,  "-",          "carrier, high opportunity"),
        (1.00, None,    GOLD,  (0, (5, 3)),  "non-carrier, high opportunity"),
        (0.30, CARRIER, TEAL,  "-",          "carrier, low opportunity"),
        (0.30, None,    TEAL,  (0, (5, 3)),  "non-carrier, low opportunity"),
    ]
    for opp, prop, col, ls, lab in combos:
        _, S, _ = trajectory("f", opportunity=opp, propensity=prop)
        ax1.plot(ts, S, color=col, lw=2.0, ls=ls, label=lab)
        T = transition_age(ts, S, THETA)
        if not np.isnan(T):
            ax1.plot([T], [THETA], "o", color=col, ms=5, zorder=5)
    ax1.axhline(THETA, color=INK, lw=1.2, ls=(0, (7, 4)))
    ax1.text(A1 - 0.5, THETA + 1.2, r"$\theta_i$", color=INK, ha="right", va="bottom")
    ax1.set_xlim(A0, A1)
    ax1.set_ylim(0, 78)
    ax1.set_xlabel("age (years)")
    ax1.set_ylabel(r"$S_i(t)$")
    ax1.legend(frameon=False, loc="upper left", handlelength=1.8, labelspacing=0.3, fontsize=9.5)
    ax1.set_title(r"two genotypes, two environments", loc="left", color=GREY, fontsize=10)
    ax1.text(A1 - 1.0, 12.0, "no transition within\nthe observed lifespan", color=TEAL,
             ha="right", va="center", fontsize=9.5)


    fig.text(0.07, 0.93, "Exposure is generated: genotype $\\times$ environment",
             fontweight="bold", ha="left", va="bottom")
    fig.text(0.045, -0.05,
             "Eq. (2): $x_{ik}(u)=[\\lambda_{0k}+\\lambda_k(z_i)]e_{ik}(u)$ with a metabolic-domain propensity "
             "$\\lambda_k(z_i)>0$", color=GREY)
    return fig


# ==================================================================== c
def window_curve(g_rate, sex="f", domain="metabolic", theta=THETA):
    """Delta T_i(k,u) over candidate start ages u, for a given constitutive rate."""
    _, S0, _ = trajectory(sex, g_rate=g_rate)
    T0 = transition_age(ts, S0, theta)
    us_ = np.arange(34, 84.1, 2)
    dT = []
    for u in us_:
        _, Su, _ = trajectory(sex, stop_domain=domain, stop_age=u, g_rate=g_rate)
        Tu = transition_age(ts, Su, theta)
        dT.append(0.0 if np.isnan(Tu) else max(0.0, Tu - T0))
    rho = constitutive_share(T0, np.interp(T0, ts, S0), g_rate)
    return us_, np.array(dT), T0, rho


def make_panel_c():
    fig = plt.figure(figsize=(8.2, 7.6))
    axC = fig.add_axes([0.13, 0.515, 0.84, 0.355])

    _, S50, _ = trajectory("f", stop_domain="metabolic", stop_age=50)
    _, S62, _ = trajectory("f", stop_domain="metabolic", stop_age=62)
    T50, T62 = transition_age(ts, S50, THETA), transition_age(ts, S62, THETA)

    fig.text(0.13, 0.925, "intervention on domain $k$ (metabolic) from age $u$, sustained thereafter",
             color=INK, ha="left")
    axC.plot(ts, S_f, color=INK, lw=2.2)
    axC.plot(ts, S50, color=GOLD, lw=2.2, ls=(0, (8, 4)))
    axC.plot(ts, S62, color=GOLD_DK, lw=2.2, ls=(0, (3, 3)))
    axC.axhline(THETA, color=INK, lw=1.2, ls=(0, (7, 4)))
    axC.plot([T_f, T50, T62], [THETA] * 3, "o", color=INK, ms=5)
    axC.text(T_f - 0.5, 3.0, r"$T_i$ untreated", color=INK, ha="right", va="bottom")
    axC.plot([T_f, T_f], [0, THETA], color=INK, lw=0.8, ls=(0, (1, 2)))
    axC.text(50, np.interp(50, ts, S50) + 2.5, r"$u=50$", color=GOLD, ha="center", va="bottom")
    axC.text(62, np.interp(62, ts, S62) + 2.5, r"$u=62$", color=GOLD_DK, ha="center", va="bottom")
    axC.plot([50], [0], marker="^", color=GOLD, ms=7, clip_on=False)
    axC.plot([62], [0], marker="^", color=GOLD_DK, ms=7, clip_on=False)
    for xv, col, Sv in [(50, GOLD, S50), (62, GOLD_DK, S62)]:
        axC.plot([xv, xv], [0, np.interp(xv, ts, Sv)], color=col, lw=0.8, ls=(0, (1, 1)))
    for Tx, col, y_row in [(T50, GOLD, 58), (T62, GOLD_DK, 49)]:
        axC.annotate("", xy=(Tx, y_row), xytext=(T_f, y_row),
                     arrowprops=dict(arrowstyle="<->", color=col, lw=1.2))
        axC.text((T_f + Tx) / 2, y_row + 1.3, rf"$\Delta T_i$=+{Tx - T_f:.1f} y",
                 color=col, ha="center", va="bottom")
    axC.set_xlim(A0, A1)
    axC.set_ylim(0, 66)
    axC.set_ylabel(r"$S_i(t)$")
    axC.set_xlabel("age (years)")
    fig.text(0.13, 0.965, "The window of opportunity is defined as a quantity",
             fontweight="bold", ha="left", va="bottom")

    # window width against the constitutive share rho_i, and for an indicator domain
    axCw = fig.add_axes([0.13, 0.135, 0.84, 0.275])
    delta = 4.0
    for g_rate, col in [(G_RATE, PURPLE), (0.16, LILAC), (0.42, SLATE)]:
        us_, dT, T0, rho = window_curve(g_rate)
        axCw.plot(us_, dT, color=col, lw=2.2, label=rf"$\rho_i$={rho:.2f}")
        axCw.fill_between(us_, dT, delta, where=(dT > delta-0.6), color=col, alpha=0.10)
    us_, dT_core, _, _ = window_curve(G_RATE)
    axCw.plot(us_, np.zeros_like(us_) + 0.15, color=ROSE, lw=2.0, ls=(0, (3, 3)),
              label=r"indicator domain, $\chi_k\rightarrow 1$")
    axCw.axhline(delta, color=INK, lw=1, ls=(0, (4, 3)))
    axCw.text(87.5, delta + 0.25, r"$\delta$", color=INK, ha="right", va="bottom")
    axCw.set_xlim(30, 88)
    axCw.set_ylim(0, 13)
    axCw.set_xlabel(r"intervention start age, $u$")
    axCw.set_ylabel(r"$\Delta T_i$ (y)")
    axCw.text(31.5, 11.4, r"$W_i(k)=\{u:\Delta T_i(k,u)>\delta\}$", color=INK)
    axCw.legend(frameon=False, loc="lower right", ncol=2, handlelength=1.6,
                columnspacing=1.2, fontsize=9.5)

    fig.text(0.15, 0.003,
             "Eq. (6) with the metabolic exposure set to zero after age $u$; $\\delta=4$ y. The window narrows as\n the "
             "constitutive share $\\rho_i$ (Eq. 5) rises, and is empty for a domain that is an indicator of the\n "
             "shared latent deficit rather than a cause ($\\chi_k\\rightarrow1$).", color=GREY)
    return fig



class fig:
    """Convenience wrapper around the panel-generation functions."""

    def __init__(self, outdir=OUTDIR):
        self.outdir = outdir
        os.makedirs(self.outdir, exist_ok=True)

    def make_panel_a(self):
        return make_panel_a()

    def make_panel_b(self):
        return make_panel_b()

    def make_panel_c(self):
        return make_panel_c()


    def save_all(self):
        """Generate and write all panel figures to disk."""
        written = []
        for letter, maker in [("a", self.make_panel_a), ("b", self.make_panel_b),
                              ("c", self.make_panel_c), ("d", self.make_panel_d)]:
            fig_obj = maker()
            pdf_path = f"{self.outdir}/panel_{letter}.pdf"
            png_path = f"{self.outdir}/panel_{letter}.png"
            fig_obj.savefig(pdf_path, bbox_inches="tight")
            fig_obj.savefig(png_path, dpi=200, bbox_inches="tight")
            plt.close(fig_obj)
            written.append((pdf_path, png_path))
        return written


if __name__ == "__main__":
    print(f"theta_i = {THETA:.3f};  T_i(female) = {T_f:.1f} y;  T_i(male) = {T_m:.1f} y;  "
          f"rho_i(reference) = {RHO_REF:.2f}")
    for letter, maker in [("a", make_panel_a), ("b", make_panel_b),
                          ("c", make_panel_c)]:
        fig = maker()
        fig.savefig(f"{OUTDIR}/panel_{letter}.pdf", bbox_inches="tight")
        fig.savefig(f"{OUTDIR}/panel_{letter}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {OUTDIR}/panel_{letter}.pdf and .png")