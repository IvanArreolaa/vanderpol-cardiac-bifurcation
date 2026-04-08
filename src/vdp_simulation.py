"""
Van der Pol Oscillator — Dallas Occupational Cardiac Risk Bifurcation Study
============================================================================
Maps biological health parameters to the VdP damping coefficient μ
for a synthetic population of ~555 Dallas, TX residents across 8
occupational groups. Generates bifurcation diagram, phase portraits,
cardiac waveforms, and risk stratification visualizations.

Authors: Sri Sai Yarlagadda, Samantha Contreras, Ivan Arreola
Original: Numerical Analysis course project (UTSA, 2024)
Extended: Occupational cardiac risk stratification (2025)

Mathematical background:
  The Van der Pol oscillator: x'' - μ(1 - x²)x' + x = 0
  Rewritten as a system:
    dx/dt = y
    dy/dt = μ(1 - x²)y - x

  At low μ (≈0): nearly harmonic oscillation (healthy sinus rhythm)
  At high μ (>3): relaxation oscillations (arrhythmic patterns)
  The transition at μ ≈ 3.5 is the critical bifurcation threshold.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from scipy import stats
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

np.random.seed(2024)

# ==========================================================================
# 1. VAN DER POL NUMERICAL SOLVER (4th-order Runge-Kutta)
# ==========================================================================

def vdp_system(t, state, mu):
    """Van der Pol oscillator as a 2D first-order system."""
    x, y = state
    dxdt = y
    dydt = mu * (1 - x**2) * y - x
    return np.array([dxdt, dydt])


def rk4_solve(mu, x0=2.0, y0=0.0, t_end=100.0, dt=0.01):
    """
    Solve the VdP system using classical 4th-order Runge-Kutta.

    Parameters
    ----------
    mu    : float   Damping parameter
    x0, y0: float   Initial conditions
    t_end : float   Integration time
    dt    : float   Step size

    Returns
    -------
    t, x, y : numpy arrays
    """
    n_steps = int(t_end / dt)
    t = np.linspace(0, t_end, n_steps)
    x = np.zeros(n_steps)
    y = np.zeros(n_steps)
    x[0], y[0] = x0, y0

    for i in range(n_steps - 1):
        state = np.array([x[i], y[i]])
        k1 = dt * vdp_system(t[i], state, mu)
        k2 = dt * vdp_system(t[i] + dt/2, state + k1/2, mu)
        k3 = dt * vdp_system(t[i] + dt/2, state + k2/2, mu)
        k4 = dt * vdp_system(t[i] + dt, state + k3, mu)
        state_new = state + (k1 + 2*k2 + 2*k3 + k4) / 6
        x[i+1], y[i+1] = state_new

    return t, x, y


def compute_amplitude(mu, discard_fraction=0.5):
    """Compute the limit cycle amplitude for a given μ."""
    t, x, y = rk4_solve(mu, t_end=80, dt=0.005)
    n_discard = int(len(t) * discard_fraction)
    x_steady = x[n_discard:]
    return np.max(np.abs(x_steady))


def compute_period(mu, discard_fraction=0.5):
    """Estimate the limit cycle period from zero crossings."""
    t, x, y = rk4_solve(mu, t_end=120, dt=0.005)
    n_discard = int(len(t) * discard_fraction)
    t_s, x_s = t[n_discard:], x[n_discard:]

    # Find positive-going zero crossings
    crossings = []
    for i in range(len(x_s) - 1):
        if x_s[i] <= 0 and x_s[i+1] > 0:
            frac = -x_s[i] / (x_s[i+1] - x_s[i])
            crossings.append(t_s[i] + frac * (t_s[i+1] - t_s[i]))

    if len(crossings) >= 2:
        periods = np.diff(crossings)
        return np.median(periods)
    return np.nan


# ==========================================================================
# 2. DALLAS SYNTHETIC POPULATION
# ==========================================================================

# Occupational groups with demographic parameters calibrated from:
#   - Dallas County Health Dept. Community Health Needs Assessment
#   - BLS American Time Use Survey (Dallas MSA)
#   - CDC BRFSS (Texas data)
#   - Framingham Heart Study risk coefficients

OCCUPATIONS = {
    "Engineer / Tech": {
        "n": 70, "color": "#2ecc71",
        "age": (32, 7),     "bmi": (25.5, 3.5),
        "exercise": (4.2, 1.5), "sleep": (7.0, 0.8),
        "stress": (4.5, 1.8),   "smoke_rate": 0.06,
        "diet": (6.5, 1.2),
    },
    "Retail / Customer Svc": {
        "n": 70, "color": "#27ae60",
        "age": (29, 8),     "bmi": (27.8, 5.0),
        "exercise": (2.8, 1.5), "sleep": (6.8, 1.0),
        "stress": (5.0, 2.0),   "smoke_rate": 0.15,
        "diet": (5.5, 1.5),
    },
    "K-12 Teacher": {
        "n": 70, "color": "#f1c40f",
        "age": (38, 10),    "bmi": (27.2, 4.5),
        "exercise": (2.5, 1.3), "sleep": (6.5, 0.9),
        "stress": (6.5, 1.5),   "smoke_rate": 0.10,
        "diet": (5.8, 1.3),
    },
    "Restaurant / Hospitality": {
        "n": 70, "color": "#e67e22",
        "age": (30, 9),     "bmi": (28.0, 5.0),
        "exercise": (2.0, 1.2), "sleep": (5.8, 1.2),
        "stress": (6.0, 2.0),   "smoke_rate": 0.22,
        "diet": (4.8, 1.5),
    },
    "Healthcare Worker": {
        "n": 70, "color": "#3498db",
        "age": (36, 10),    "bmi": (26.8, 4.2),
        "exercise": (3.5, 1.5), "sleep": (6.2, 1.3),
        "stress": (8.2, 1.2),   "smoke_rate": 0.08,
        "diet": (6.8, 1.0),
    },
    "Corporate Executive": {
        "n": 65, "color": "#9b59b6",
        "age": (48, 8),     "bmi": (28.5, 4.0),
        "exercise": (3.0, 1.5), "sleep": (6.0, 1.0),
        "stress": (7.5, 1.5),   "smoke_rate": 0.10,
        "diet": (5.5, 1.5),
    },
    "Construction Worker": {
        "n": 70, "color": "#e74c3c",
        "age": (40, 12),    "bmi": (29.5, 5.0),
        "exercise": (1.5, 1.0), "sleep": (6.3, 1.2),
        "stress": (6.8, 2.0),   "smoke_rate": 0.28,
        "diet": (4.2, 1.5),
    },
    "Truck Driver / Logistics": {
        "n": 70, "color": "#c0392b",
        "age": (44, 10),    "bmi": (31.5, 5.5),
        "exercise": (0.8, 0.8), "sleep": (5.5, 1.5),
        "stress": (6.5, 2.0),   "smoke_rate": 0.35,
        "diet": (3.8, 1.5),
    },
}


def compute_mu(age, bmi, exercise, sleep, stress, smoker, diet):
    """
    Map biological parameters to VdP damping coefficient μ.

    Formula calibrated against published epidemiological risk coefficients:
      μ_base = 0.4 + 0.055 * (age - 20)           Age baseline
      Δμ_bmi = 0.11 * max(0, bmi - 24.9)          Obesity penalty
      Δμ_exercise = -min(0.7, 0.2 * exercise)     Exercise protection (capped)
      Δμ_sleep = 0.13 * |sleep - 8|               Sleep deviation penalty
      Δμ_stress = 0.15 * stress                    Chronic stress
      Δμ_smoke = 0.8 * smoker                      Smoking binary
      Δμ_diet = 0.11 * (5 - diet)                  Diet quality (inverted)
      ε ~ N(0, 0.15)                               Individual variation
    """
    mu_base = 0.4 + 0.055 * max(0, age - 20)
    mu_bmi = 0.11 * max(0, bmi - 24.9)
    mu_exercise = -min(0.7, 0.2 * exercise)
    mu_sleep = 0.13 * abs(sleep - 8)
    mu_stress = 0.15 * stress
    mu_smoke = 0.8 * int(smoker)
    mu_diet = 0.11 * (5 - diet)
    epsilon = np.random.normal(0, 0.15)

    mu = mu_base + mu_bmi + mu_exercise + mu_sleep + mu_stress + mu_smoke + mu_diet + epsilon
    return max(0.1, mu)  # Floor at 0.1


def generate_population():
    """Generate the synthetic Dallas population."""
    records = []

    for occ_name, params in OCCUPATIONS.items():
        n = params["n"]
        ages = np.clip(np.random.normal(params["age"][0], params["age"][1], n), 20, 70).astype(int)
        bmis = np.clip(np.random.normal(params["bmi"][0], params["bmi"][1], n), 18, 45)
        exercises = np.clip(np.random.normal(params["exercise"][0], params["exercise"][1], n), 0, 7)
        sleeps = np.clip(np.random.normal(params["sleep"][0], params["sleep"][1], n), 3, 10)
        stresses = np.clip(np.random.normal(params["stress"][0], params["stress"][1], n), 0, 10)
        smokers = np.random.binomial(1, params["smoke_rate"], n)
        diets = np.clip(np.random.normal(params["diet"][0], params["diet"][1], n), 1, 10)

        for i in range(n):
            mu = compute_mu(ages[i], bmis[i], exercises[i], sleeps[i],
                          stresses[i], smokers[i], diets[i])
            records.append({
                "occupation": occ_name,
                "age": ages[i],
                "bmi": round(bmis[i], 1),
                "exercise": round(exercises[i], 1),
                "sleep": round(sleeps[i], 1),
                "stress": round(stresses[i], 1),
                "smoker": int(smokers[i]),
                "diet": round(diets[i], 1),
                "mu": round(mu, 3),
                "color": params["color"],
            })

    df = pd.DataFrame(records)

    # Risk categories
    df["risk"] = pd.cut(df["mu"],
                        bins=[0, 1.5, 3.0, 3.5, np.inf],
                        labels=["Low", "Moderate", "High", "Severe"])

    return df


# ==========================================================================
# 3. VISUALIZATION
# ==========================================================================

def plot_bifurcation_diagram(df, mu_range=np.linspace(0.1, 6.0, 80)):
    """Generate the bifurcation diagram with population overlay."""
    print("Computing bifurcation curve...")
    amplitudes = [compute_amplitude(mu) for mu in mu_range]

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_facecolor("#0d1117")
    fig.patch.set_facecolor("#0d1117")

    # Bifurcation curve
    ax.plot(mu_range, amplitudes, color="#58a6ff", linewidth=2.5,
            label="Limit cycle amplitude", zorder=3)

    # Risk zones
    ax.axvspan(0, 1.5, color="#2ecc71", alpha=0.08, label="Low risk")
    ax.axvspan(1.5, 3.0, color="#f1c40f", alpha=0.08, label="Moderate risk")
    ax.axvspan(3.0, 3.5, color="#e67e22", alpha=0.08, label="High risk")
    ax.axvspan(3.5, 6.0, color="#e74c3c", alpha=0.08, label="Severe risk")

    # Relaxation oscillation threshold
    ax.axvline(x=3.5, color="#e74c3c", linestyle="--", alpha=0.6, linewidth=1)
    ax.text(3.55, max(amplitudes)*0.95, "Relaxation\noscillation\nthreshold",
            color="#e74c3c", fontsize=9, alpha=0.8)

    # Scatter population
    for occ_name, params in OCCUPATIONS.items():
        occ_data = df[df["occupation"] == occ_name]
        y_jitter = np.random.uniform(0.3, max(amplitudes)*0.85, len(occ_data))
        ax.scatter(occ_data["mu"], y_jitter, c=params["color"],
                  s=12, alpha=0.5, edgecolors="none", label=occ_name)

    ax.set_xlabel("μ (damping parameter)", fontsize=13, color="white")
    ax.set_ylabel("Amplitude", fontsize=13, color="white")
    ax.set_title("Dallas VdP Cardiac Bifurcation — Population Overlay",
                fontsize=15, color="white", fontweight="bold")
    ax.tick_params(colors="white")
    ax.legend(fontsize=8, loc="upper left", facecolor="#161b22",
             edgecolor="#30363d", labelcolor="white", ncol=2)

    fig.tight_layout()
    fig.savefig("outputs/fig_bifurcation.png", dpi=150, facecolor="#0d1117")
    plt.close()
    print("  Saved: outputs/fig_bifurcation.png")


def plot_violin(df):
    """Violin plot of μ distributions by occupation."""
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_facecolor("#0d1117")
    fig.patch.set_facecolor("#0d1117")

    occ_order = df.groupby("occupation")["mu"].median().sort_values().index
    colors = [OCCUPATIONS[o]["color"] for o in occ_order]

    parts = ax.violinplot(
        [df[df["occupation"] == o]["mu"].values for o in occ_order],
        positions=range(len(occ_order)), showmedians=True, showextrema=False
    )

    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.7)
    parts["cmedians"].set_color("white")

    ax.set_xticks(range(len(occ_order)))
    ax.set_xticklabels(occ_order, rotation=30, ha="right", fontsize=10, color="white")
    ax.set_ylabel("μ (damping parameter)", fontsize=12, color="white")
    ax.set_title("μ Distribution by Occupation (sorted by median)",
                fontsize=14, color="white", fontweight="bold")
    ax.tick_params(colors="white")

    # Risk zone lines
    for threshold, label, color in [(1.5, "Low→Mod", "#f1c40f"),
                                     (3.0, "Mod→High", "#e67e22"),
                                     (3.5, "High→Severe", "#e74c3c")]:
        ax.axhline(y=threshold, color=color, linestyle="--", alpha=0.5)
        ax.text(len(occ_order)-0.5, threshold+0.05, label, color=color, fontsize=8)

    fig.tight_layout()
    fig.savefig("outputs/fig_violin.png", dpi=150, facecolor="#0d1117")
    plt.close()
    print("  Saved: outputs/fig_violin.png")


def plot_phase_portraits():
    """Phase portraits for representative μ values."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.patch.set_facecolor("#0d1117")

    mu_vals = [0.5, 1.5, 3.0, 5.0]
    labels = ["μ=0.5\n(Near-harmonic)", "μ=1.5\n(Mild nonlinearity)",
              "μ=3.0\n(Strong nonlinearity)", "μ=5.0\n(Relaxation)"]
    colors = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"]

    for ax, mu, label, color in zip(axes, mu_vals, labels, colors):
        ax.set_facecolor("#0d1117")
        t, x, y = rk4_solve(mu, t_end=60, dt=0.005)
        n_discard = int(len(t) * 0.5)
        ax.plot(x[n_discard:], y[n_discard:], color=color, linewidth=0.5, alpha=0.9)
        ax.set_title(label, fontsize=10, color="white")
        ax.tick_params(colors="white", labelsize=7)
        ax.set_xlabel("x", color="white", fontsize=9)
        ax.set_ylabel("dx/dt", color="white", fontsize=9)

    fig.suptitle("Phase Portraits — Limit Cycle Shape vs. μ",
                fontsize=13, color="white", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig("outputs/fig_phase_portraits.png", dpi=150,
                facecolor="#0d1117", bbox_inches="tight")
    plt.close()
    print("  Saved: outputs/fig_phase_portraits.png")


def plot_waveforms():
    """Cardiac waveform comparison at different μ values."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    fig.patch.set_facecolor("#0d1117")

    configs = [
        (1.0, "μ=1.0 — Near-sinusoidal (healthy sinus rhythm)", "#2ecc71"),
        (3.0, "μ=3.0 — Moderate nonlinearity (borderline)", "#e67e22"),
        (5.0, "μ=5.0 — Relaxation oscillation (arrhythmic pattern)", "#e74c3c"),
    ]

    for ax, (mu, title, color) in zip(axes, configs):
        ax.set_facecolor("#0d1117")
        t, x, y = rk4_solve(mu, t_end=80, dt=0.005)
        n_start = int(len(t) * 0.6)
        t_plot = t[n_start:] - t[n_start]
        x_plot = x[n_start:]

        # Only show ~3 periods
        period = compute_period(mu)
        if not np.isnan(period):
            mask = t_plot <= 3.5 * period
            t_plot, x_plot = t_plot[mask], x_plot[mask]

        ax.plot(t_plot, x_plot, color=color, linewidth=1.5)
        ax.set_title(title, fontsize=11, color="white", loc="left")
        ax.tick_params(colors="white")
        ax.set_ylabel("x(t)", color="white")

    axes[-1].set_xlabel("Time", fontsize=11, color="white")
    fig.suptitle("Cardiac Waveform Analogy — VdP Oscillator Output",
                fontsize=14, color="white", fontweight="bold")
    fig.tight_layout()
    fig.savefig("outputs/fig_waveforms.png", dpi=150, facecolor="#0d1117")
    plt.close()
    print("  Saved: outputs/fig_waveforms.png")


# ==========================================================================
# 4. STATISTICAL ANALYSIS
# ==========================================================================

def run_statistics(df):
    """Kruskal-Wallis H-test and pairwise Mann-Whitney U tests."""
    from itertools import combinations

    print("\n" + "="*60)
    print("  STATISTICAL ANALYSIS")
    print("="*60)

    occ_names = list(OCCUPATIONS.keys())
    groups = [df[df["occupation"] == o]["mu"].values for o in occ_names]

    # Kruskal-Wallis
    H, p = stats.kruskal(*groups)
    print(f"\n  Kruskal-Wallis H-test:")
    print(f"    H = {H:.2f},  p = {p:.2e}")
    print(f"    {'Significant' if p < 0.05 else 'Not significant'} "
          f"occupational differences in μ")

    # Pairwise Mann-Whitney with Bonferroni
    n_pairs = len(list(combinations(occ_names, 2)))
    alpha_corrected = 0.05 / n_pairs
    print(f"\n  Pairwise Mann-Whitney U (Bonferroni α = {alpha_corrected:.4f}):")

    sig_pairs = []
    for a, b in combinations(occ_names, 2):
        u, p2 = stats.mannwhitneyu(
            df[df["occupation"] == a]["mu"],
            df[df["occupation"] == b]["mu"],
            alternative="two-sided"
        )
        if p2 < alpha_corrected:
            sig_pairs.append((a, b, p2))

    print(f"    {len(sig_pairs)}/{n_pairs} pairs significant after correction\n")
    for a, b, pval in sorted(sig_pairs, key=lambda x: x[2]):
        print(f"    {a:<28} vs {b:<28}  p={pval:.2e}")

    return H, p, sig_pairs


def print_summary_table(df):
    """Print occupational risk summary."""
    print("\n" + "="*60)
    print("  OCCUPATIONAL RISK SUMMARY")
    print("="*60)
    print(f"\n  {'Occupation':<28} {'Median μ':>9} {'% High+Severe':>14} {'n':>5}")
    print("  " + "-"*58)

    for occ in df.groupby("occupation")["mu"].median().sort_values().index:
        occ_data = df[df["occupation"] == occ]
        med = occ_data["mu"].median()
        pct_high = ((occ_data["risk"].isin(["High", "Severe"])).mean() * 100)
        n = len(occ_data)
        print(f"  {occ:<28} {med:>9.2f} {pct_high:>13.1f}% {n:>5}")


# ==========================================================================
# 5. MAIN
# ==========================================================================

def main():
    import os
    os.makedirs("outputs", exist_ok=True)

    print("="*60)
    print("  VAN DER POL OSCILLATOR")
    print("  Dallas Occupational Cardiac Risk Bifurcation Study")
    print("="*60)

    # Generate population
    print("\nGenerating synthetic Dallas population...")
    df = generate_population()
    print(f"  Population: {len(df)} individuals across {df['occupation'].nunique()} groups")
    df.to_csv("outputs/population_data.csv", index=False)
    print("  Saved: outputs/population_data.csv")

    # Summary
    print_summary_table(df)

    # Generate figures
    print("\nGenerating visualizations...")
    plot_violin(df)
    plot_bifurcation_diagram(df)
    plot_phase_portraits()
    plot_waveforms()

    # Statistical analysis
    run_statistics(df)

    print("\n" + "="*60)
    print("  All outputs saved to outputs/")
    print("="*60)


if __name__ == "__main__":
    main()
