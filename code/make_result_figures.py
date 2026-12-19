"""Draws the data figures of the revised IJIES manuscript (Figs. 3, 5, 6, 7, 8) from the result files.

Usage:
    python make_result_figures.py RESULTS_DIR SELECTION_DIR
RESULTS_DIR holds final5_test_raw.csv and controls5_test_raw.csv;
SELECTION_DIR holds the selection_<algo>_seed<k>.json files of the trained models.
Figures are written next to this script, in figures/.
"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "figures"; OUT.mkdir(exist_ok=True)
RES, SEL = Path(sys.argv[1]), Path(sys.argv[2])
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
N = {'Variant A: AW reward + DQN settings (proposed)': 'DQN-AR', 'DQN': 'DQN-Def', 'DQN, weights 0.5/0.5/1': 'DQN-Bal',
     'DQN, weights 0.9/0.1/1': 'DQN (0.9, 0.1, 1)', 'DQN, weights 0.7/0.3/3': 'DQN (0.7, 0.3, 3)', 'DQN, coarse state': 'DQN, coarse state',
     'AW-DQN [24]': 'AW-DQN', 'DQN, gamma = 0': 'DQN, γ = 0', 'PPO (tuned)': 'PPO', 'Q-learning (tabular)': 'Q-learning',
     'Backlog-aware greedy': 'Backlog-aware', 'Deadline-feasible min-energy': 'Deadline-feasible', 'Greedy cost': 'Greedy cost',
     'Greedy EFT': 'Greedy EFT', 'Genetic Algorithm (static mapping)': 'GA', 'Static type rule': 'Static type rule'}
d = pd.concat([pd.read_csv(RES / "final5_test_raw.csv"), pd.read_csv(RES / "controls5_test_raw.csv")], ignore_index=True)
d["m"] = d.policy.map(N)
m = d[d.scenario == "main"]
COL = {'DQN-AR': '#C2571A', 'DQN-Bal': '#1F5FA8', 'DQN-Def': '#6B6B6B', 'AW-DQN': '#4E7F27', 'PPO': '#7E5BAE',
       'Backlog-aware': '#C9A227', 'Deadline-feasible': '#2A8C8C', 'Greedy cost': '#A33A5E'}
MK = {'DQN-AR': '^', 'DQN-Bal': 's', 'DQN-Def': 'o', 'AW-DQN': 'D', 'PPO': 'v', 'Backlog-aware': 'P', 'Deadline-feasible': 'X', 'Greedy cost': '*'}

# Fig. 3: validation cost during training
H = {}
for fn in glob.glob(str(SEL / "selection_*_seed*.json")):
    j = json.load(open(fn)); H.setdefault(j["algo"], []).append(([h["step"] for h in j["history"]], [h["validation_cost"] for h in j["history"]]))
lab = {'dqn': 'DQN-Def', 'dqn_w55': 'DQN-Bal', 'v_a': 'DQN-AR', 'awdqn': 'AW-DQN', 'ppo_tuned': 'PPO'}
fig, ax = plt.subplots(figsize=(3.5, 2.7)); top = 0
for k in ['ppo_tuned', 'dqn', 'awdqn', 'v_a', 'dqn_w55']:
    S = np.array(H[k][0][0]) / 1000; V = np.array([v for _, v in H[k]]); top = max(top, V.max())
    for v in V: ax.plot(S, v, color=COL[lab[k]], lw=0.4, alpha=0.22)
    ax.plot(S, V.mean(0), color=COL[lab[k]], lw=1.4, marker=MK[lab[k]], ms=3.2, label=lab[k])
ax.set_yscale("log"); ax.set_ylim(90, top * 1.08); ax.set_yticks([100, 200, 500, 1000]); ax.set_yticklabels(["100", "200", "500", "1k"]); ax.minorticks_off()
ax.set_xlim(12, 208); ax.set_xlabel("Training steps (thousands)"); ax.set_ylabel("Validation cost (log scale)")
ax.legend(loc="upper right", ncol=2); ax.set_title("Validation cost during training")
fig.savefig(OUT / "fig3_validation_cost.png"); plt.close(fig)

# Fig. 5: main metrics
meths = list(COL); loads = ["Light", "Medium", "Heavy"]
mets = [("sla_violation_pct", "SLA violation (%)", "Deadline misses"), ("latency_ms", "Mean latency (ms)", "Mean latency"),
        ("edge_energy_j_per_task", "Edge energy (J per task)", "Edge energy")]
S = m[m.m.isin(meths)].groupby(["load", "m", "model"])[[k for k, _, _ in mets]].mean().groupby(["load", "m"]).agg(["mean", "std"])
fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.0)); off = np.linspace(-0.33, 0.33, len(meths))
for a, (k, yl, tt), L in zip(axs, mets, "abc"):
    for i, p in enumerate(meths):
        mu = [S.loc[(l, p), (k, "mean")] for l in loads]; sd = [np.nan_to_num(S.loc[(l, p), (k, "std")]) for l in loads]
        a.errorbar(np.arange(3) + off[i], mu, yerr=sd, fmt=MK[p], color=COL[p], ms=4, lw=0.8, capsize=1.5, label=p)
    a.set_xticks(range(3)); a.set_xticklabels(["Light\n8/s", "Medium\n14/s", "Heavy\n20/s"]); a.set_ylabel(yl); a.set_title(tt)
    a.text(-0.18, 1.02, L, transform=a.transAxes, weight="bold", fontsize=10)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.11, 1, 1)); fig.savefig(OUT / "fig5_main_metrics.png"); plt.close(fig)

# Fig. 6: placement shares
pm = ['DQN-AR', 'DQN-Bal', 'DQN-Def', 'AW-DQN', 'Backlog-aware', 'Deadline-feasible']
nodes = [('share_Pi4_Master', 'Master edge'), ('share_Pi4_Peer', 'Peer edge'), ('share_Laptop_Fog', 'Fog'), ('share_Cloud_Server', 'Cloud')]
sh = m[m.m.isin(pm)].groupby(["load", "m"])[[k for k, _ in nodes]].mean() * 100
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
for a, ld in zip(axs, loads):
    left = np.zeros(len(pm))
    for (k, lb), cc, hh in zip(nodes, ['#1F4E79', '#6FA0CF', '#D9A441', '#8C8C8C'], ['', '///', '', '..']):
        v = sh.loc[ld].loc[pm, k].values; a.barh(range(len(pm)), v, left=left, color=cc, edgecolor="white", lw=0.4, label=lb); left += v
    a.set_xlim(0, 100); a.set_xticks([0, 50, 100]); a.set_title(f"{ld} load"); a.set_xlabel("Share of tasks (%)")
    a.set_yticks(range(len(pm))); a.set_yticklabels(pm); a.invert_yaxis()
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.02))
fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.subplots_adjust(wspace=0.16); fig.savefig(OUT / "fig6_placement.png"); plt.close(fig)

# Fig. 7: reward and observation controls
cm = ['DQN-Def', 'DQN-Bal', 'DQN (0.9, 0.1, 1)', 'DQN (0.7, 0.3, 3)', 'DQN-AR', 'DQN, coarse state']
xl = ['Default\n0.7/0.3/1', 'Balanced\n0.5/0.5/1', 'Latency\n0.9/0.1/1', 'Penalty\n0.7/0.3/3', 'Adaptive\n(AR)', 'Coarse\nstate']
cc = {'DQN-Def': '#6B6B6B', 'DQN-Bal': '#1F5FA8', 'DQN-AR': '#C2571A'}
pc = m[m.m.isin(cm)].groupby(["load", "m", "model"])[["sla_violation_pct", "edge_energy_j_per_task"]].mean()
rng = np.random.default_rng(0)
fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True)
for j, ld in enumerate(["Medium", "Heavy"]):
    for i, (k, yl) in enumerate([("sla_violation_pct", "SLA violation (%)"), ("edge_energy_j_per_task", "Edge energy (J per task)")]):
        a = axs[i, j]
        for x, p in enumerate(cm):
            v = pc.loc[ld].loc[p][k].values
            a.scatter(x + rng.uniform(-0.12, 0.12, len(v)), v, s=10, color=cc.get(p, '#9A9A9A'), alpha=0.8, lw=0)
            a.plot([x - 0.2, x + 0.2], [np.median(v)] * 2, color="black", lw=1.6)
        a.set_xticks(range(len(cm))); a.set_xticklabels(xl)
        if j == 0: a.set_ylabel(yl)
        if i == 0: a.set_title(f"{ld} load")
fig.tight_layout(); fig.savefig(OUT / "fig7_reward_controls.png"); plt.close(fig)

# Fig. 8: dynamic scenarios
mm = ['DQN-AR', 'DQN-Bal', 'AW-DQN', 'DQN-Def', 'PPO', 'Backlog-aware', 'Deadline-feasible', 'Greedy cost']
ht = {'DQN-Bal': '///', 'DQN-Def': '\\\\\\', 'Backlog-aware': '..', 'Greedy cost': 'xx'}
sc = [('dyn_baseline', 'No disturbance'), ('dyn_wan', 'WAN degradation'), ('dyn_fog', 'Fog CPU contention'), ('dyn_bursty', 'Bursty arrivals')]
dd = d[(d.load == "Medium") & d.scenario.isin([s for s, _ in sc]) & d.m.isin(mm)]
W = dd.groupby(["scenario", "m"]).window_sla_pct.mean(); E = dd.groupby(["scenario", "m"]).sla_violation_pct.mean()
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True); wd = 0.1; off = (np.arange(len(mm)) - (len(mm) - 1) / 2) * wd
for a, (Sx, tt) in zip(axs, [(E, "Whole episode"), (W, "Tasks 100–199 (disturbance window)")]):
    for i, p in enumerate(mm):
        a.bar(np.arange(4) + off[i], [Sx.loc[(s, p)] for s, _ in sc], wd, color=COL[p], edgecolor="white", lw=0.3, label=p)
    a.set_xticks(range(4)); a.set_xticklabels(["No\ndisturbance", "WAN\ndegradation", "Fog CPU\ncontention", "Bursty\narrivals"]); a.set_title(tt)
axs[0].set_ylabel("SLA violation (%)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=8, bbox_to_anchor=(0.5, 0.0), handlelength=1.0, handletextpad=0.4, columnspacing=0.9)
fig.tight_layout(); fig.savefig(OUT / "fig8_dynamic.png"); plt.close(fig)
print("figures written to", OUT)
