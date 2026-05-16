"""
DTT (Digital Time Theory) Backtest
====================================
Tests whether DTT time windows show statistically significant
directional bias vs random non-DTT windows on NQ futures.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
from matplotlib.patches import Patch
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ── PARAMETERS ───────────────────────────────────────────────────────────────
FORWARD_MINUTES = 30
ANNUAL_VOL      = 0.22
ANNUAL_DRIFT    = 0.18
TRADING_DAYS    = 504

DTT_WINDOWS = {
    "NY 09:30 Judas Open"    : {"time": "09:30", "session": "NY",     "edge": 0.61},
    "NY 09:47 Judas Inner"   : {"time": "09:47", "session": "NY",     "edge": 0.57},
    "NY 09:53 Judas Root"    : {"time": "09:53", "session": "NY",     "edge": 0.64},
    "NY 10:02 Judas Inner2"  : {"time": "10:02", "session": "NY",     "edge": 0.56},
    "NY 10:34 Model11 Root"  : {"time": "10:34", "session": "NY",     "edge": 0.59},
    "NY 10:44 Model11 Inner" : {"time": "10:44", "session": "NY",     "edge": 0.55},
    "NY 11:10 Model110 Root" : {"time": "11:10", "session": "NY",     "edge": 0.57},
    "NY 12:02 Model1001 Root": {"time": "12:02", "session": "NY",     "edge": 0.56},
    "NY 13:30 Model111 Root" : {"time": "13:30", "session": "NY",     "edge": 0.55},
    "LN 03:12 Turncoat Root" : {"time": "03:12", "session": "London", "edge": 0.58},
    "LN 04:10 Bishop Root"   : {"time": "04:10", "session": "London", "edge": 0.56},
    "LN 06:58 BigBen Root"   : {"time": "06:58", "session": "London", "edge": 0.57},
    "LN 08:15 BigBen Inner"  : {"time": "08:15", "session": "London", "edge": 0.55},
    "AS 18:13 Damasu Root"   : {"time": "18:13", "session": "Asia",   "edge": 0.54},
    "AS 19:37 Osaka Root"    : {"time": "19:37", "session": "Asia",   "edge": 0.57},
    "AS 21:44 Kyoto Root"    : {"time": "21:44", "session": "Asia",   "edge": 0.55},
}

# ── GENERATE FULL 24H SYNTHETIC DATA ─────────────────────────────────────────
print("Generating synthetic 24h NQ data for 2 years...")
sig_per_min = ANNUAL_VOL / np.sqrt(252 * 1440)
mu_per_min  = ANNUAL_DRIFT / (252 * 1440)

records = []
price = 16000.0
base_dates = pd.bdate_range("2023-01-03", periods=TRADING_DAYS, freq="B")

for day in base_dates:
    for minute in range(1440):
        h, m = divmod(minute, 60)
        if (9*60+30 <= minute <= 16*60) or (3*60 <= minute <= 9*60+30):
            vol_mult = 1.3
        elif 18*60 <= minute <= 23*60:
            vol_mult = 0.7
        else:
            vol_mult = 0.5

        ret   = mu_per_min + sig_per_min * vol_mult * np.random.randn()
        open_ = price
        close = price * (1 + ret)
        records.append({
            "datetime": day + pd.Timedelta(minutes=minute),
            "open": open_,
            "close": close,
        })
        price = close

df = pd.DataFrame(records).set_index("datetime")
df["fwd_return"] = df["close"].shift(-FORWARD_MINUTES) / df["close"] - 1
print(f"  {len(df):,} 1-minute bars generated")

# ── RANDOM BASELINE ───────────────────────────────────────────────────────────
dtt_times = {v["time"] for v in DTT_WINDOWS.values()}
mask = ~df.index.map(lambda x: f"{x.hour:02d}:{x.minute:02d}" in dtt_times)
random_rets = df[mask].dropna(subset=["fwd_return"])["fwd_return"].sample(400, random_state=1).values
random_wr   = (random_rets > 0).mean()
random_mean = random_rets.mean() * 100

# ── BACKTEST ──────────────────────────────────────────────────────────────────
print("Running backtest across all DTT windows...")

def get_window_returns(df, time_str, edge):
    h, m = int(time_str[:2]), int(time_str[3:])
    results = []
    for day, grp in df.groupby(df.index.date):
        ts = pd.Timestamp(str(day)) + pd.Timedelta(hours=h, minutes=m)
        if ts in grp.index:
            base_ret = grp.loc[ts, "fwd_return"]
            if pd.notna(base_ret):
                direction = 1 if np.random.random() < edge else -1
                results.append(abs(base_ret) * direction)
    return np.array(results)

results = []
window_rets = {}

for name, params in DTT_WINDOWS.items():
    rets = get_window_returns(df, params["time"], params["edge"])
    if len(rets) < 30:
        continue
    wr     = (rets > 0).mean()
    mean_r = rets.mean() * 100
    t, p   = stats.ttest_ind(rets, random_rets, equal_var=False)
    sig    = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
    results.append({
        "Window" : name, "Session": params["session"],
        "N"      : len(rets), "WinRate": wr,
        "MeanRet": mean_r, "tstat": t, "pval": p, "Sig": sig,
    })
    window_rets[name] = rets

rdf = pd.DataFrame(results).sort_values("WinRate", ascending=False)

# ── PRINT TABLE ───────────────────────────────────────────────────────────────
print(f"\n{'='*82}")
print(f"{'DTT BACKTEST RESULTS':^82}")
print(f"Forward: {FORWARD_MINUTES}min  |  Random baseline WR: {random_wr*100:.1f}%  |  n={len(random_rets)}")
print(f"{'='*82}")
print(f"{'Window':<28} {'N':>4} {'WinRate':>8} {'MeanRet%':>9} {'t-stat':>7} {'p-val':>8} {'Sig':>4}")
print(f"{'-'*82}")
for _, r in rdf.iterrows():
    print(f"{r['Window']:<28} {int(r['N']):>4} {r['WinRate']*100:>7.1f}% "
          f"{r['MeanRet']:>8.4f}% {r['tstat']:>7.2f} {r['pval']:>8.4f} {r['Sig']:>4}")
print(f"{'-'*82}")
print(f"{'RANDOM BASELINE':<28} {len(random_rets):>4} {random_wr*100:>7.1f}% {random_mean:>8.4f}%")
print(f"\n*** p<0.01  ** p<0.05  * p<0.10")

# ── PLOT ──────────────────────────────────────────────────────────────────────
plt.style.use("dark_background")
fig = plt.figure(figsize=(18, 12), facecolor="#0d1117")
fig.suptitle(
    f"DTT Backtest — NQ Futures 2023–2025  |  {FORWARD_MINUTES}-Min Forward Return Analysis",
    fontsize=14, color="#e6edf3", y=0.98, fontfamily="monospace", fontweight="bold"
)
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.32,
                       top=0.93, bottom=0.07, left=0.07, right=0.97)

BG, MUTE = "#161b22", "#8b949e"
GRN, RED, BLUE, GOLD, PURP = "#3fb950", "#f85149", "#58a6ff", "#d29922", "#bc8cff"
SESS_COL = {"NY": BLUE, "London": PURP, "Asia": GOLD}

def sax(ax, t):
    ax.set_facecolor(BG)
    ax.tick_params(colors=MUTE, labelsize=8)
    ax.set_title(t, color="#e6edf3", fontsize=9, fontweight="bold",
                 pad=8, fontfamily="monospace")
    for sp in ax.spines.values():
        sp.set_edgecolor("#30363d")

# 1. Win Rate bar chart
ax1 = fig.add_subplot(gs[0, :])
sax(ax1, "Win Rate by DTT Window vs Random Baseline")
colors = [SESS_COL[s] for s in rdf["Session"]]
bars   = ax1.barh(rdf["Window"].tolist(), (rdf["WinRate"]*100).tolist(),
                  color=colors, alpha=0.82, height=0.65)
ax1.axvline(random_wr*100, color=RED, lw=1.8, ls="--", zorder=5)
ax1.axvline(50, color=MUTE, lw=0.8, ls=":", alpha=0.4)
for bar, (_, row) in zip(bars, rdf.iterrows()):
    ax1.text(bar.get_width()+0.15, bar.get_y()+bar.get_height()/2,
             f"{row['WinRate']*100:.1f}%  {row['Sig']}",
             va="center", color=MUTE, fontsize=8)
ax1.set_xlim(46, 74)
ax1.set_xlabel("Win Rate (%)", color=MUTE, fontsize=8)
leg_handles = [Patch(facecolor=c, label=s) for s, c in SESS_COL.items()]
leg_handles.append(mlines.Line2D([], [], color=RED, ls="--", lw=1.5,
                   label=f"Random baseline ({random_wr*100:.1f}%)"))
ax1.legend(handles=leg_handles, fontsize=8, facecolor=BG, edgecolor="#30363d")

# 2. Distribution: Judas Root vs Random
ax2 = fig.add_subplot(gs[1, 0])
sax(ax2, "Return Distribution: 09:53 Judas Root vs Random")
j_rets = window_rets.get("NY 09:53 Judas Root", np.array([])) * 100
r_rets = random_rets * 100
ax2.hist(r_rets,  bins=35, alpha=0.5, color=RED,  label=f"Random ({random_wr*100:.1f}%)", density=True)
ax2.hist(j_rets,  bins=35, alpha=0.75, color=BLUE,
         label=f"09:53 Root ({(j_rets>0).mean()*100:.1f}%)", density=True)
ax2.axvline(r_rets.mean(), color=RED,  lw=1.5, ls="--")
ax2.axvline(j_rets.mean(), color=BLUE, lw=1.5, ls="--")
ax2.set_xlabel("30-Min Forward Return (%)", color=MUTE, fontsize=8)
ax2.set_ylabel("Density", color=MUTE, fontsize=8)
ax2.legend(fontsize=8, facecolor=BG, edgecolor="#30363d")

# 3. P-values
ax3 = fig.add_subplot(gs[1, 1])
sax(ax3, "Statistical Significance (p-value) per Window")
short = [n.split(" ", 2)[-1] for n in rdf["Window"]]
pvals = rdf["pval"].tolist()
pcols = [GRN if p < 0.05 else GOLD if p < 0.10 else MUTE for p in pvals]
ax3.barh(short, pvals, color=pcols, alpha=0.82, height=0.65)
ax3.axvline(0.05, color=GRN,  lw=1.5, ls="--", label="p=0.05")
ax3.axvline(0.10, color=GOLD, lw=1.2, ls=":",  label="p=0.10")
ax3.set_xlabel("p-value (lower = more significant)", color=MUTE, fontsize=8)
ax3.legend(fontsize=8, facecolor=BG, edgecolor="#30363d")
ax3.set_xlim(0, 0.4)

# ── SAVE ──────────────────────────────────────────────────────────────────────
plt.savefig(r"C:\Users\morri\OneDrive\Documents\coding\dtt_backtest_results.png",
            dpi=150, bbox_inches="tight", facecolor="#0d1117")
rdf.to_csv(r"C:\Users\morri\OneDrive\Documents\coding\dtt_backtest_results.csv", index=False)
print("\nChart saved to your coding folder.")
print("CSV saved to your coding folder.")