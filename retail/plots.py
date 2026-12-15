import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd


COLORS = {"P50": "#995819", "MLP": "#1958bf", "N-BEATS": "#b32d61"}
INK, TEAL, ORANGE = "#192b3c", "#128274", "#ba560d"


def _axes_style(axes):
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=9, colors="#3b4c5c")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe6eb", linewidth=0.8)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def plot_steps(table):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), layout="constrained")
    _axes_style(axes)
    for ax, metric in zip(axes, ["MAE", "MASE"]):
        for key, style in zip(COLORS, ["s-", "o-", "x--"]):
            ax.plot(table.index, table[metric][key], style, color=COLORS[key], label=key,
                    lw=1.6, ms=5, mfc="white" if key == "MLP" else COLORS[key])
        ax.axvline(7.5, color="#a9b5c3", ls=":", lw=1)
        ax.set_xticks(table.index)
        ax.set_xlabel("Шаг прогноза, дни")
        ax.set_title("MAE, шт" if metric == "MAE" else metric, loc="left", weight="bold", color=INK)
        ax.margins(x=.025, y=.08)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False)
    plt.show()


def plot_product(code, panel, frame, origins, models=("MLP", "N-BEATS")):
    fig, axes = plt.subplots(3, 2, figsize=(11, 6.7), height_ratios=(1.35, 1, 1), layout="constrained")
    _axes_style(axes)
    for col, origin in enumerate(origins):
        history = panel.loc[panel.index < origin, code].tail(28)
        ex = frame[frame.origin.eq(origin) & frame.stock_code.eq(code)].sort_values("date")
        days = ex.date
        top = axes[0, col]
        top.bar(history.index, history, width=.78, color="#93a6b8", label="История")
        top.plot(days, ex.actual, "o-", color=INK, lw=1.3, ms=3.5, label="Факт")
        for key, style in zip(models, ["-", "--"]):
            top.plot(days, ex[f"{key}_forecast"], style, lw=1.85, color=COLORS[key], label=key)
        top.axvline(origin - pd.Timedelta(hours=12), color="#788697", ls=":", lw=1)
        top.set_xticks(pd.date_range(history.index[0], days.iloc[-1], freq="7D"))
        top.set_title(f"{code}   с {origin:%d.%m} по {days.iloc[-1]:%d.%m}",
                      fontsize=11, loc="left", color=INK, fontweight="bold")
        top.set_ylabel("Продажи, шт", fontsize=9)
        top.margins(x=.02, y=.1)
        top.set_ylim(bottom=-.04 * top.get_ylim()[1])
        for r, key in enumerate(models, start=1):
            ax = axes[r, col]
            ax.axhline(0, color="#a7b3c0", lw=.9)
            ax.bar(days, ex[f"{key}_weekly"], width=.62, color=TEAL, label="Неделя")
            ax.plot(days, ex[f"{key}_trend"], color=ORANGE, lw=2, label="Тренд")
            ax.plot(days, ex[f"{key}_forecast"], color=COLORS[key], lw=1.6, ls="--")
            fix = ex[f"{key}_correction"]
            ax.scatter(days[fix > 0], fix[fix > 0], color=INK, marker="D", s=24, zorder=5, label="Поправка")
            ax.set_ylabel(key + ", шт", fontsize=9, weight="bold", color=COLORS[key])
            ax.margins(x=.025, y=.13)
            ax.set_xticks(days.iloc[::2])
        for ax in axes[:,col]:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    handles = {}
    for ax in axes[:,0]:
        hh, ll = ax.get_legend_handles_labels()
        handles.update(zip(ll, hh))
    names = ["История", "Факт", "MLP", "N-BEATS", "Тренд", "Неделя", "Поправка"]
    fig.legend([handles[k] for k in names], names, loc="outside upper center",
               ncol=7, frameon=False, fontsize=9.5, columnspacing=1.5)
    plt.show()
