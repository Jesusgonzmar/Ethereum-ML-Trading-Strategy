"""Run the whole analysis and write outputs, figures and LaTeX fragments.

    python -m ethml.run_all            # full run (about 1-2 minutes)
    python -m ethml.run_all --fast     # fewer robustness seeds (CI, quick checks)
    python -m ethml.run_all --refresh  # re-download prices from Yahoo Finance first
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from . import __version__  # noqa: E402
from . import config as C  # noqa: E402
from .backtest import buy_and_hold, max_drawdown, run_backtest, sharpe_ratio  # noqa: E402
from .data import load_prices  # noqa: E402
from .features import add_returns, annualised_stats, build_dataset, chronological_split, ema_crossover_signals  # noqa: E402
from .models import evaluate, majority_accuracy, make_mlp, make_rf  # noqa: E402

BLUE, RED, GREEN, GREY = "#1f5fa8", "#c0392b", "#1e7a46", "#6b7280"


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "axes.grid": True, "grid.alpha": 0.25,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    })


def savefig(fig, name: str) -> None:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:  # compact date labels on time axes
        if ax.xaxis.get_major_formatter().__class__.__name__ == "AutoDateFormatter":
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / f"{name}.png")
    plt.close(fig)


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}\\%"


def trade_stats(trades) -> dict:
    n = len(trades)
    wins = sum(t.outcome == "TP" for t in trades)
    return {"trades": n, "wins": wins, "win_rate": wins / n if n else float("nan")}


def metrics_row(name: str, equity, trades=None) -> dict:
    s = sharpe_ratio(equity)
    row = {"strategy": name, "final_equity": float(equity[-1]), "ann_return": s["return"],
           "ann_volatility": s["volatility"], "sharpe": s["sharpe"], "max_drawdown": max_drawdown(equity)}
    if trades is not None:
        row.update(trade_stats(trades))
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fast", action="store_true", help="use only 30 robustness seeds / 300 random signals")
    ap.add_argument("--refresh", action="store_true", help="download the prices again from Yahoo Finance")
    args = ap.parse_args()
    n_seeds = 30 if args.fast else C.ROBUSTNESS_SEEDS
    n_random = 300 if args.fast else C.RANDOM_SIGNAL_DRAWS
    style()
    for d in (C.OUT_DIR, C.FIG_DIR, C.TAB_DIR):
        d.mkdir(parents=True, exist_ok=True)

    eth = add_returns(load_prices("eth_usd", C.ETH_TICKER, args.refresh))
    sp = load_prices("gspc", C.SP_TICKER, args.refresh)
    N: dict[str, str] = {}  # LaTeX macros

    # ------------------------------------------------------------------ descriptive
    full_mean, full_vol = annualised_stats(eth["Log Returns"])
    ds = build_dataset(eth)
    train, test = chronological_split(ds)
    win = eth.loc[test.index[0]:test.index[-1]]
    win_mean, win_vol = annualised_stats(win["Log Returns"])
    desc = pd.DataFrame([
        {"sample": "Full sample", "start": eth.index[1].date(), "end": eth.index[-1].date(),
         "n_returns": int(eth["Log Returns"].count()), "ann_mean_log_return": full_mean, "ann_volatility": full_vol},
        {"sample": "Test window", "start": win.index[0].date(), "end": win.index[-1].date(),
         "n_returns": int(win["Log Returns"].count()), "ann_mean_log_return": win_mean, "ann_volatility": win_vol},
    ])
    desc.to_csv(C.OUT_DIR / "descriptive_stats.csv", index=False)
    N.update(nObs=len(eth), nRet=int(eth["Log Returns"].count()), nDS=len(ds), nTrain=len(train), nTest=len(test),
             fullMean=f"{full_mean:.3f}", fullVol=f"{full_vol:.3f}", winMean=f"{win_mean:.3f}", winVol=f"{win_vol:.3f}",
             ethFirst=f"{eth['Close'].iloc[0]:.2f}", ethLast=f"{eth['Close'].iloc[-1]:,.2f}".replace(",", "{,}"),
             ethMult=f"{eth['Close'].iloc[-1] / eth['Close'].iloc[0]:.1f}")
    for k, v in (("Start", ds.index[0]), ("End", ds.index[-1]), ("TestStart", test.index[0])):
        N["ds" + k] = v.strftime("%-d %B %Y")

    # ---------------------------------------------------------------------- figures 1-5
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(eth["Close"], color=BLUE, lw=1.4, label="ETH-USD")
    ax.set(title="Ethereum daily closing price", xlabel="Date", ylabel="Close (USD)")
    ax.legend()
    savefig(fig, "fig01_close")

    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(eth["Log Returns"], color=BLUE, lw=0.9)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set(title="Daily logarithmic returns of ETH", xlabel="Date", ylabel="Log return")
    savefig(fig, "fig02_log_returns")

    try:
        import mplfinance as mpf

        fig, _ = mpf.plot(eth.iloc[-63:], type="candle", volume=True, style="yahoo",
                          title="Ethereum (ETH-USD), last 63 days", figratio=(18, 8), returnfig=True,
                          ylabel="Price (USD)", ylabel_lower="Volume")
        fig.savefig(C.FIG_DIR / "fig03_candles.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    except ImportError:  # candlestick chart is optional
        pass
    style()  # mplfinance changes the global matplotlib style

    eth_n = 100 * eth["Close"] / eth["Close"].iloc[0]
    sp_n = 100 * sp["Close"] / sp["Close"].iloc[0]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(eth_n, color=BLUE, label="ETH-USD")
    ax.plot(sp_n, color=RED, label="S&P 500")
    ax.set(title="Growth of 100 invested at the start (base 100)", xlabel="Date", ylabel="Value")
    ax.legend()
    savefig(fig, "fig04_eth_vs_sp500")

    cross = ema_crossover_signals(eth["Close"])
    n_buy, n_sell = int((cross == 1).sum()), int((cross == -1).sum())
    N.update(nBuy=n_buy, nSell=n_sell)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(eth["Close"], color=BLUE, alpha=0.7, label="Close")
    ax.scatter(eth.index[cross == 1], eth["Close"][cross == 1], marker="^", color=GREEN, s=40, label="Buy", zorder=3)
    ax.scatter(eth.index[cross == -1], eth["Close"][cross == -1], marker="v", color=RED, s=40, label="Sell", zorder=3)
    ax.set(title="EMA(5)/EMA(20) crossover signals", xlabel="Date", ylabel="Close (USD)")
    ax.legend()
    savefig(fig, "fig05_ema_signals")

    # ------------------------------------------------------------------ classifiers
    Xtr, ytr, Xte, yte = train[C.FEATURES], train["Target"], test[C.FEATURES], test["Target"]
    rf = make_rf(C.RF_SEED).fit(Xtr, ytr)
    mlp = make_mlp(C.MLP_SEED).fit(Xtr, ytr)
    res = {"Random forest": evaluate(rf, Xte, yte), "Neural network (MLP)": evaluate(mlp, Xte, yte)}
    maj = majority_accuracy(yte)
    up_share = float((yte == 1).mean())
    N.update(majAcc=pct(maj), upShare=pct(up_share), nDown=int((yte == -1).sum()), nUp=int((yte == 1).sum()))
    rows = []
    for name, r in res.items():
        (tn, fp), (fn, tp) = r["confusion"]
        rows.append({"model": name, "accuracy": r["accuracy"], "auc": r["auc"], "majority_baseline": maj,
                     "true_down_pred_down": int(tn), "true_down_pred_up": int(fp),
                     "true_up_pred_down": int(fn), "true_up_pred_up": int(tp),
                     "share_predicted_up": float((r["pred"] == 1).mean())})
    pd.DataFrame(rows).to_csv(C.OUT_DIR / "classification_results.csv", index=False)
    for key, (name, r) in zip(("RF", "MLP"), res.items()):
        (tn, fp), (fn, tp) = r["confusion"]
        N.update({f"{key}Acc": pct(r["accuracy"]), f"{key}AUC": f"{r['auc']:.3f}", f"{key}TN": int(tn),
                  f"{key}FP": int(fp), f"{key}FN": int(fn), f"{key}TP": int(tp),
                  f"{key}Up": pct(float((r["pred"] == 1).mean()), 0)})

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for ax, (name, r) in zip(axes, res.items()):
        cm = r["confusion"]
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], ["Down", "Up"])
        ax.set_yticks([0, 1], ["Down", "Up"])
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] > 0.6 * cm.max() else "black")
        ax.set(title=f"{name}\naccuracy {pct(r['accuracy']).replace(chr(92), '')}", xlabel="Predicted", ylabel="Actual")
    savefig(fig, "fig06_confusion")

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    for (name, r), col, m in zip(res.items(), (GREEN, BLUE), (rf, mlp)):
        fpr, tpr, _ = roc_curve(yte, m.predict_proba(Xte)[:, 1])
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{name} (AUC = {r['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1, label="Chance")
    ax.set(title="ROC curves on the test sample", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(loc="lower right")
    savefig(fig, "fig07_roc")

    # --------------------------------------------------------------------- backtest
    rf_pred = res["Random forest"]["pred"]
    close = test["Close"].to_numpy()
    eq, trades = run_backtest(close, rf_pred)
    s = sharpe_ratio(eq)
    ts = trade_stats(trades)
    N.update(stratFinal=f"{eq[-1]:.1f}", stratRet=f"{s['return']:.3f}", stratVol=f"{s['volatility']:.3f}",
             stratSharpe=f"{s['sharpe']:.3f}", stratDD=pct(abs(max_drawdown(eq))), nTrades=ts["trades"],
             nWins=ts["wins"], nLosses=ts["trades"] - ts["wins"], winRate=pct(ts["win_rate"]),
             testFirst=test.index[0].strftime("%-d %B"), testLast=test.index[-1].strftime("%-d %B %Y"))
    # trade log
    pd.DataFrame([{"entry_date": test.index[t.entry].date(), "exit_date": test.index[t.exit].date(),
                   "side": "long" if t.side == 1 else "short", "outcome": t.outcome} for t in trades]
                 ).to_csv(C.OUT_DIR / "trades_random_forest.csv", index=False)
    pd.DataFrame({"date": test.index, "equity": eq, "close": close, "signal": rf_pred}
                 ).to_csv(C.OUT_DIR / "equity_random_forest.csv", index=False)

    # S&P 500: (a) the window used in the original notebook, (b) aligned with the strategy window
    sp_orig = sp["Close"].loc["2021-06-30":"2021-08-31"]
    sp_orig_eq = 100 * sp_orig / sp_orig.iloc[0]
    sp_al = sp["Close"].loc[test.index[0]:test.index[-1]]
    sp_al_eq = 100 * sp_al / sp_al.iloc[0]
    bh = buy_and_hold(close)

    # naive signals
    y_all = ds["Target"].to_numpy()
    prev_day = y_all[-len(test) - 1:-1]  # direction of the previous day (known at decision time)
    naive = {"Always long": np.ones(len(test), int), "Always short": -np.ones(len(test), int),
             "Repeat previous day's direction": prev_day}
    bench = [metrics_row("Random forest strategy", eq, trades)]
    acc_rows = [{"signal": "Random forest", "accuracy": res["Random forest"]["accuracy"]}]
    for name, sig in naive.items():
        e, t = run_backtest(close, sig)
        bench.append(metrics_row(name, e, t))
        acc_rows.append({"signal": name, "accuracy": float((sig == yte.to_numpy()).mean())})
    bench.append(metrics_row("ETH buy and hold", bh))
    bench.append(metrics_row("S&P 500, aligned window", sp_al_eq.to_numpy()))
    bench.append(metrics_row("S&P 500, original window", sp_orig_eq.to_numpy()))
    bench = pd.DataFrame(bench)
    bench.to_csv(C.OUT_DIR / "backtest_benchmarks.csv", index=False)
    pd.DataFrame(acc_rows).to_csv(C.OUT_DIR / "naive_accuracy.csv", index=False)
    b = bench.set_index("strategy")
    N.update(bhSharpe=f"{b.loc['ETH buy and hold', 'sharpe']:.3f}", bhRet=f"{b.loc['ETH buy and hold', 'ann_return']:.3f}",
             bhVol=f"{b.loc['ETH buy and hold', 'ann_volatility']:.3f}",
             bhFinal=f"{b.loc['ETH buy and hold', 'final_equity']:.1f}",
             spOrigSharpe=f"{b.loc['S&P 500, original window', 'sharpe']:.3f}",
             spAlSharpe=f"{b.loc['S&P 500, aligned window', 'sharpe']:.3f}",
             longSharpe=f"{b.loc['Always long', 'sharpe']:.3f}", shortSharpe=f"{b.loc['Always short', 'sharpe']:.3f}",
             prevSharpe=f"{b.loc[chr(82) + 'epeat previous day' + chr(39) + 's direction', 'sharpe']:.3f}",
             spOrigRet=f"{b.loc['S&P 500, original window', 'ann_return']:.3f}",
             spOrigVol=f"{b.loc['S&P 500, original window', 'ann_volatility']:.3f}",
             spAlRet=f"{b.loc['S&P 500, aligned window', 'ann_return']:.3f}",
             spAlVol=f"{b.loc['S&P 500, aligned window', 'ann_volatility']:.3f}")

    fig, ax = plt.subplots(figsize=(9, 3.9))
    ax.plot(test.index, eq, color=GREEN, lw=2, label=f"Random forest strategy (Sharpe {s['sharpe']:.2f})")
    ax.plot(test.index, bh, color=BLUE, lw=1.5, label=f"ETH buy and hold (Sharpe {b.loc['ETH buy and hold','sharpe']:.2f})")
    ax.plot(sp_al_eq.index, sp_al_eq, color=RED, lw=1.5,
            label=f"S&P 500 (Sharpe {b.loc['S&P 500, aligned window','sharpe']:.2f})")
    ax.set(title="Test sample: equity curves (base 100)", xlabel="Date", ylabel="Value")
    ax.legend(loc="upper left")
    savefig(fig, "fig08_equity")

    # ----------------------------------------------------------- supplementary checks
    # (a) random +/-1 signals
    rng = np.random.default_rng(0)
    rand_sh = np.array([sharpe_ratio(run_backtest(close, rng.choice([-1, 1], len(close)))[0])["sharpe"]
                        for _ in range(n_random)])
    share_rand = float((rand_sh >= s["sharpe"]).mean())
    N.update(randMedian=f"{np.median(rand_sh):.2f}", randPLow=f"{np.percentile(rand_sh, 5):.2f}",
             randPHigh=f"{np.percentile(rand_sh, 95):.2f}", randShare=pct(share_rand), nRand=n_random)
    # (b) seeds
    srows = []
    for seed in range(n_seeds):
        m = make_rf(seed).fit(Xtr, ytr)
        p = m.predict(Xte)
        e, _ = run_backtest(close, p)
        mm = make_mlp(seed).fit(Xtr, ytr)
        srows.append({"seed": seed, "rf_accuracy": float((p == yte.to_numpy()).mean()),
                      "rf_sharpe": sharpe_ratio(e)["sharpe"], "rf_final_equity": float(e[-1]),
                      "mlp_accuracy": float((mm.predict(Xte) == yte.to_numpy()).mean())})
    seeds = pd.DataFrame(srows)
    seeds.to_csv(C.OUT_DIR / "seed_robustness.csv", index=False)
    N.update(nSeeds=n_seeds, seedAccMean=pct(seeds.rf_accuracy.mean()), seedAccMin=pct(seeds.rf_accuracy.min()),
             seedAccMax=pct(seeds.rf_accuracy.max()), seedBeatMaj=pct(float((seeds.rf_accuracy > maj).mean()), 0),
             seedSharpeMed=f"{seeds.rf_sharpe.median():.2f}", seedSharpeMin=f"{seeds.rf_sharpe.min():.2f}",
             seedSharpeMax=f"{seeds.rf_sharpe.max():.2f}",
             seedSame=pct(float((seeds.rf_sharpe.sub(s["sharpe"]).abs() < 1e-6).mean()), 0),
             seedMlpAccMean=pct(seeds.mlp_accuracy.mean()))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    axes[0].hist(seeds.rf_accuracy, bins=12, color=GREEN, alpha=0.85)
    axes[0].axvline(maj, color=RED, ls="--", label=f"Always 'up' ({pct(maj).replace(chr(92), '')})")
    axes[0].set(title="RF accuracy across seeds", xlabel="Test accuracy", ylabel="Seeds")
    axes[0].legend()
    axes[1].hist(seeds.rf_sharpe, bins=12, color=GREEN, alpha=0.85)
    axes[1].axvline(s["sharpe"], color=RED, ls="--", label="Reported run")
    axes[1].set(title="RF strategy Sharpe across seeds", xlabel="Sharpe ratio")
    axes[1].legend()
    axes[2].hist(rand_sh, bins=20, color=GREY, alpha=0.85)
    axes[2].axvline(s["sharpe"], color=RED, ls="--", label="Reported run")
    axes[2].set(title="Random signals: Sharpe", xlabel="Sharpe ratio")
    axes[2].legend()
    savefig(fig, "fig09_robustness")

    # (c) sensitivity to execution assumptions (supplementary, not part of the original analysis)
    sens = []
    for label, kw, per in (("As in the original analysis (exit at TP/SL level, no costs)", {}, C.TRADING_DAYS),
                           ("Exit at the realised close", {"fill": "close"}, C.TRADING_DAYS),
                           ("Exit at the realised close + 0.1% cost per side",
                            {"fill": "close", "cost_per_side": 0.001}, C.TRADING_DAYS),
                           ("Original rules, annualised with 365 days", {}, 365)):
        e, t = run_backtest(close, rf_pred, **kw)
        sr = sharpe_ratio(e, periods=per)
        sens.append({"variant": label, "final_equity": float(e[-1]), "ann_return": sr["return"],
                     "ann_volatility": sr["volatility"], "sharpe": sr["sharpe"], "n_trades": len(t)})
    sens = pd.DataFrame(sens)
    sens.to_csv(C.OUT_DIR / "sensitivity.csv", index=False)
    N.update(sensClose=f"{sens.sharpe[1]:.2f}", sensCost=f"{sens.sharpe[2]:.2f}", sensAnn=f"{sens.sharpe[3]:.2f}",
             sensCloseFinal=f"{sens.final_equity[1]:.1f}", sensCostFinal=f"{sens.final_equity[2]:.1f}")

    # -------------------------------------------------------------- LaTeX fragments
    def num(x, d=3):
        return f"{x:.{d}f}"

    lines = ["\\begin{tabular}{lrrrrr}", "\\toprule",
             "Strategy / benchmark & Final & Return & Volatility & Sharpe & Max DD \\\\", "\\midrule"]
    for r in bench.itertuples():
        lines.append(f"{r.strategy.replace('&', chr(92) + '&')} & {r.final_equity:.1f} & {num(r.ann_return)} & "
                     f"{num(r.ann_volatility)} & {num(r.sharpe, 2)} & {pct(abs(r.max_drawdown))} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (C.TAB_DIR / "benchmarks.tex").write_text("\n".join(lines) + "\n")

    lines = ["\\begin{tabular}{lrrrrr}", "\\toprule",
             "Model & Accuracy & AUC & Predicted up & Down$\\to$up errors & Up$\\to$down errors \\\\", "\\midrule"]
    for r in rows:
        lines.append(f"{r['model']} & {pct(r['accuracy'])} & {num(r['auc'])} & {pct(r['share_predicted_up'], 0)} & "
                     f"{r['true_down_pred_up']} & {r['true_up_pred_down']} \\\\")
    lines.append(f"Majority baseline (always up) & {pct(maj)} & 0.500 & 100\\% & {int((yte == -1).sum())} & 0 \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (C.TAB_DIR / "classification.tex").write_text("\n".join(lines) + "\n")

    lines = ["\\begin{tabular}{lrrrr}", "\\toprule", "Variant & Final & Return & Volatility & Sharpe \\\\", "\\midrule"]
    for r in sens.itertuples():
        lines.append(f"{r.variant.replace('%', chr(92) + '%')} & {r.final_equity:.1f} & {num(r.ann_return)} & "
                     f"{num(r.ann_volatility)} & {num(r.sharpe, 2)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (C.TAB_DIR / "sensitivity.tex").write_text("\n".join(lines) + "\n")

    lines = ["\\begin{tabular}{lrrrr}", "\\toprule", "Sample & Start & End & Mean log return & Volatility \\\\", "\\midrule"]
    for r in desc.itertuples():
        lines.append(f"{r.sample} & {r.start:%d %b %Y} & {r.end:%d %b %Y} & "
                     f"{num(r.ann_mean_log_return)} & {num(r.ann_volatility)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (C.TAB_DIR / "descriptive.tex").write_text("\n".join(lines) + "\n")

    macros = ["% Generated by ethml.run_all - do not edit by hand."]
    macros += [f"\\newcommand{{\\num{k}}}{{{v}}}" for k, v in N.items()]
    (C.ROOT / "report" / "numbers.tex").write_text("\n".join(macros) + "\n")

    summary = {"version": __version__, "fast_mode": args.fast, "rf_seed": C.RF_SEED, "mlp_seed": C.MLP_SEED,
               "sample": [str(ds.index[0].date()), str(ds.index[-1].date())], "n_train": len(train), "n_test": len(test),
               "rf": {"accuracy": res["Random forest"]["accuracy"], "confusion": res["Random forest"]["confusion"].tolist()},
               "mlp": {"accuracy": res["Neural network (MLP)"]["accuracy"],
                       "confusion": res["Neural network (MLP)"]["confusion"].tolist()},
               "strategy": s | ts}
    (C.OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
