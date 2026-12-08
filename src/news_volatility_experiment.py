"""
Do the News Help the Forecast?
FinBERT headline sentiment as a covariate for Chronos-2 next-day volatility forecasts.

DATASCI 507 final project. Run on a GPU (Kaggle T4 or Colab T4) after installing
requirements.txt. Cells are marked with "# %%" so the file also opens as a notebook
in VS Code or Jupytext. All outputs are written to ./results/.
"""
# %% [setup]
import os, time, json, gc, warnings
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from scipy import stats
warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)
CANDIDATES = ["AAPL", "MSFT", "AMZN", "NVDA", "TSLA", "GOOGL", "JPM", "NFLX", "AMD", "INTC"]
N_TICKERS = 5
START = "2015-01-01"
END = "2020-06-10"
TEST_START = "2018-01-02"
CONTEXT = 512
COVID = ("2020-02-20", "2020-04-30")
REPO_ID = "sabareesh88/FNSPID_external"
S = {"settings": {"start": START, "end": END, "test_start": TEST_START, "context": CONTEXT, "covid_window": COVID}}

# %% [news]
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
CACHE = "results/news_candidates.parquet"
t0 = time.time()
if os.path.exists(CACHE):
    news = pd.read_parquet(CACHE)
else:
    files = sorted(f for f in HfApi().list_repo_files(REPO_ID, repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    keep, cand = [], pa.array(CANDIDATES)
    for i, f in enumerate(files):
        local = hf_hub_download(REPO_ID, f, repo_type="dataset", local_dir="fnspid_tmp")
        tbl = pq.read_table(local, columns=["Date", "Stock_symbol", "Article_title"])
        os.remove(local)
        mask = pc.fill_null(pc.is_in(tbl.column("Stock_symbol"), value_set=cand), False)
        keep.append(tbl.filter(mask).to_pandas())
        del tbl, mask; gc.collect()
        print(f"news file {i+1}/{len(files)}")
    news = pd.concat(keep, ignore_index=True); del keep
    news.to_parquet(CACHE)
S["news_load_seconds"] = round(time.time() - t0)
news["dt"] = pd.to_datetime(news["Date"], utc=True, errors="coerce")
news = news.dropna(subset=["dt", "Article_title"])
news = news[(news["dt"] >= pd.Timestamp(START, tz="UTC")) & (news["dt"] < pd.Timestamp(END, tz="UTC") + pd.Timedelta(days=1))]
before = len(news)
news = news.drop_duplicates(subset=["Stock_symbol", "Article_title", "Date"])
S["duplicates_removed"] = before - len(news)
counts = news["Stock_symbol"].value_counts()
TICKERS = sorted(counts.index[:N_TICKERS])
news = news[news["Stock_symbol"].isin(TICKERS)].copy()
S["tickers"] = TICKERS
S["headlines_per_ticker"] = news["Stock_symbol"].value_counts().to_dict()
print("tickers:", TICKERS, "headlines:", len(news))

# %% [prices]
import yfinance as yf
def get_prices(tk, tries=5):
    for k in range(tries):
        try:
            d = yf.download(tk, start=START, end=(pd.Timestamp(END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), auto_adjust=True, progress=False, multi_level_index=False)
            if len(d) > 0:
                return d
        except Exception as e:
            print(tk, "attempt", k + 1, "failed:", e)
        time.sleep(10 * (k + 1))
    raise RuntimeError(tk + " price download failed")
rows = []
for tk in TICKERS:
    d = get_prices(tk)[["Open", "High", "Low", "Close"]].dropna().copy()
    d["ticker"] = tk
    d["pk_var"] = (np.log(d["High"] / d["Low"]) ** 2) / (4 * np.log(2))
    d["ret"] = 100 * np.log(d["Close"]).diff()
    rows.append(d)
prices = pd.concat(rows).reset_index().rename(columns={"Date": "date"})
prices["date"] = pd.to_datetime(prices["date"])
if prices["date"].dt.tz is not None:
    prices["date"] = prices["date"].dt.tz_localize(None)
prices["date"] = prices["date"].astype("datetime64[ns]")
prices["pk_var"] = prices["pk_var"].clip(lower=1e-8)
prices["y"] = np.log(100 * np.sqrt(prices["pk_var"]))
S["trading_days_per_ticker"] = prices.groupby("ticker").size().to_dict()

# %% [finbert]
from transformers import pipeline
finbert = pipeline("text-classification", model="ProsusAI/finbert", top_k=None, device=0 if DEVICE == "cuda" else -1)
titles = news["Article_title"].astype(str).tolist()
t0 = time.time()
out = finbert(titles, batch_size=128, truncation=True)
S["finbert_seconds"] = round(time.time() - t0, 1)
probs = pd.DataFrame([{d["label"]: d["score"] for d in o} for o in out])
news["sent"] = (probs["positive"] - probs["negative"]).values
news["is_neg"] = (probs.idxmax(axis=1) == "negative").values
S["finbert_label_share"] = probs.idxmax(axis=1).value_counts(normalize=True).round(3).to_dict()

# %% [align]
et = news["dt"].dt.tz_convert("America/New_York")
day = et.dt.tz_localize(None).dt.normalize()
day = day + pd.to_timedelta((et.dt.hour >= 16).astype(int), unit="D")
news["day"] = day.astype("datetime64[ns]")
feats = []
for tk in TICKERS:
    cal = prices.loc[prices["ticker"] == tk, ["date"]].sort_values("date")
    n = news[news["Stock_symbol"] == tk].sort_values("day")
    m = pd.merge_asof(n, cal, left_on="day", right_on="date", direction="forward")
    g = m.groupby("date").agg(sent_mean=("sent", "mean"), n_news=("sent", "size"), neg_share=("is_neg", "mean"))
    g["ticker"] = tk
    feats.append(g.reset_index())
feats = pd.concat(feats)
data = prices.merge(feats, on=["ticker", "date"], how="left")
data["n_news"] = data["n_news"].fillna(0)
data[["sent_mean", "neg_share"]] = data[["sent_mean", "neg_share"]].fillna(0)
data["log_news"] = np.log1p(data["n_news"])
data = data.sort_values(["ticker", "date"]).reset_index(drop=True)
data["y_next"] = data.groupby("ticker")["y"].shift(-1)
test = data.loc[(data["date"] >= TEST_START) & data["y_next"].notna(), ["ticker", "date", "y", "y_next", "n_news"]].reset_index(drop=True)
S["test_points"] = len(test)
S["test_points_per_ticker"] = test.groupby("ticker").size().to_dict()
S["test_share_days_with_news"] = test.assign(h=test["n_news"] > 0).groupby("ticker")["h"].mean().round(3).to_dict()
S["test_news_days_by_year"] = test.assign(h=test["n_news"] > 0, yr=test["date"].dt.year).groupby("yr")["h"].mean().round(3).to_dict()
print("test points:", len(test))

# %% [baselines]
# HAR and GARCH(1,1) are re-estimated every STEP trading days on an expanding window,
# using only data before each block's first forecast date (no look-ahead).
from arch import arch_model
PRED, LO, HI, TIMING, MEMORY = {}, {}, {}, {}, {}
S["errors"] = {}
PRED["Naive"] = test["y"].values
STEP = 63
S["baseline_refit_every_trading_days"] = STEP
def refit_baselines(step=STEP):
    har_out, garch_out = [], []
    t_h = t_g = 0.0
    for tk in TICKERS:
        g = data[data["ticker"] == tk].reset_index(drop=True)
        X = np.column_stack([np.ones(len(g)), g["y"], g["y"].rolling(5).mean(), g["y"].rolling(22).mean()])
        yv = g["y_next"].values
        te_idx = list(g.index[(g["date"] >= TEST_START) & g["y_next"].notna()])
        hp = np.full(len(te_idx), np.nan)
        gs = g.set_index("date"); r = gs["ret"].dropna()
        gp = np.full(len(te_idx), np.nan)
        for s in range(0, len(te_idx), step):
            chunk = te_idx[s:s + step]
            first = g.loc[chunk[0], "date"]
            t0 = time.time()
            tr = (g["date"] < first).values & ~np.isnan(X).any(1) & ~np.isnan(yv)
            tr = tr & (np.arange(len(g)) < chunk[0] - 1)
            beta, *_ = np.linalg.lstsq(X[tr], yv[tr], rcond=None)
            hp[s:s + len(chunk)] = X[chunk] @ beta
            t_h += time.time() - t0; t0 = time.time()
            fit = arch_model(r, vol="GARCH", p=1, q=1, mean="Constant", dist="normal").fit(last_obs=first, disp="off")
            fc = fit.forecast(horizon=1, start=first, reindex=False).variance["h.1"]
            cv = fit.conditional_volatility.dropna()
            ins = np.log(cv.iloc[-250:])
            off = (gs["y"].reindex(ins.index) - ins).mean()
            dates = g.loc[chunk, "date"]
            gp[s:s + len(chunk)] = (np.log(np.sqrt(fc)) + off).reindex(dates).values
            t_g += time.time() - t0
        har_out.append(hp); garch_out.append(gp)
    return np.concatenate(har_out), np.concatenate(garch_out), t_h, t_g
try:
    PRED["HAR"], PRED["GARCH(1,1)"], TIMING["HAR"], TIMING["GARCH(1,1)"] = refit_baselines()
except Exception as e:
    S["errors"]["baselines"] = repr(e); print("baseline error:", e)

# %% [chronos]
from chronos import BaseChronosPipeline, Chronos2Pipeline
def windows(cols):
    parts = []
    for tk in TICKERS:
        g = data[data["ticker"] == tk].reset_index(drop=True)
        for idx in g.index[(g["date"] >= TEST_START) & g["y_next"].notna()]:
            w = g.loc[max(0, idx - CONTEXT + 1): idx, ["y"] + cols].copy()
            w["id"] = tk + "|" + str(g.loc[idx, "date"].date())
            w["timestamp"] = pd.date_range("2000-01-01", periods=len(w), freq="D")
            parts.append(w)
    return pd.concat(parts, ignore_index=True)
KEYS = (test["ticker"] + "|" + test["date"].dt.date.astype(str)).values
def peak_reset():
    if DEVICE == "cuda": torch.cuda.reset_peak_memory_stats()
def peak_gb():
    return round(torch.cuda.max_memory_allocated() / 1e9, 2) if DEVICE == "cuda" else None
COVSETS = {"Chronos-2": [], "C2 + sentiment": ["sent_mean"], "C2 + news count": ["log_news"],
           "C2 + negative share": ["neg_share"], "Chronos-2 + news": ["sent_mean", "log_news", "neg_share"]}
try:
    c2 = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=DEVICE)
    for name, cols in COVSETS.items():
        ctx = windows(cols)
        peak_reset(); t0 = time.time()
        o = c2.predict_df(ctx, prediction_length=1, quantile_levels=[0.1, 0.5, 0.9], id_column="id", timestamp_column="timestamp", target="y").set_index("id")
        TIMING[name] = time.time() - t0; MEMORY[name] = peak_gb()
        PRED[name] = o.loc[KEYS, "0.5" if "0.5" in o.columns else "predictions"].values
        if "0.1" in o.columns:
            LO[name] = o.loc[KEYS, "0.1"].values; HI[name] = o.loc[KEYS, "0.9"].values
        print(name, "done", round(TIMING[name], 1), "s")
        del ctx; gc.collect()
except Exception as e:
    S["errors"]["Chronos-2"] = repr(e); print("Chronos-2 error:", e)
try:
    bolt = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map=DEVICE)
    ctxs = []
    for tk in TICKERS:
        g = data[data["ticker"] == tk].reset_index(drop=True)
        for idx in g.index[(g["date"] >= TEST_START) & g["y_next"].notna()]:
            ctxs.append(torch.tensor(g.loc[max(0, idx - CONTEXT + 1): idx, "y"].values, dtype=torch.float32))
    peak_reset(); t0 = time.time()
    q_all = []
    for b in range(0, len(ctxs), 256):
        q, _ = bolt.predict_quantiles(ctxs[b:b + 256], prediction_length=1, quantile_levels=[0.1, 0.5, 0.9])
        q_all.append(q[:, 0, :].cpu().numpy())
    q_all = np.concatenate(q_all)
    PRED["Chronos-Bolt-small"], LO["Chronos-Bolt-small"], HI["Chronos-Bolt-small"] = q_all[:, 1], q_all[:, 0], q_all[:, 2]
    TIMING["Chronos-Bolt-small"] = time.time() - t0; MEMORY["Chronos-Bolt-small"] = peak_gb()
except Exception as e:
    S["errors"]["Chronos-Bolt"] = repr(e); print("Bolt error:", e)

# %% [evaluate]
fc_df = test[["ticker", "date", "y", "y_next", "n_news"]].copy()
for k, v in PRED.items(): fc_df["pred_" + k] = v
fc_df.to_csv("results/forecasts.csv", index=False)
yt = test["y_next"].values
def se(p): return (yt - p) ** 2
def ql(p):
    r = np.exp(2 * yt) / np.exp(2 * p)
    return r - np.log(r) - 1
def dm(la, lb):
    d = pd.Series(la - lb).groupby(test["date"].values).mean().values
    T = len(d); m = d.mean()
    L = int(np.floor(4 * (T / 100) ** (2 / 9)))
    v = np.mean((d - m) ** 2)
    for l in range(1, L + 1):
        v += 2 * (1 - l / (L + 1)) * np.mean((d[l:] - m) * (d[:-l] - m))
    t = m / np.sqrt(v / T)
    return round(float(t), 3), round(float(2 * (1 - stats.norm.cdf(abs(t)))), 4)
rows = []
for name, p in PRED.items():
    row = {"model": name, "MSE": se(p).mean(), "MAE": np.abs(yt - p).mean(), "QLIKE": ql(p).mean(), "n": len(p),
           "seconds": round(TIMING.get(name, 0), 1), "gpu_gb": MEMORY.get(name)}
    if name in LO:
        row["cover80"] = np.mean((yt >= LO[name]) & (yt <= HI[name]))
    rows.append(row)
res = pd.DataFrame(rows).set_index("model")
res["MSE_vs_naive"] = res["MSE"] / res.loc["Naive", "MSE"]
res = res.round(4).sort_values("QLIKE")
res.to_csv("results/final_results.csv")
S["results"] = res.reset_index().to_dict(orient="records")
print(res)
DM = {}
pairs = [("Chronos-2 + news", "Chronos-2"), ("C2 + sentiment", "Chronos-2"), ("C2 + news count", "Chronos-2"),
         ("C2 + negative share", "Chronos-2"), ("Chronos-2", "HAR"), ("Chronos-2", "GARCH(1,1)"), ("HAR", "GARCH(1,1)")]
for a, b in pairs:
    if a in PRED and b in PRED:
        DM[f"{a} vs {b}"] = {"MSE": dm(se(PRED[a]), se(PRED[b])), "QLIKE": dm(ql(PRED[a]), ql(PRED[b]))}
S["dm_tests_(t,p)_negative_t_means_first_is_better"] = DM
print(json.dumps(DM, indent=1))

# %% [breakdowns]
if "Chronos-2" in PRED and "Chronos-2 + news" in PRED:
    b = test[["ticker", "date", "y", "n_news"]].copy()
    b["se_uni"], b["se_cov"] = se(PRED["Chronos-2"]), se(PRED["Chronos-2 + news"])
    b["ql_uni"], b["ql_cov"] = ql(PRED["Chronos-2"]), ql(PRED["Chronos-2 + news"])
    med = b.loc[b["n_news"] > 0, "n_news"].median()
    b["news_group"] = np.where(b["n_news"] == 0, "no news", np.where(b["n_news"] <= med, "few headlines", "many headlines"))
    b["regime"] = np.where((b["date"] >= COVID[0]) & (b["date"] <= COVID[1]), "COVID crash", "other days")
    b["vol_group"] = np.where(b["y"] >= b["y"].quantile(0.8), "top-20% volatility", "other days")
    def gain(g):
        return pd.Series({"n": len(g), "MSE_gain_pct": 100 * (1 - g["se_cov"].mean() / g["se_uni"].mean()),
                          "QLIKE_gain_pct": 100 * (1 - g["ql_cov"].mean() / g["ql_uni"].mean())})
    S["news_median_headlines_on_news_days"] = float(med)
    S["gain_by_news_group"] = b.groupby("news_group").apply(gain).round(2).to_dict(orient="index")
    S["gain_by_regime"] = b.groupby("regime").apply(gain).round(2).to_dict(orient="index")
    S["gain_by_vol_group"] = b.groupby("vol_group").apply(gain).round(2).to_dict(orient="index")
    S["gain_by_ticker"] = b.groupby("ticker").apply(gain).round(2).to_dict(orient="index")
    S["dm_by_ticker"] = {}
    for tk in TICKERS:
        g = b[b["ticker"] == tk]
        d = (g["se_cov"] - g["se_uni"]).values
        T = len(d); m = d.mean(); L = int(np.floor(4 * (T / 100) ** (2 / 9))); v = np.mean((d - m) ** 2)
        for l in range(1, L + 1):
            v += 2 * (1 - l / (L + 1)) * np.mean((d[l:] - m) * (d[:-l] - m))
        t = m / np.sqrt(v / T)
        S["dm_by_ticker"][tk] = (round(float(t), 3), round(float(2 * (1 - stats.norm.cdf(abs(t)))), 4))
    for k in ["gain_by_news_group", "gain_by_regime", "gain_by_vol_group", "gain_by_ticker", "dm_by_ticker"]:
        print(k, S[k])

# %% [figures]
tk = TICKERS[0]
g = data[data["ticker"] == tk]
fig, ax1 = plt.subplots(figsize=(7, 2.6))
ax1.plot(g["date"], 100 * np.sqrt(g["pk_var"]).rolling(5).mean(), color="crimson", lw=0.8, label="volatility (5-day avg, %)")
ax1.set_ylabel("daily volatility (%)")
ax2 = ax1.twinx()
ax2.bar(g["date"], g["n_news"], color="steelblue", alpha=0.35, width=1.5, label="headlines per day")
ax2.set_ylabel("headlines")
ax1.axvline(pd.Timestamp(TEST_START), color="gray", ls="--", lw=0.8)
ax1.set_title(f"{tk}: daily volatility and news volume (dashed line = start of test period)", fontsize=9)
plt.tight_layout(); plt.savefig("results/fig1_vol_news.png", dpi=300); plt.show()

r2 = res.sort_values("QLIKE", ascending=False)
fig, ax = plt.subplots(figsize=(7, 2.8))
cols = ["crimson" if n == "Chronos-2 + news" else ("darkorange" if n.startswith("C2 +") else "steelblue") for n in r2.index]
ax.barh(r2.index, r2["QLIKE"], color=cols)
for i, v in enumerate(r2["QLIKE"]):
    ax.text(v, i, f" {v:.4f}", va="center", fontsize=7)
ax.set_xlabel("QLIKE (lower is better)"); ax.set_xlim(0, r2["QLIKE"].max() * 1.15)
plt.tight_layout(); plt.savefig("results/fig2_models.png", dpi=300); plt.show()

if "Chronos-2" in PRED and "Chronos-2 + news" in PRED:
    dd = b.groupby("date")[["se_uni", "se_cov"]].mean()
    cum = (dd["se_uni"] - dd["se_cov"]).cumsum()
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot(cum.index, cum.values, color="black", lw=1)
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvspan(pd.Timestamp(COVID[0]), pd.Timestamp(COVID[1]), color="crimson", alpha=0.12, label="COVID crash")
    ax.set_ylabel("cumulative MSE gain")
    ax.set_title("Cumulative squared-error gain of Chronos-2 + news over Chronos-2 (rising = news helps)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout(); plt.savefig("results/fig3_cumulative_gain.png", dpi=300); plt.show()

    grp = pd.concat([pd.DataFrame(S["gain_by_news_group"]).T, pd.DataFrame(S["gain_by_regime"]).T.loc[["COVID crash"]],
                     pd.DataFrame(S["gain_by_vol_group"]).T.loc[["top-20% volatility"]]])
    order = [k for k in ["no news", "few headlines", "many headlines", "COVID crash", "top-20% volatility"] if k in grp.index]
    grp = grp.loc[order]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    x = np.arange(len(grp)); w = 0.38
    ax.bar(x - w / 2, grp["MSE_gain_pct"], w, label="MSE gain (%)", color="steelblue")
    ax.bar(x + w / 2, grp["QLIKE_gain_pct"], w, label="QLIKE gain (%)", color="darkorange")
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([f"{k}\n(n={int(n)})" for k, n in zip(grp.index, grp["n"])], fontsize=8)
    ax.set_ylabel("% error reduction from news"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig("results/fig4_gain_by_group.png", dpi=300); plt.show()

# %% [summary]
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return None if np.isnan(o) else round(float(o), 5)
    if isinstance(o, float): return None if np.isnan(o) else round(o, 5)
    return o
txt = json.dumps(clean(S), default=str)
open("results/SUMMARY.json", "w").write(txt)
print("=====SUMMARY START=====")
print(txt)
print("=====SUMMARY END=====")
