# Do the News Help the Forecast?

**FinBERT headline sentiment as a covariate for Chronos-2 next-day stock volatility forecasts**
DATASCI 507 final project · University of Michigan · Savannah

## Question

Does adding daily news features, scored by the Hugging Face model [FinBERT](https://huggingface.co/ProsusAI/finbert), make the zero-shot forecasts of Amazon's [Chronos-2](https://huggingface.co/amazon/chronos-2) time-series foundation model more accurate for next-day stock volatility?

The same Chronos-2 model is run on the same days with and without news, and compared with naive, HAR and GARCH(1,1) baselines. Differences are tested with the Diebold–Mariano test.

## Main result

News helps a little, and only through **news volume**, not tone. Results on 3,065 rolling one-day-ahead forecasts (5 stocks, Jan 2018 – Jun 2020):

| Model | MSE (log vol) | QLIKE |
|---|---|---|
| Chronos-2 + news count | **0.1575** | **0.4390** |
| Chronos-2 + all news | 0.1579 | 0.4404 |
| Chronos-Bolt-small | 0.1584 | 0.4455 |
| Chronos-2 (no news) | 0.1576 | 0.4472 |
| Chronos-2 + negative share | 0.1591 | 0.4507 |
| Chronos-2 + sentiment | 0.1596 | 0.4529 |
| HAR | 0.1590 | 0.4582 |
| Naive | 0.2157 | 0.5884 |
| GARCH(1,1) | 0.2176 | 0.6801 |

- Headline count lowers Chronos-2's QLIKE by 1.8% (Diebold–Mariano p = 0.027); FinBERT sentiment does not help.
- The gain is largest on heavy-news days (QLIKE −4.7% with 5+ headlines) and the most volatile days (−3.3%).
- Zero-shot Chronos-2 is statistically tied with HAR and beats GARCH(1,1) by 28% in MSE.

## Data

| Source | What | How it is loaded |
|---|---|---|
| [FNSPID](https://huggingface.co/datasets/sabareesh88/FNSPID_external) (Hugging Face mirror) | Financial news headlines for S&P 500 tickers, through June 11, 2020 | Downloaded file by file; only 3 columns are read |
| Yahoo Finance | Daily open, high, low, close | `yfinance` |

Stocks: INTC, JPM, NFLX, NVDA, TSLA (the five candidates with the most headlines). Study period: January 2015 – June 10, 2020. Test period: January 2, 2018 – June 9, 2020.

## Repository layout

```
src/news_volatility_experiment.py   full pipeline: data, FinBERT, models, tests, figures
notebooks/01_proposal_preliminary.ipynb   preliminary run used in the proposal
notebooks/02_final_run_kaggle.ipynb       the final run on Kaggle (GPU T4), with its printed output
results/                            forecasts, result tables, SUMMARY.json and figures from the final run
report/final_report.pdf             final report (IEEE format, 3 pages)
report/latex/                       LaTeX source of the report
report/proposal.pdf                 project proposal
requirements.txt
```

## How to run

The pipeline needs a GPU for FinBERT and Chronos. It runs in about 5 minutes on a free Kaggle T4 GPU (the final run took 268 s).

1. Create a Kaggle notebook (Accelerator: GPU T4, Internet: on) or a Colab notebook (Runtime: T4 GPU).
2. Install the packages:
   ```
   pip install -r requirements.txt
   ```
3. Run the script, or paste it into one notebook cell:
   ```
   python src/news_volatility_experiment.py
   ```
4. Outputs appear in `results/`: `forecasts.csv` (every forecast), `final_results.csv`, `SUMMARY.json` and four figures.

Headlines are cached in `results/news_candidates.parquet` after the first run, so later runs skip the download.

## Method in brief

- **Target**: next-day log Parkinson volatility, `y = log(100 · σ)`, with `σ² = (ln H − ln L)² / (4 ln 2)`.
- **News features** (per stock and trading day): mean FinBERT score `P(pos) − P(neg)`, `log(1 + headline count)`, share of negative headlines. Headlines after the 4 p.m. ET close count toward the next trading day, so there is no look-ahead.
- **Models**: Naive, HAR and GARCH(1,1) fitted on 2015–2017; Chronos-Bolt-small, Chronos-2 and Chronos-2 + news, all zero-shot with 512 days of context; plus one-covariate ablations.
- **Evaluation**: rolling one-day-ahead forecasts; MSE on log volatility and QLIKE on variance; Diebold–Mariano tests with Newey–West standard errors; breakdowns by news volume, stock and the COVID crash (Feb 20 – Apr 30, 2020).

## Use of generative AI

Following the [U-M GenAI guidance](https://genai.umich.edu/resources/students), I used Claude (Anthropic) to help choose the project topic and to write the Python code. I ran and debugged the experiments myself in my own Kaggle notebook. Claude also helped draft and polish the English of the proposal and report. Every reference in the report was checked against its source.
