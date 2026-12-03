# Budget Europe (begroting)

An interactive page comparing government income and spending across 31 European countries plus the EU-27 total, from 1995 to the current year. The table shows the last 5 years by default; the chart shows the full history.

- `fetch_data.py` downloads the data and writes `data.json`. It uses only the Python standard library.
- `index.html` is the page. It loads `data.json` and `europe_50m.json` (the map shapes) from beside itself.

## Updating

```bash
cd ~/git/learnfromdata/artifacts/budget
python3 fetch_data.py          # rewrites data.json from 1995 on (change with --since 2000)
```

Then ask Claude to "republish https://claude.ai/artifact/1JiVxGKXxnRXTHyFxBhPoN with artifacts/budget/index.html, data.json and europe_50m.json". Passing that URL keeps the link the same. Start that Claude session in `~/git/learnfromdata`, because the publish tool can only read files inside the session's working folders.

New data usually appears at these times:
- **April and October**: Eurostat EDP notifications (totals for last year).
- **February/March**: COFOG by-function data for year t-2.
- **May and November**: European Commission forecasts (AMECO), for the current and next year.

## Sources

| Data | Source | Years |
| --- | --- | --- |
| Revenue and spending by type, balance | Eurostat `gov_10a_main` (S13, ESA 2010) | actuals to t-1 |
| Spending by function (defence, pensions, health…) | Eurostat `gov_10a_exp` (COFOG) | actuals to t-2 |
| Gross debt | Eurostat `gov_10dd_edpt1` | actuals to t-1 |
| Forecast totals, GDP, population, UK | EC AMECO bulk download | forecast t, t+1 |

Forecast cells (AMECO) are marked **f**. Detailed rows stay blank where only forecast totals exist. Rows marked "other" are the total minus the listed parts. The implicit interest rate is this year's interest paid divided by last year's gross debt.

The UK comes from AMECO only, because Eurostat stopped covering it after 2019, so its breakdowns are missing.
