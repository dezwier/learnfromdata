#!/usr/bin/env python3
"""Fetch European general-government revenue and expenditure into data.json.

Sources
  Eurostat gov_10a_main   ESA 2010 revenue/expenditure aggregates (actuals, ~t-1)
  Eurostat gov_10a_exp    COFOG expenditure by function (actuals, ~t-2)
  Eurostat gov_10dd_edpt1 Maastricht gross debt (actuals)
  EC AMECO (bulk zip)     Commission forecast: totals for years Eurostat lacks,
                          GDP and population, and the United Kingdom

Usage: python3 fetch_data.py [--since 1995]
Standard library only. Writes data.json next to this script.
"""
import argparse
import csv
import datetime as dt
import io
import json
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

EUROSTAT = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
AMECO_ZIP = "https://ec.europa.eu/economy_finance/db_indicators/ameco/documents/ameco0.zip"
OUT = Path(__file__).with_name("data.json")

# Eurostat geo -> (ISO3, name). UK comes from AMECO only.
COUNTRIES = {
    "BE": ("BEL", "Belgium"), "NL": ("NLD", "Netherlands"), "LU": ("LUX", "Luxembourg"),
    "FR": ("FRA", "France"), "DE": ("DEU", "Germany"), "AT": ("AUT", "Austria"),
    "IT": ("ITA", "Italy"), "ES": ("ESP", "Spain"), "PT": ("PRT", "Portugal"),
    "IE": ("IRL", "Ireland"), "DK": ("DNK", "Denmark"), "SE": ("SWE", "Sweden"),
    "FI": ("FIN", "Finland"), "EL": ("GRC", "Greece"), "CY": ("CYP", "Cyprus"),
    "MT": ("MLT", "Malta"), "PL": ("POL", "Poland"), "CZ": ("CZE", "Czechia"),
    "SK": ("SVK", "Slovakia"), "HU": ("HUN", "Hungary"), "SI": ("SVN", "Slovenia"),
    "HR": ("HRV", "Croatia"), "RO": ("ROU", "Romania"), "BG": ("BGR", "Bulgaria"),
    "EE": ("EST", "Estonia"), "LV": ("LVA", "Latvia"), "LT": ("LTU", "Lithuania"),
    "NO": ("NOR", "Norway"), "IS": ("ISL", "Iceland"), "CH": ("CHE", "Switzerland"),
    "UK": ("GBR", "United Kingdom"),
    "EU27_2020": ("EU27", "EU-27 total"),
}
AMECO_CODE = {g: iso for g, (iso, _) in COUNTRIES.items()}
AMECO_CODE["RO"] = "ROM"

# (id, label, group, parent, kind, code)
# kind: main = gov_10a_main, cofog = gov_10a_exp, debt = edpt1, derived = computed
CATEGORIES = [
    ("rev_total", "Total revenue", "income", None, "main", "TR"),
    ("rev_prod", "Taxes on production & imports (VAT, excise)", "income", "rev_total", "main", "D2REC"),
    ("rev_inc", "Taxes on income & wealth", "income", "rev_total", "main", "D5REC"),
    ("rev_soc", "Social contributions", "income", "rev_total", "main", "D61REC"),
    ("rev_cap", "Capital taxes", "income", "rev_total", "main", "D91REC"),
    ("rev_oth", "Sales, property income & other", "income", "rev_total", "derived", None),
    ("exp_total", "Total expenditure", "function", None, "main", "TE"),
    ("f_gps", "General public services", "function", "exp_total", "cofog", "GF01"),
    ("f_debt", "Public debt transactions", "function", "f_gps", "cofog", "GF0107"),
    ("f_def", "Defence", "function", "exp_total", "cofog", "GF02"),
    ("f_ord", "Public order & safety", "function", "exp_total", "cofog", "GF03"),
    ("f_eco", "Economic affairs", "function", "exp_total", "cofog", "GF04"),
    ("f_env", "Environmental protection", "function", "exp_total", "cofog", "GF05"),
    ("f_hou", "Housing & community", "function", "exp_total", "cofog", "GF06"),
    ("f_hea", "Health", "function", "exp_total", "cofog", "GF07"),
    ("f_rec", "Recreation, culture & religion", "function", "exp_total", "cofog", "GF08"),
    ("f_edu", "Education", "function", "exp_total", "cofog", "GF09"),
    ("f_soc", "Social protection", "function", "exp_total", "cofog", "GF10"),
    ("f_old", "Old age (pensions)", "function", "f_soc", "cofog", "GF1002"),
    ("f_sick", "Sickness & disability", "function", "f_soc", "cofog", "GF1001"),
    ("f_fam", "Family & children", "function", "f_soc", "cofog", "GF1004"),
    ("f_unemp", "Unemployment", "function", "f_soc", "cofog", "GF1005"),
    ("bal", "Budget balance", "balance", None, "main", "B9"),
    ("debt", "Gross debt", "balance", None, "debt", "GD"),
    ("exp_int", "Interest on debt", "balance", None, "main", "D41PAY"),
    ("int_rate", "Implicit interest rate (interest ÷ last year's debt)", "balance", "exp_int", "derived", None),
]
# AMECO variables used to fill missing years (forecast) and the UK
AMECO_FILL = {"rev_total": "URTG", "exp_total": "UUTG", "exp_int": "UYIG", "bal": "UBLG", "debt": "UDGG"}


def get(url, binary=False):
    req = urllib.request.Request(url, headers={"User-Agent": "budget-explorer/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r:
        data = r.read()
    return data if binary else json.loads(data)


def eurostat(dataset, since, **filters):
    """Return {(geo, code, unit, year): value} from a Eurostat JSON-stat response."""
    params = [("format", "JSON"), ("lang", "EN"), ("sinceTimePeriod", str(since))]
    for k, vals in filters.items():
        for v in vals if isinstance(vals, (list, tuple)) else [vals]:
            params.append((k, v))
    d = get(EUROSTAT + dataset + "?" + urllib.parse.urlencode(params))
    ids, sizes = d["id"], d["size"]
    cats = [{i: k for k, i in d["dimension"][dim]["category"]["index"].items()} for dim in ids]
    out = {}
    for flat, val in d["value"].items():
        flat, coords = int(flat), []
        for size in reversed(sizes):
            coords.append(flat % size)
            flat //= size
        coords.reverse()
        rec = {dim: cats[n][coords[n]] for n, dim in enumerate(ids)}
        code = rec.get("cofog99") or rec.get("na_item")
        out[(rec["geo"], code, rec["unit"], int(rec["time"]))] = val
    return out, d.get("updated")


def ameco():
    """Return {(iso, var, unitcode, year): value} for the variables we need."""
    z = zipfile.ZipFile(io.BytesIO(get(AMECO_ZIP, binary=True)))
    want = set(AMECO_FILL.values()) | {"UVGD", "NPTD"}
    out = {}
    for name in z.namelist():
        text = z.read(name).decode("latin-1")
        rows = csv.reader(io.StringIO(text), delimiter=";")
        header = next(rows)
        years = [(i, int(h)) for i, h in enumerate(header) if h.strip().isdigit()]
        for row in rows:
            if not row:
                continue
            parts = row[0].split(".")
            if len(parts) != 6 or parts[5] not in want:
                continue
            iso, unit, var = parts[0], parts[3], parts[5]
            for i, y in years:
                cell = row[i].strip() if i < len(row) else ""
                if cell and cell.upper() != "NA":
                    try:
                        out[(iso, var, unit, y)] = float(cell)
                    except ValueError:
                        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", type=int, default=1995, help="first year to keep")
    args = ap.parse_args()
    last = dt.date.today().year
    years = list(range(args.since, last + 1))
    since = years[0] - 1  # one extra year for the implicit interest rate

    geos = [g for g in COUNTRIES if g != "UK"]
    main_codes = [c[5] for c in CATEGORIES if c[4] == "main"]
    cofog_codes = [c[5] for c in CATEGORIES if c[4] == "cofog"]
    units = ["PC_GDP", "MIO_EUR"]

    print("Eurostat gov_10a_main …", file=sys.stderr)
    m, upd_main = eurostat("gov_10a_main", since, geo=geos, sector="S13", na_item=main_codes, unit=units)
    print("Eurostat gov_10a_exp (COFOG) …", file=sys.stderr)
    c, upd_cofog = eurostat("gov_10a_exp", since, geo=geos, sector="S13", na_item="TE", cofog99=cofog_codes, unit=units)
    print("Eurostat gov_10dd_edpt1 (debt) …", file=sys.stderr)
    dbt, upd_debt = eurostat("gov_10dd_edpt1", since, geo=geos, sector="S13", na_item="GD", unit=units)
    print("AMECO …", file=sys.stderr)
    am = ameco()
    raw = {**m, **c, **dbt}

    values, coverage = {}, {}
    for geo, (iso, name) in COUNTRIES.items():
        acode = AMECO_CODE[geo]
        gdp = {y: am.get((acode, "UVGD", "99", y)) for y in range(since, last + 1)}  # bn EUR
        pop = {y: am.get((acode, "NPTD", "0", y)) for y in range(since, last + 1)}  # thousands
        cv = {}
        for cid, _lbl, _grp, _par, kind, code in CATEGORIES:
            if kind == "derived":
                continue
            series = {}
            for y in range(since, last + 1):
                pct, eur = raw.get((geo, code, "PC_GDP", y)), raw.get((geo, code, "MIO_EUR", y))
                if pct is not None or eur is not None:
                    if eur is not None:
                        eur = eur / 1000  # bn EUR
                    elif gdp[y]:
                        eur = pct * gdp[y] / 100
                    series[y] = {"eur": eur, "pct": pct, "src": "eurostat"}
                elif cid in AMECO_FILL:
                    pct = am.get((acode, AMECO_FILL[cid], "319", y))
                    eur99 = am.get((acode, AMECO_FILL[cid], "99", y))  # bn EUR
                    if pct is None and eur99 is not None and gdp[y]:
                        pct = 100 * eur99 / gdp[y]
                    nat, gdp_nat = am.get((acode, AMECO_FILL[cid], "0", y)), am.get((acode, "UVGD", "0", y))
                    if pct is None and nat is not None and gdp_nat:
                        pct = 100 * nat / gdp_nat  # national currency share (e.g. UK)
                    if pct is None:
                        continue
                    eur = eur99 if eur99 is not None else (pct * gdp[y] / 100 if gdp[y] else None)
                    series[y] = {"eur": eur, "pct": pct, "src": "ameco", "f": y >= last - 1}
            if series:
                values.setdefault(geo, {})[cid] = series
        cs = values.get(geo, {})

        def derive(total, parts):
            out = {}
            for y, t in cs.get(total, {}).items():
                ps = [cs.get(p, {}).get(y) for p in parts]
                if t.get("src") != "eurostat" or any(p is None or p.get("src") != "eurostat" for p in ps):
                    continue
                pct = t["pct"] - sum(p["pct"] for p in ps) if t["pct"] is not None and all(p["pct"] is not None for p in ps) else None
                eur = t["eur"] - sum(p["eur"] for p in ps) if t["eur"] is not None and all(p["eur"] is not None for p in ps) else None
                out[y] = {"eur": eur, "pct": round(pct, 2) if pct is not None else None, "src": "eurostat"}
            return out

        cs["rev_oth"] = derive("rev_total", ["rev_prod", "rev_inc", "rev_soc", "rev_cap"])
        rate = {}
        for y in years:
            i, d0 = cs.get("exp_int", {}).get(y), cs.get("debt", {}).get(y - 1)
            if i and d0 and i.get("eur") and d0.get("eur"):
                rate[y] = {"eur": None, "pct": round(100 * i["eur"] / d0["eur"], 2), "src": "derived", "f": bool(i.get("f"))}
        cs["rate_tmp"] = rate
        cs["int_rate"] = cs.pop("rate_tmp")

        # trim to display years, round
        for cid in list(cs):
            s = {}
            for y in years:
                v = cs[cid].get(y)
                if v:
                    rec = {"p": None if v["pct"] is None else round(v["pct"], 2),
                           "e": None if v["eur"] is None else round(v["eur"], 3)}
                    if v.get("f"):
                        rec["f"] = 1
                    if v.get("src") == "ameco":
                        rec["s"] = "a"
                    s[str(y)] = rec
            if s:
                cs[cid] = s
            else:
                del cs[cid]
            cv[cid] = len(s)
        coverage[geo] = cv
        values[geo] = cs
        values[geo]["_gdp"] = {str(y): round(gdp[y], 2) for y in years if gdp.get(y)}
        values[geo]["_pop"] = {str(y): round(pop[y] / 1000, 3) for y in years if pop.get(y)}  # millions

    data = {
        "meta": {
            "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"),
            "years": years,
            "updated": {"gov_10a_main": upd_main, "gov_10a_exp": upd_cofog, "gov_10dd_edpt1": upd_debt},
            "sources": [
                {"name": "Eurostat gov_10a_main", "url": "https://ec.europa.eu/eurostat/databrowser/view/gov_10a_main/default/table"},
                {"name": "Eurostat gov_10a_exp (COFOG)", "url": "https://ec.europa.eu/eurostat/databrowser/view/gov_10a_exp/default/table"},
                {"name": "Eurostat gov_10dd_edpt1", "url": "https://ec.europa.eu/eurostat/databrowser/view/gov_10dd_edpt1/default/table"},
                {"name": "European Commission AMECO (forecast)", "url": "https://economy-finance.ec.europa.eu/economic-research-and-databases/economic-databases/ameco-database_en"},
            ],
        },
        "countries": {g: {"iso3": iso, "name": n} for g, (iso, n) in COUNTRIES.items()},
        "categories": [{"id": i, "label": l, "group": g, "parent": p} for i, l, g, p, _k, _c in CATEGORIES],
        "values": values,
    }
    OUT.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    print(f"Wrote {OUT} ({OUT.stat().st_size // 1024} KB), years {years[0]}–{years[-1]}", file=sys.stderr)
    print("Coverage (years with data per category):", file=sys.stderr)
    for geo in ("BE", "NL", "DE", "FR", "UK", "EU27_2020"):
        print(f"  {geo:10} " + " ".join(f"{k}:{v}" for k, v in coverage[geo].items()), file=sys.stderr)
    thin = [g for g, cv in coverage.items() if cv.get("rev_total", 0) < 5]
    if thin:
        print("  countries missing totals for some years:", ", ".join(thin), file=sys.stderr)


if __name__ == "__main__":
    main()
