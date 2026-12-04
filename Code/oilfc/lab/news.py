"""Oil news for the forecasting lab (Phase C): download, NLP scoring, and publication-time alignment.

Sources
-------
* EIA *This Week in Petroleum* (TWIP): weekly analysis, 2002 onward, public domain. One document per issue;
  the unit of scoring is the sentence. The issue date (in its URL) is the release date.
* FNSPID (Dong et al. 2024, HF `Zihan1004/FNSPID`, CC BY-NC 4.0): financial news headlines 2007 to mid-2020;
  oil headlines are kept by a fixed keyword filter while streaming (the 5.7 GB file is never stored).
  Only the filtered headlines are kept locally (not committed); scores are committed without text.

Scoring (no price data is ever used)
------------------------------------
* Economic events: zero-shot NLI (multi-label) with fixed hypotheses (lab_config.yaml, news.events), each with
  the sign economic theory gives for the oil price (supply disruption +, supply increase -, ...).
* FinBERT: p(positive) - p(negative), a generic financial-sentiment comparison (not oil-directional).

Publication-time alignment (aggregate_daily)
--------------------------------------------
Row t uses only documents dated strictly before t's date: TWIP issues from the day after release; headlines
by their UTC date (a date-only stamp counts as end of that day). This is at least as conservative as the
one-day lag on futures prices.
"""
from __future__ import annotations

import csv
import gzip
import html
import io
import json
import os
import re
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (academic research; oil price forecasting)"}
EIA = "https://www.eia.gov"
ARCHIVE = EIA + "/petroleum/weekly/includes/archive.php"
TWIP_FILES = ("twipprint.html", "includes/analysis_print.php")
FOOTER = ("Text from the previous editions", "Subscribe to feeds", "Short, timely articles",
          "Lesson plans, science fair", "Release date:", "Printer-Friendly")


def _get(url: str, timeout: int = 60) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, ""


def twip_text(page: str) -> str:
    """Analysis paragraphs of one TWIP page (navigation and footer removed)."""
    ps = re.findall(r"<p[^>]*>(.*?)</p>", page, flags=re.S | re.I)
    ps = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", p))).strip() for p in ps]
    return "\n".join(p for p in ps if len(p) > 60 and not p.startswith(FOOTER))


def fetch_twip(out_file, first_year: int = 2002, pause: float = 1.0) -> None:
    """All archived issues: linked ones, plus weekday URLs probed for weeks without a linked issue."""
    status, page = _get(ARCHIVE)
    if status != 200:
        raise RuntimeError(f"TWIP archive: HTTP {status}")
    links = {}
    for y, d, f in re.findall(r'href="/petroleum/weekly/archive/(\d{4})/(\d{6})/([^"]+)"', page):
        if f in TWIP_FILES and int(y) >= first_year:
            links.setdefault(pd.Timestamp("20" + d), f"/petroleum/weekly/archive/{y}/{d}/{f}")
    weeks = {d.to_period("W") for d in links}
    for wk in pd.period_range(f"{first_year}-01-01", max(links), freq="W"):
        if wk in weeks:
            continue
        for day in (2, 3, 1, 4, 0):                          # Wed, Thu, Tue, Fri, Mon
            d = wk.start_time + pd.Timedelta(days=day)
            urls = [f"/petroleum/weekly/archive/{d.year}/{d:%y%m%d}/{f}" for f in TWIP_FILES]
            hit = next((u for u in urls if _get(EIA + u)[0] == 200), None)
            time.sleep(pause)
            if hit:
                links[d] = hit
                break
    n = 0
    with gzip.open(out_file, "wt", encoding="utf-8") as fo:
        for d in sorted(links):
            status, page = _get(EIA + links[d])
            text = twip_text(page) if status == 200 else ""
            fo.write(json.dumps({"date": f"{d:%Y-%m-%d}", "url": links[d], "status": status, "text": text}) + "\n")
            n += bool(text)
            time.sleep(pause)
    print(f"TWIP: {n} issues with text of {len(links)} found ({min(links):%Y-%m-%d} .. {max(links):%Y-%m-%d})")


OIL_RE = re.compile(r"\b(crude|opec|brent|wti|oil[- ](price|prices|futures|output|supply|demand|market|markets|"
                    r"production|producer|producers|exports?|imports?|inventor(y|ies)|stockpiles?|rig|rigs|tanker|"
                    r"embargo|glut|rall(y|ies)|slump|falls?|rises?|jumps?|drops?|gains?|climbs?|edges?|slips?|steady)|"
                    r"barrels?)\b", re.I)
NOT_OIL_RE = re.compile(r"\b(palm|olive|vegetable|cooking|essential|snake|motor oil|fish oil|cbd)\b", re.I)


def fetch_fnspid(url: str, out_file) -> None:
    """Stream FNSPID's All_external.csv and keep oil headlines (date, title, domain)."""
    csv.field_size_limit(sys.maxsize)
    n = kept = 0
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, \
            gzip.open(out_file, "wt", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(["date", "title", "domain"])
        rd = csv.reader(io.TextIOWrapper(r, encoding="utf-8", errors="replace", newline=""))
        next(rd)
        for row in rd:
            n += 1
            if len(row) >= 4 and OIL_RE.search(row[1]) and not NOT_OIL_RE.search(row[1]):
                w.writerow([row[0], row[1], re.sub(r"^https?://(www\.)?", "", row[3]).split("/")[0]])
                kept += 1
    print(f"FNSPID: {kept:,} oil headlines of {n:,}")


# -----------------------------------------------------------------------------
# NLP scoring (pinned model revisions; GPU if available)
# -----------------------------------------------------------------------------
def _sentences(text: str) -> list[str]:
    s = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.replace("\n", " "))
    return [x.strip() for x in s if len(x.split()) >= 6]


def score_texts(texts: list[str], ncfg: dict, batch: int = 256) -> pd.DataFrame:
    """Per text: probability of each economic event (zero-shot NLI, multi-label) and FinBERT pos - neg."""
    os.environ.setdefault("HF_HOME", os.path.expanduser(ncfg["cache_dir"]))
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = pd.DataFrame(index=range(len(texts)))
    m = ncfg["nli"]
    tok = AutoTokenizer.from_pretrained(m["model"], revision=m["revision"])
    nli = AutoModelForSequenceClassification.from_pretrained(m["model"], revision=m["revision"]).to(dev).eval()
    ent, con = nli.config.label2id["entailment"], nli.config.label2id["contradiction"]
    for ev, e in ncfg["events"].items():                           # multi-label: entail vs contradict, per event
        hyp = m["template"].format(e["hypothesis"])
        p = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                x = tok(texts[i:i + batch], [hyp] * len(texts[i:i + batch]), return_tensors="pt", padding=True,
                        truncation="only_first", max_length=128).to(dev)
                lg = nli(**x).logits[:, [con, ent]]
                p.append(lg.softmax(-1)[:, 1].float().cpu().numpy())
        out[ev] = np.concatenate(p) if p else np.empty(0)
    f = ncfg["finbert"]
    tok = AutoTokenizer.from_pretrained(f["model"], revision=f["revision"])
    fb = AutoModelForSequenceClassification.from_pretrained(f["model"], revision=f["revision"]).to(dev).eval()
    pos, neg = fb.config.label2id["positive"], fb.config.label2id["negative"]
    p = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            x = tok(texts[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
            pr = fb(**x).logits.softmax(-1)
            p.append((pr[:, pos] - pr[:, neg]).float().cpu().numpy())
    out["finbert"] = np.concatenate(p) if p else np.empty(0)
    return out


def _doc_features(sc: pd.DataFrame, ncfg: dict) -> pd.DataFrame:
    """Event hits (p > threshold) signed by theory -> supply, demand and total balance; FinBERT; any-event flag."""
    hit = pd.DataFrame({k: (sc[k] > ncfg["threshold"]).astype(float) for k in ncfg["events"]})
    sign = {k: e["sign"] for k, e in ncfg["events"].items()}
    sup = sum(sign[k] * hit[k] for k in ncfg["events"] if ncfg["events"][k]["side"] == "supply")
    dem = sum(sign[k] * hit[k] for k in ncfg["events"] if ncfg["events"][k]["side"] == "demand")
    return pd.DataFrame({"supply": sup, "demand": dem, "balance": sup + dem, "finbert": sc["finbert"],
                         "event": hit.max(axis=1)})


def score_twip(raw_file, ncfg: dict) -> pd.DataFrame:
    """One row per issue: sentence averages of the signed event hits, FinBERT, and the share of event sentences."""
    issues = [json.loads(line) for line in gzip.open(raw_file, "rt", encoding="utf-8")]
    rows, sents = [], []
    for k, it in enumerate(issues):
        for s in _sentences(it["text"]):
            rows.append(k); sents.append(s)
    f = _doc_features(score_texts(sents, ncfg), ncfg).assign(issue=rows).groupby("issue").mean()
    out = pd.DataFrame({"date": [it["date"] for it in issues]}).join(f)
    out["sentences"] = pd.Series(rows).value_counts().reindex(range(len(issues))).fillna(0).astype(int)
    return out.rename(columns={"event": "volume"}).dropna(subset=["balance"])


def score_fnspid(raw_file, ncfg: dict) -> pd.DataFrame:
    """One row per headline: UTC timestamp and its features (no text)."""
    d = pd.read_csv(raw_file).dropna(subset=["date", "title"]).drop_duplicates(["date", "title"])
    f = _doc_features(score_texts(d["title"].tolist(), ncfg), ncfg)
    return pd.concat([d[["date"]].reset_index(drop=True), f], axis=1)


# -----------------------------------------------------------------------------
# Publication-time alignment on the WTI trading calendar
# -----------------------------------------------------------------------------
def twip_daily(docs: pd.DataFrame, cal: pd.DatetimeIndex, staleness: int) -> pd.DataFrame:
    """Latest issue released strictly before each row's date (carried at most `staleness` rows)."""
    from ..cra_data import asof_on_calendar

    d = docs.assign(date=pd.to_datetime(docs["date"]) + pd.Timedelta(days=1)).set_index("date").sort_index()
    cols = {"balance": "twip_balance", "supply": "twip_supply", "demand": "twip_demand", "finbert": "twip_finbert",
            "volume": "twip_volume"}
    return pd.DataFrame({new: asof_on_calendar(d[old], cal, staleness) for old, new in cols.items()})


def headlines_daily(docs: pd.DataFrame, cal: pd.DatetimeIndex, window: int, prefix: str, start=None) -> pd.DataFrame:
    """Headlines dated (UTC) before each row's date, pooled over the last `window` rows: signed event shares,
    mean FinBERT, and the news-volume shock (log count minus its trailing 250-row mean). NaN outside coverage."""
    t = pd.to_datetime(docs["date"].str[:10])
    if start is not None:                                       # coverage starts here (stray earlier items dropped)
        docs, t = docs[t >= pd.Timestamp(start)], t[t >= pd.Timestamp(start)]
    row = cal.searchsorted(t, side="right")                     # first trading row dated after the headline
    ok = row < len(cal)
    g = docs[ok].assign(row=row[ok]).groupby("row")
    per = pd.DataFrame(index=range(len(cal)))
    per["n"] = g.size()
    for c in ("supply", "demand", "balance", "finbert"):
        per[c] = g[c].sum()
    per = per.fillna(0.0).rolling(window, min_periods=1).sum()
    n = per["n"].replace(0, np.nan)
    out = pd.DataFrame(index=cal)
    for c in ("supply", "demand", "balance", "finbert"):
        out[f"{prefix}_{c}"] = (per[c] / n).fillna(0.0).values
    lv = np.log1p(per["n"])
    out[f"{prefix}_volume"] = (lv - lv.rolling(250, min_periods=60).mean().shift(1)).values
    inside = (cal > t.min()) & (cal <= t.max() + pd.Timedelta(days=3))
    out.loc[~inside, :] = np.nan
    return out
