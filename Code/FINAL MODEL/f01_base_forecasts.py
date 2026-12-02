"""
f01_base_forecasts.py  -  Out-of-sample forecasts of every ensemble member (level 0)

The ensemble needs each member's forecasts on days that member never trained or
early-stopped on, for two periods (config_final.yaml split):
    blend  H2 2025  -> the ensemble learns its weights here (f02)
    test   2026     -> everything is scored here, once
Members train up to 2024 and early-stop on H1 2025, on FINAL MODEL/data/processed/levels.csv
(f00: prices to 2026 + Hormuz supply). Each (model, inputs) pair is one member; the input
sets (price_only, macro, supply, all, shap, shap_supply) are defined in config_final.yaml.
The model code is the project's own: ARIMA/ARIMAX from 03_baselines.py, the
LSTM/GRU from oilfc (as in 04_train_rnn.py), the chart CNN from 09_image_cnn.py.
Nothing in ../results is touched.

Every member writes the same layout, in log-return space so members can be averaged:
    results/base/<model>_<inputs>_h<h>.csv
        origin_date, target_date, base_price, true_price, pred_ret, pred_price [, prob_up]
RNN / CNN per-seed files go to results/base/seeds/ and the saved file is their mean.

Usage (from inside this folder; GPU for lstm/gru/imgcnn)
    python f01_base_forecasts.py                       # every member in config_final.yaml
    python f01_base_forecasts.py --models arima arimax # just these
    python f01_base_forecasts.py --horizons 1 --force  # redo horizon 1
Finished runs are skipped, so the script can be stopped and restarted.
"""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from common import BASE_COLS, base_file, frame, label_period, load_cfgs, member_name, out, resolve_inputs

from oilfc.data import build_datasets, load_levels, torch_loader  # noqa: E402  (path set in common)
from oilfc.utils import get_device, import_script, override, path, save_json, set_seed  # noqa: E402

warnings.filterwarnings("ignore")


def origins_for(cfg, levels, h) -> "SplitData":
    """Blend + test rows (target after val_end) on the project's calendar, for horizon h."""
    return build_datasets(cfg, "price_only", h, levels=levels).splits["test"]


# ----------------------------------------------------------------------------- statistical members
def run_rw_arima(cfg, fcfg, members, levels, horizons, force):
    """Random walk, ARIMA and ARIMAX share one pass over the origins."""
    todo = [m for m in members if m["model"] in ("rw", "arima", "arimax")
            and (force or any(not base_file(m, h).exists() for h in horizons))]
    if not todo:
        return
    base = import_script("03_baselines.py")
    target = cfg["data"]["target"]
    logp = np.log(levels[target])
    splits = {h: origins_for(cfg, levels, h) for h in horizons}
    origins = pd.DatetimeIndex(sorted(set().union(*[s.origin_dates for s in splits.values()])))
    order = base.choose_order(cfg, logp)
    refit = cfg["baselines"]["refit_every"]
    for m in todo:
        t0 = time.time()
        if m["model"] == "arima":
            print(f"ARIMA{order}: {len(origins)} origins {origins[0].date()} .. {origins[-1].date()}")
            fc = base.arima_rolling_forecasts(logp, origins, order, max(horizons), refit)
        elif m["model"] == "arimax":
            drivers = resolve_inputs(cfg, m["inputs"], 1, list(levels.columns))[1:]
            exog = base.exog_frame(override(cfg, **{"baselines.exog": drivers}), levels)
            print(f"ARIMAX{order} [{m['inputs']}] with {exog.shape[1]} drivers: {', '.join(exog.columns)}")
            fc = base.arimax_rolling_forecasts(logp, exog, origins, order, max(horizons), refit)
        for h, sp in splits.items():
            if m["model"] == "rw":
                ret = np.zeros(len(sp.origin_dates))
            else:
                ret = np.array([fc[o][h - 1] for o in sp.origin_dates]) - logp.loc[sp.origin_dates].values
            frame(sp.origin_dates, sp.target_dates, sp.base_price, sp.true_price, ret).to_csv(base_file(m, h), index=False)
        print(f"  {member_name(m)} done in {time.time() - t0:.0f}s")
    save_json({"order": list(order)}, out("base", "arima_order.json"))


# ----------------------------------------------------------------------------- RNN members
def run_rnn(cfg, fcfg, m, levels, h, force):
    from oilfc.models import build_model
    from oilfc.train import predict, train_model

    if cfg["framing"]["target_transform"] != "log_return":
        raise SystemExit("FINAL MODEL expects framing.target_transform = log_return")
    device = get_device()
    mcfg = override(cfg, **{"model.type": m["model"]})
    frames = []
    for seed in fcfg["seeds"]:
        f = base_file(m, h, seed)
        if f.exists() and not force:
            frames.append(pd.read_csv(f, parse_dates=["origin_date", "target_date"]))
            continue
        set_seed(seed)
        prep = build_datasets(mcfg, resolve_inputs(cfg, m["inputs"], h, list(levels.columns)), h, levels=levels)
        tr, va, te = prep.splits["train"], prep.splits["val"], prep.splits["test"]
        print(f"  {member_name(m)} h{h} s{seed}: train {len(tr.y)} val {len(va.y)} blend+test {len(te.y)} ({device})")
        t = cfg["training"]
        model = build_model(mcfg, n_features=len(prep.feature_names))
        model, hist = train_model(model, torch_loader(tr, t["batch_size"], shuffle=True, num_workers=t["num_workers"]),
                                  torch_loader(va, t["batch_size"], shuffle=False), mcfg, device, verbose=False)
        ret = prep.inverse_y(predict(model, te.X, device))
        df = frame(te.origin_dates, te.target_dates, te.base_price, te.true_price, ret)
        df.to_csv(f, index=False)
        save_json({"member": member_name(m), "horizon": h, "seed": seed, "features": prep.feature_names,
                   "epochs_run": len(hist.get("val_loss", [])), "history": hist},
                  out("base", "seeds", f.stem + ".json"))
        frames.append(df)
    return average_seeds(frames)


# ----------------------------------------------------------------------------- image CNN member
def ensure_ohlcv(cfg):
    """09_image_cnn.py reads data/raw/ohlcv_WTI.csv; download it once if 01 was run before it existed."""
    for name, tk in cfg["data"].get("ohlcv_tickers", {}).items():
        f = path(cfg, "raw_dir", f"ohlcv_{name}.csv")
        if not f.exists():
            print(f"{f.name} missing - downloading {tk} OHLCV (as 01_fetch_data.py does)")
            fetch = import_script("01_fetch_data.py")
            fetch.fetch_ohlcv(tk, cfg["data"]["start_date"], cfg["data"]["end_date"]).to_csv(f)


def run_imgcnn(cfg, fcfg, m, levels, h, force, cache={}):
    cnn = import_script("09_image_cnn.py")
    s = {**cnn.DEFAULTS, **cfg.get("image_cnn", {}), "style": m["inputs"]}
    if s["style"] not in cache:
        ensure_ohlcv(cfg)
        cache[s["style"]] = cnn.load_images(cfg, s)
    imgs, img_dates = cache[s["style"]]
    device = get_device()
    train_rows = cnn.build_samples(cfg, levels, img_dates, h, s)                      # ties dropped, as in 09
    all_rows = cnn.build_samples(cfg, levels, img_dates, h, {**s, "drop_ties": False})
    pred_rows = all_rows[all_rows.split == "test"]                                    # target > val_end
    tr, va = train_rows[train_rows.split == "train"], train_rows[train_rows.split == "val"]
    # scale P(up) into a return: expected |h-day log return| on the train period
    tr_all = all_rows[all_rows.split == "train"]
    scale = float(np.abs(np.log(tr_all.true_price / tr_all.base_price)).mean())
    frames = []
    for seed in fcfg["seeds"]:
        f = base_file(m, h, seed)
        if f.exists() and not force:
            frames.append(pd.read_csv(f, parse_dates=["origin_date", "target_date"]))
            continue
        print(f"  {member_name(m)} h{h} s{seed}: train {len(tr)} val {len(va)} blend+test {len(pred_rows)} ({device})")
        model, hist = cnn.train_cnn(imgs[tr.img_idx], tr.true_up.values, imgs[va.img_idx], va.true_up.values,
                                    s, seed, device, verbose=False)
        p = cnn.predict_proba(model, imgs[pred_rows.img_idx.values], device)
        df = frame(pred_rows.origin_date, pred_rows.target_date, pred_rows.base_price, pred_rows.true_price,
                   (2 * p - 1) * scale, prob_up=p)
        df.to_csv(f, index=False)
        save_json({"member": member_name(m), "horizon": h, "seed": seed, "ret_scale": scale,
                   "epochs_run": hist.get("epochs_run"), "history": hist}, out("base", "seeds", f.stem + ".json"))
        frames.append(df)
    return average_seeds(frames)


def average_seeds(frames: list[pd.DataFrame]) -> pd.DataFrame:
    keys = ["origin_date", "target_date", "base_price", "true_price"]
    cat = pd.concat(frames)
    num = [c for c in cat.columns if c not in keys and c != "pred_price"]
    df = cat.groupby(keys, as_index=False)[num].mean()
    df["pred_price"] = df["base_price"] * np.exp(df["pred_ret"])
    return df[BASE_COLS + [c for c in num if c not in BASE_COLS]]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", help="only these model names (rw arima arimax lstm gru imgcnn)")
    ap.add_argument("--horizons", nargs="*", type=int)
    ap.add_argument("--force", action="store_true", help="recompute even if files exist")
    args = ap.parse_args()

    cfg, fcfg = load_cfgs()
    horizons = args.horizons or fcfg["horizons"]
    members = [m for m in fcfg["members"] if not args.models or m["model"] in args.models]
    try:
        levels = load_levels(cfg)
    except FileNotFoundError:
        raise SystemExit("FINAL MODEL/data/processed/levels.csv not found - run f00_data.py first")
    if levels.index[-1] <= pd.Timestamp(fcfg["split"]["blend_end"]):
        raise SystemExit(f"levels.csv ends {levels.index[-1].date()}, before the test period - rerun f00_data.py")
    print(f"levels.csv {levels.index[0].date()} .. {levels.index[-1].date()}; split train<={cfg['split']['train_end']}"
          f" val<={cfg['split']['val_end']} blend<={fcfg['split']['blend_end']} test after")

    run_rw_arima(cfg, fcfg, members, levels, horizons, args.force)
    for m in members:
        if m["model"] not in ("lstm", "gru", "imgcnn"):
            continue
        for h in horizons:
            if base_file(m, h).exists() and not args.force:
                print(f"[skip] {member_name(m)} h{h}")
                continue
            t0 = time.time()
            df = (run_imgcnn if m["model"] == "imgcnn" else run_rnn)(cfg, fcfg, m, levels, h, args.force)
            df.to_csv(base_file(m, h), index=False)
            print(f"  {member_name(m)} h{h} done in {time.time() - t0:.0f}s")

    # quick summary on the blend year (the test year is only looked at in f02)
    rows = []
    for m in members:
        for h in horizons:
            f = base_file(m, h)
            if f.exists():
                df = pd.read_csv(f, parse_dates=["origin_date", "target_date"])
                b = df[label_period(df, fcfg) == "blend"]
                rows.append({"member": member_name(m), "h": h, "n_blend": len(b),
                             "blend_RMSE": float(np.sqrt(((b.true_price - b.pred_price) ** 2).mean()))})
    if rows:
        print(pd.DataFrame(rows).pivot(index="member", columns="h", values="blend_RMSE").round(3).to_string())


if __name__ == "__main__":
    main()
