"""
24_rnn_cnn_feature.py  -  LSTM / GRU with and without the image-CNN input (original pipeline; owner: image CNN)

For every model, feature set, horizon and seed of config.yaml (experiments), train two
networks on IDENTICAL samples, the same split, scalers fit on train rows, and settings
as 04_train_rnn.py:

    base : the feature set as in 06_run_experiments.py
    cnn  : the same inputs + CNN_UP, the walk-forward image-CNN P(up) for the same horizon
           (22_image_cnn_feature.py; last chart dated on or before day t)

Rows before the first CNN value are dropped from BOTH versions, so any difference comes
from the CNN input alone. The cnn version also predicts with CNN_UP set to its training
mean, to measure how much the network relies on it. With --shap, gradient SHAP (as in
05_shap_analysis.py) ranks CNN_UP among the inputs of the "all + CNN" LSTM.

Outputs (stem = {model}_{features}_{base|cnn}_h{h}_s{seed}), under results/cnn_feature/rnn/
  predictions/{stem}.csv     incl. pred_price_nocnn for the cnn version
  runs/{stem}.json, models/{stem}.pt
  tables/metrics.csv, tests.csv, shap_rank.csv, summary.md

Usage
  python 22_image_cnn_feature.py               # once: the feature file
  python 24_rnn_cnn_feature.py
  python 24_rnn_cnn_feature.py --models lstm --features all shap_selected --horizons 1
  python 24_rnn_cnn_feature.py --eval-only --shap
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd
import torch

from oilfc.cnn_feature import COLUMN, build_datasets_cnn, cnn_on_calendar, load_cnn_prob
from oilfc.cra_metrics import holm
from oilfc.data import load_levels, predictions_frame, to_price, torch_loader
from oilfc.direction import direction_metrics, sign_forecast
from oilfc.metrics import all_metrics, clark_west, diebold_mariano, oos_r2
from oilfc.models import RNNForecaster, build_model, count_parameters
from oilfc.train import predict, train_model
from oilfc.utils import get_device, load_json, load_config, override, path, save_json, set_seed

VARIANTS = ("base", "cnn")


def out(cfg, sub, name):
    f = path(cfg, "results_dir", "cnn_feature", "rnn", sub, name)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def inputs(cfg, levels, prob, h):
    """CNN series on the levels calendar and the first date where it exists."""
    cnn = cnn_on_calendar(cfg, h, levels.index, prob)
    return cnn, cnn.first_valid_index()


def run_one(cfg, levels, cnn, start, m, fs, h, seed, variant, force):
    stem = f"{m}_{fs}_{variant}_h{h}_s{seed}"
    summ_f, pred_f = out(cfg, "runs", f"{stem}.json"), out(cfg, "predictions", f"{stem}.csv")
    if summ_f.exists() and pred_f.exists() and not force:
        return
    rcfg = override(cfg, **{"model.type": m})
    set_seed(seed)
    device = get_device()
    prep = build_datasets_cnn(rcfg, fs, h, cnn if variant == "cnn" else None, start=start, levels=levels)
    tr, va, te = prep.splits["train"], prep.splits["val"], prep.splits["test"]
    t = rcfg["training"]
    model = build_model(rcfg, n_features=len(prep.feature_names))
    model, history = train_model(model, torch_loader(tr, t["batch_size"], shuffle=True, num_workers=t["num_workers"]),
                                 torch_loader(va, t["batch_size"], shuffle=False), rcfg, device, verbose=False)
    tf = rcfg["framing"]["target_transform"]
    price = lambda X, s: to_price(prep.inverse_y(predict(model, X, device)), s.base_price, tf)
    preds = predictions_frame(te, price(te.X, te))
    val_price = price(va.X, va)
    extra = {}
    if variant == "cnn":
        X0 = te.X.copy(); X0[:, :, -1] = 0.0          # CNN_UP is the last column; 0 = its training mean
        V0 = va.X.copy(); V0[:, :, -1] = 0.0
        preds["pred_price_nocnn"] = price(X0, te)
        extra["val_nocnn"] = all_metrics(va.true_price, price(V0, va), va.base_price)
    preds.to_csv(pred_f, index=False)
    torch.save({"state_dict": model.state_dict(), "model_cfg": rcfg["model"], "feature_names": prep.feature_names,
                "lookback": prep.lookback, "horizon": h, "start": str(start)}, out(cfg, "models", f"{stem}.pt"))
    summary = {"run": stem, "model": m, "features": fs, "variant": variant, "horizon": h, "seed": seed,
               "start": str(start.date()), "feature_names": prep.feature_names, "n_params": count_parameters(model),
               "n": {k: len(s.y) for k, s in prep.splits.items()}, "history": history,
               "val": all_metrics(va.true_price, val_price, va.base_price),
               "test": all_metrics(te.true_price, preds.pred_price, te.base_price), **extra}
    save_json(summary, summ_f)
    v0 = f"  (CNN masked {extra['val_nocnn']['RMSE']:.3f})" if extra else ""
    print(f"   {stem}: epochs {history['epochs_run']:3d}  val RMSE {summary['val']['RMSE']:.3f}{v0}  "
          f"test RMSE {summary['test']['RMSE']:.3f}", flush=True)


def seed_mean(cfg, m, fs, variant, h, seeds) -> pd.DataFrame:
    fr = [pd.read_csv(out(cfg, "predictions", f"{m}_{fs}_{variant}_h{h}_s{s}.csv"), parse_dates=["origin_date", "target_date"])
          for s in seeds]
    avg = fr[0].copy()
    for c in ("pred_price", "pred_price_nocnn"):
        if c in avg:
            avg[c] = np.mean([f[c].values for f in fr], axis=0)
    return avg


def evaluate(cfg, models, feature_sets, horizons, seeds):
    rows, tests = [], []
    for h, m, fs in itertools.product(horizons, models, feature_sets):
        b, c = (seed_mean(cfg, m, fs, v, h, seeds) for v in VARIANTS)
        assert b.origin_date.equals(c.origin_date), f"{m}/{fs}/h{h}: versions do not share test origins"
        y, base = c.true_price.values, c.base_price.values
        keep = y != base                                              # direction: drop zero-change (holiday) days
        fc = {"base": b.pred_price.values, "cnn": c.pred_price.values,
              "cnn, CNN masked": c.pred_price_nocnn.values, "random walk": base}
        for name, p in fc.items():
            d = direction_metrics((y >= base)[keep].astype(int), sign_forecast(p, base)[keep]) if name != "random walk" else {}
            rows.append({"horizon": h, "model": m.upper(), "features": fs, "version": name, "n": len(y),
                         **all_metrics(y, p, base), "R2_oos_vs_RW": oos_r2(y, p, base),
                         "DirAcc_no_ties": d.get("Acc", np.nan), "PT_p": d.get("PT_p", np.nan)})
        tests.append({"horizon": h, "model": m.upper(), "features": fs, "test": "cnn vs base",
                      **diebold_mariano(y, fc["cnn"], fc["base"], h=h), **clark_west(y, fc["base"], fc["cnn"], h=h)})
        tests.append({"horizon": h, "model": m.upper(), "features": fs, "test": "cnn vs CNN masked",
                      **diebold_mariano(y, fc["cnn"], fc["cnn, CNN masked"], h=h)})
    metrics, tests = pd.DataFrame(rows), pd.DataFrame(tests)
    k = tests.test == "cnn vs base"
    tests.loc[k, "p_holm"] = holm(tests.loc[k, "p_value"].values)   # family: every (model, feature set, horizon)
    return metrics, tests


def shap_rank(cfg, levels, prob, horizons, seeds, n_bg=200, n_ex=300):
    """Gradient SHAP on the 'all + CNN' LSTM: where does CNN_UP rank among the inputs?"""
    import shap

    rows, rng = [], np.random.default_rng(cfg.get("seed", 0))
    for h in horizons:
        cnn, start = inputs(cfg, levels, prob, h)
        prep = build_datasets_cnn(override(cfg, **{"model.type": "lstm"}), "all", h, cnn, start=start, levels=levels)
        tr, va = prep.splits["train"], prep.splits["val"]
        bg = torch.from_numpy(tr.X[rng.choice(len(tr.X), min(n_bg, len(tr.X)), replace=False)])
        ex = torch.from_numpy(va.X[rng.choice(len(va.X), min(n_ex, len(va.X)), replace=False)])
        imp = []
        for s in seeds:
            ck = torch.load(out(cfg, "models", f"lstm_all_cnn_h{h}_s{s}.pt"), map_location="cpu", weights_only=False)
            mc = ck["model_cfg"]
            net = RNNForecaster(len(ck["feature_names"]), "lstm", mc["hidden_size"], mc["num_layers"], mc["dropout"],
                                mc.get("bidirectional", False))
            net.load_state_dict(ck["state_dict"]); net.eval()
            sv = np.asarray(shap.GradientExplainer(_TwoD(net), bg).shap_values(ex))
            sv = sv.reshape(len(ex), prep.lookback, len(prep.feature_names))
            imp.append(np.abs(sv).mean(axis=(0, 1)))
        imp = pd.Series(np.mean(imp, axis=0), index=prep.feature_names)
        for f, v in imp.items():
            rows.append({"horizon": h, "feature": f, "mean_abs_shap": v, "share": v / imp.sum(),
                         "rank": int(imp.rank(ascending=False)[f]), "n_features": len(imp)})
    return pd.DataFrame(rows)


class _TwoD(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x).unsqueeze(-1)


def main():
    cfg = load_config()
    e = cfg["experiments"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=e["models"])
    ap.add_argument("--features", nargs="+", default=e["feature_sets"])
    ap.add_argument("--horizons", nargs="+", type=int, default=cfg["framing"]["horizons"])
    ap.add_argument("--seeds", nargs="+", type=int, default=e["seeds"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--shap", action="store_true", help="rank CNN_UP with gradient SHAP (needs the lstm/all runs)")
    args = ap.parse_args()

    levels = load_levels(cfg)
    prob = load_cnn_prob(cfg)
    if not args.eval_only:
        grid = list(itertools.product(args.horizons, args.models, args.features, args.seeds, VARIANTS))
        for h in args.horizons:
            cnn, start = inputs(cfg, levels, prob, h)
            print(f"h={h}: CNN_UP from {start.date()} (levels start {levels.index[0].date()}); both versions start there")
        for i, (h, m, fs, s, v) in enumerate(grid, 1):
            cnn, start = inputs(cfg, levels, prob, h)
            print(f"[{i}/{len(grid)}]", end="")
            run_one(cfg, levels, cnn, start, m, fs, h, s, v, args.force)

    metrics, tests = evaluate(cfg, args.models, args.features, args.horizons, args.seeds)
    metrics.to_csv(out(cfg, "tables", "metrics.csv"), index=False)
    tests.to_csv(out(cfg, "tables", "tests.csv"), index=False)
    md = [metrics.round(4).to_markdown(index=False), tests.round(4).to_markdown(index=False)]
    if args.shap:
        sr = shap_rank(cfg, levels, prob, args.horizons, args.seeds)
        sr.to_csv(out(cfg, "tables", "shap_rank.csv"), index=False)
        md.append(sr[sr.feature == COLUMN].round(4).to_markdown(index=False))
        print(sr[sr.feature == COLUMN].round(4).to_string(index=False))
    with open(out(cfg, "tables", "summary.md"), "w") as f:
        f.write("\n\n".join(md) + "\n")
    pd.set_option("display.width", 250)
    show = ["horizon", "model", "features", "version", "RMSE", "R2_oos_vs_RW", "DirAcc_no_ties"]
    print(metrics[show].round(4).to_string(index=False))
    print(tests[["horizon", "model", "features", "test", "DM", "p_value", "p_holm", "CW", "CW_p_value"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
