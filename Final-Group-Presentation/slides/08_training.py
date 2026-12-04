"""Training: the loop, the settings, and the learning curves."""
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import loaders as L
import theme

KEY = "08_training"
theme.header(KEY)

cfg = L.config()
t = cfg["training"]
idx = t["performance_index"]
left, right = st.columns([1, 1.5], gap="large")

with left:
    st.subheader("One training step")
    st.code("""pred = model(x_long, x_short, chart)   # forward pass
loss = masked_mse(pred, y)              # 3 horizons, missing targets masked
loss.backward()                          # backpropagation (through time)
clip_grad_norm_(params, %s)
optimizer.step()                         # gradient-descent update""" % t["grad_clip"], language="python")
    rows = [("Optimizer", f"{t['optimizer'].upper()}, learning rate {t['learning_rate']}, weight decay {t['weight_decay']}"),
            ("Mini-batch", f"{t['batch_size']} windows, shuffled"),
            ("Loss", f"{t['loss'].upper()} on standardised log returns"),
            ("Performance index", f"{L.METRIC_LABELS[idx]} on validation, averaged over horizons"),
            ("Early stopping", f"patience {t['patience']} epochs, max {t['max_epochs']}")]
    st.html('<dl class="spec">' + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows) + "</dl>")

with right:
    st.subheader("Learning curves")
    h = L.training_history()
    if h is None:
        theme.pending("The main model has not been trained yet.", "python -m main_model.train")
    else:
        best = h.loc[h[f"val_{idx}"].idxmax() if idx == "dir_acc" else h[f"val_{idx}"].idxmin()]
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Loss", f"Validation {L.METRIC_LABELS[idx]}"))
        fig.add_trace(go.Scatter(x=h.epoch, y=h.train_loss, name="train", line=dict(color=theme.BLUE)), 1, 1)
        fig.add_trace(go.Scatter(x=h.epoch, y=h.val_loss, name="validation", line=dict(color=theme.ORANGE)), 1, 1)
        for c, col in zip([c for c in h.columns if c.startswith(f"val_{idx}_h")], [theme.AQUA, theme.YELLOW, theme.CRUDE]):
            fig.add_trace(go.Scatter(x=h.epoch, y=h[c], name=c.split("_")[-1], line=dict(color=col, width=1)), 1, 2)
        fig.add_trace(go.Scatter(x=h.epoch, y=h[f"val_{idx}"], name="mean", line=dict(color=theme.INK, width=2)), 1, 2)
        fig.add_vline(x=best.epoch, line=dict(color=theme.MUTED, dash="dash"))
        fig.update_xaxes(title_text="Epoch")
        fig.update_layout(legend=dict(orientation="h", y=-0.2))
        theme.show(fig, height=380)
        theme.figures([(f"{int(best.epoch)}", "best epoch (kept)"),
                       (f"{best[f'val_{idx}']:.3f}", f"validation {L.METRIC_LABELS[idx]}")])

theme.footer(KEY)
