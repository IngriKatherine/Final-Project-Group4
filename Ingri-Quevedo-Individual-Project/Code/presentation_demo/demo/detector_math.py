"""How the ship detector was built: the panel behind the "training and math" toggle of the live demo.

Every number is read from the training run (Code/input_models/satellite/weights/*/metrics.json and
history.csv) or from the network itself; the equations are those of torchvision's Faster R-CNN
(models/detection: rpn.py, roi_heads.py, _utils.BoxCoder) with the settings of s04_train_detector.py and
config_satellite.yaml. Notation follows Hagan & Jafari, Neural Network Design: Deep Learning
(p input, n net input, a = f(n) layer output, W weights, b bias, F(x) performance index, s sensitivity,
alpha learning rate, gamma momentum coefficient).
"""
from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Parameters per part of the network (counted on the trained model: 43,256,153 in total).
PARAMS = [("ResNet-50 backbone", 23_508_032), ("Feature pyramid (FPN)", 3_346_432),
          ("Region proposal network (RPN)", 1_184_015), ("Box head (4 conv + 1 fully connected)", 15_207_424),
          ("Output layer (ship / background + box)", 10_250)]


def _stage_rows(metrics: dict) -> list[dict]:
    names = {"ai2_coco": "1. Ai2 vessels (worldwide)", "hormuz_ft": "2. Hormuz chips (fine-tuning)"}
    rows = []
    for run, m in metrics.items():
        a = m["args"]
        it = m["n_train"] // a["batch_size"]
        K = a["epochs"] * it
        rows.append({"Stage": names.get(run, run),
                     "Initial weights": "COCO detector (torchvision)" if not a.get("init") else "best epoch of stage 1",
                     "Training chips": m["n_train"], "Validation chips": m["n_val"],
                     "Minibatch": a["batch_size"], "Iterations / epoch": it, "Epochs": a["epochs"],
                     "Iterations K": K, "Warm-up K_w": min(500, max(1, K // 10)),
                     "alpha_0": a["lr"], "Best epoch": m.get("best_epoch")})
    return rows


def render(metrics: dict, histories: dict[str, pd.DataFrame | None], theme=None):
    """metrics: {run: metrics.json}, histories: {run: history.csv as DataFrame}."""
    st.caption("Faster R-CNN (Ren et al., 2015) with a ResNet-50 + feature-pyramid backbone, torchvision's "
               "improved \"v2\" version, trained by transfer learning in two stages. Code: "
               "Code/input_models/satellite/s04_train_detector.py and hormuz/detector.py.")
    tabs = st.tabs(["1 · Data and set-up", "2 · Feedforward", "3 · Performance index",
                    "4 · Backpropagation and SGD", "5 · Training curves and results", "6 · From boxes to barrels"])

    # ------------------------------------------------------------------ 1. data ---
    with tabs[0]:
        st.markdown("**Training examples.** 512 × 512 Sentinel-2 chips (10 m pixels, red-green-blue, reflectance "
                    "0-0.25 stored as 0-255). Each ship is labelled by a box. Ai2's labels are points (the vessel "
                    "centre), so they become 20 × 20 px squares; that is also why a detection counts as correct "
                    "when its centre is within 10 px (100 m) of a label, not by box overlap.")
        if metrics:
            st.dataframe(pd.DataFrame(_stage_rows(metrics)), hide_index=True, width="stretch")
        st.markdown(
            "- **Stage 1:** start from the whole detector trained on COCO (everyday photos), replace the 91-class "
            "output layer by a 2-class one (background, ship), train on 15,000 Ai2 chips from oceans worldwide.\n"
            "- **Stage 2:** start from stage 1's best epoch and fine-tune on 300 chips of the strait. Their labels "
            "are stage 1's boxes (pre-annotations), not hand-corrected, so the Hormuz scores measure agreement "
            "with stage 1. Chips are split **by date** (whole images go to one split), so the test chips come "
            "from days the network never saw.\n"
            "- **Augmentation** (training only; ships have no preferred heading and nadir images have no "
            "up/down): horizontal and vertical flips, 90° rotations (boxes moved with the image), contrast "
            "× U(0.8, 1.25), brightness + U(−0.05, 0.05), gamma U(0.8, 1.25), Gaussian noise σ = 0.01 on 30% "
            "of chips.\n"
            "- **All five backbone stages are trained** (none frozen); batch normalisation layers update too.")
        st.dataframe(pd.DataFrame(PARAMS, columns=["Part", "Weights and biases"]).assign(
            Share=lambda d: d["Weights and biases"] / d["Weights and biases"].sum()).style.format(
            {"Weights and biases": "{:,}", "Share": "{:.1%}"}), hide_index=True, width="stretch")

    # ------------------------------------------------------------- 2. feedforward ---
    with tabs[1]:
        st.markdown("**(a) Input.** A chip $\\mathbf{p}\\in\\{0,\\dots,255\\}^{3\\times512\\times512}$ is scaled "
                    "and normalised per colour channel $c$, then enlarged to 800 × 800 (bilinear) so that ships "
                    "of 2-35 px cover more pixels:")
        st.latex(r"\tilde p_c=\frac{p_c/255-\mu_c}{\sigma_c},\qquad \mu=(0.485,\,0.456,\,0.406),\;"
                 r"\sigma=(0.229,\,0.224,\,0.225)")
        st.markdown("**(b) Convolution layers** (backbone, pyramid and box head). Layer $m$ convolves the "
                    "previous layer's feature maps, normalises them and applies the transfer function:")
        st.latex(r"\mathbf{n}^m=\mathbf{W}^m * \mathbf{a}^{m-1}+\mathbf{b}^m,\qquad "
                 r"\mathbf{a}^m=f^m\!\big(\mathrm{BN}(\mathbf{n}^m)\big),\qquad f(n)=\max(0,n)\;(\text{ReLU})")
        st.latex(r"\mathrm{BN}(n)=\gamma_{bn}\,\frac{n-\mu_B}{\sqrt{\sigma_B^2+\epsilon}}+\beta_{bn}"
                 r"\quad(\mu_B,\sigma_B^2:\text{ minibatch statistics in training, running averages in use})")
        st.markdown("**(c) ResNet-50 backbone.** 16 bottleneck blocks (1×1 → 3×3 → 1×1 convolutions) with a "
                    "skip connection, $\\mathbf{a}^{out}=f\\big(\\mathcal{F}(\\mathbf{a}^{in})+\\mathbf{S}\\,"
                    "\\mathbf{a}^{in}\\big)$, grouped in four stages whose outputs $C_2,\\dots,C_5$ are 4, 8, 16 and "
                    "32 times smaller than the input (200², 100², 50², 25² positions for an 800 px chip).")
        st.markdown("**(d) Feature pyramid (FPN).** Gives every scale the meaning of the deepest layer: "
                    "top-down, each level adds the up-sampled level above, then a 3×3 convolution; "
                    "256 channels on every level, plus $P_6$ by max-pooling $P_5$.")
        st.latex(r"P_5=\mathbf{W}^{1\times1}_5*C_5,\qquad P_\ell=\mathbf{W}^{1\times1}_\ell*C_\ell+"
                 r"\mathrm{Up}_2(P_{\ell+1}),\qquad P_\ell\leftarrow\mathbf{W}^{3\times3}_\ell*P_\ell")
        st.markdown("**(e) Region proposal network.** At every position of level $P_\\ell$ there are 3 *anchor* "
                    "boxes of side $s_\\ell\\in\\{16,32,64,128,256\\}$ px (smaller than torchvision's default "
                    "32-512, because ships are small) and aspect ratios ½, 1, 2. Two 3×3 conv layers + ReLU, then "
                    "two 1×1 output layers give, per anchor $a$, an objectness logit $o_a$ and four box "
                    "corrections $\\mathbf{t}_a$:")
        st.latex(r"\Pr(\text{object})=\sigma(o_a)=\frac{1}{1+e^{-o_a}},\qquad "
                 r"\hat x=x_a+t_x w_a,\;\hat y=y_a+t_y h_a,\;\hat w=w_a e^{t_w},\;\hat h=h_a e^{t_h}")
        st.markdown("Per level the 2,000 most likely boxes are kept, overlapping ones removed by non-maximum "
                    "suppression (NMS, IoU > 0.7), and the best 1,000 proposals (2,000 in training) go on.")
        st.markdown("**(f) RoIAlign + box head.** Each proposal is cut out of the pyramid level that fits its size, "
                    "$k=\\lfloor 4+\\log_2(\\sqrt{wh}/224)\\rfloor$ clipped to 2-5, as a 7 × 7 × 256 grid sampled "
                    "bilinearly; then four 3×3 conv layers (BN, ReLU), flatten (12,544 values) and one fully "
                    "connected layer of 1,024 ReLU neurons, $\\mathbf{a}=f(\\mathbf{W}\\mathbf{q}+\\mathbf{b})$.")
        st.markdown("**(g) Output layer.** Two linear layers on $\\mathbf{a}$: class scores "
                    "$\\mathbf{z}\\in\\mathbb{R}^2$ with a softmax, and box corrections for the ship class "
                    "(weighted by 10, 10, 5, 5):")
        st.latex(r"\hat s=\frac{e^{z_{ship}}}{e^{z_{bg}}+e^{z_{ship}}},\qquad "
                 r"\mathbf{d}=\mathbf{W}_d\mathbf{a}+\mathbf{b}_d,\quad "
                 r"\hat x=x_r+\tfrac{d_x}{10}w_r,\;\hat w=w_r\,e^{d_w/5}\;\dots")
        st.markdown("**(h) Detections.** Boxes with $\\hat s<0.05$ are dropped, NMS at IoU 0.5, at most 300 per "
                    "chip. A ship is kept when $\\hat s$ is at least the threshold: 0.5 in the pipeline run, 0.8 by "
                    "default in this demo (best F1 on the validation chips; the slider changes it), and "
                    "boxes from overlapping 512-px tiles (stride 448) are merged by NMS at IoU 0.3.")

    # ------------------------------------------------------- 3. performance index ---
    with tabs[2]:
        st.markdown("The network is trained by minimising **one performance index**, the sum of four terms: "
                    "two for the proposal network and two for the box head.")
        st.latex(r"F(\mathbf{x})=F_{obj}+F_{rpn\text{-}box}+F_{cls}+F_{box}")
        st.markdown("**Targets.** An anchor (or proposal) gets the label *ship* if its box overlaps a labelled ship "
                    "enough (intersection over union, IoU), *background* if it overlaps too little, and is ignored "
                    "in between. Box targets are the corrections that would move it exactly onto the ship:")
        st.latex(r"t^*_x=\frac{x^*-x_a}{w_a},\quad t^*_y=\frac{y^*-y_a}{h_a},\quad "
                 r"t^*_w=\ln\frac{w^*}{w_a},\quad t^*_h=\ln\frac{h^*}{h_a}")
        st.markdown("**Proposal network**: per chip a random sample $S_a$ of 256 anchors, at most half of them "
                    "positive (IoU ≥ 0.7, or the best anchor of each ship; negatives IoU < 0.3). "
                    "Cross-entropy for *object or not*, smooth-L1 on the box corrections of the positives $S_a^+$:")
        st.latex(r"F_{obj}=-\frac{1}{|S_a|}\sum_{i\in S_a}\Big[y_i\ln\sigma(o_i)+(1-y_i)\ln\big(1-\sigma(o_i)\big)\Big]")
        st.latex(r"F_{rpn\text{-}box}=\frac{1}{|S_a|}\sum_{i\in S_a^+}\;\sum_{j\in\{x,y,w,h\}}\ell_\beta\big(t_{ij}-t^*_{ij}\big)")
        st.markdown("**Box head**: per chip a sample $S_r$ of 512 proposals, at most 25% positive (IoU ≥ 0.5). "
                    "Softmax cross-entropy over {background, ship}, smooth-L1 on the corrections of the positives:")
        st.latex(r"F_{cls}=-\frac{1}{|S_r|}\sum_{r\in S_r}\ln\frac{e^{z_{r,c_r}}}{\sum_c e^{z_{r,c}}},\qquad "
                 r"F_{box}=\frac{1}{|S_r|}\sum_{r\in S_r^+}\sum_{j}\ell_\beta\big(d_{rj}-w_j t^*_{rj}\big),\;"
                 r"\mathbf{w}=(10,10,5,5)")
        st.latex(r"\ell_\beta(e)=\begin{cases}\dfrac{e^2}{2\beta}, & |e|<\beta\\[4pt] |e|-\dfrac{\beta}{2}, "
                 r"& \text{otherwise}\end{cases}\qquad\beta=\tfrac19")
        st.markdown("Smooth-L1 is quadratic for small errors (like the mean squared error) and linear for large "
                    "ones, so a few badly placed boxes cannot dominate the gradient. With a minibatch of 8 chips the "
                    "samples of all 8 are pooled, so $F$ is an average over the minibatch.")
        st.info("**Training index vs. selection index.** $F(\\mathbf{x})$ is what backpropagation minimises. To pick "
                "the epoch to keep we use what the supply series needs, on the validation chips: **average "
                "precision (AP)** of the detections, a detection being correct when its centre is within 10 px "
                "(100 m) of a label; precision, recall, F1 and the error in the number of ships per chip are "
                "reported next to it.", icon=":material/rule:")

    # ------------------------------------------------- 4. backpropagation and SGD ---
    with tabs[3]:
        st.markdown("**Gradient by backpropagation.** The chain rule runs backwards from $F$ through every layer. "
                    "With the sensitivity $\\mathbf{s}^m\\equiv\\partial F/\\partial\\mathbf{n}^m$:")
        st.latex(r"\mathbf{s}^m=\dot{\mathbf{F}}^m(\mathbf{n}^m)\,(\mathbf{W}^{m+1})^{\!T}\,\mathbf{s}^{m+1}"
                 r"\qquad\text{(fully connected)},\qquad "
                 r"\frac{\partial F}{\partial \mathbf{W}^m}=\mathbf{s}^m(\mathbf{a}^{m-1})^T,\quad "
                 r"\frac{\partial F}{\partial \mathbf{b}^m}=\mathbf{s}^m")
        st.latex(r"\mathbf{s}^m=f'(\mathbf{n}^m)\odot\big(\mathrm{rot}_{180}(\mathbf{W}^{m+1}) "
                 r"\ast_{full}\mathbf{s}^{m+1}\big)\qquad\text{(convolution)},\qquad "
                 r"\frac{\partial F}{\partial \mathbf{W}^m}=\mathbf{a}^{m-1}\star\mathbf{s}^m,\quad "
                 r"\frac{\partial F}{\partial b^m}=\textstyle\sum_{\text{positions}}s^m")
        st.markdown("$f'(n)=1$ for $n>0$ and 0 otherwise (ReLU). A skip connection adds its gradient to the "
                    "block's, batch normalisation and RoIAlign pass gradients through their (bilinear) weights, "
                    "and the proposal boxes themselves are treated as constants (no gradient through NMS). "
                    "PyTorch's automatic differentiation (reverse mode) computes all of this.")
        st.markdown("**Weight update: minibatch stochastic gradient descent with momentum** "
                    "(`torch.optim.SGD`), with weight decay (L2 regularisation) and gradient clipping:")
        st.latex(r"\mathbf{g}_k=\nabla F(\mathbf{x}_k)\cdot\min\!\Big(1,\frac{10}{\|\nabla F(\mathbf{x}_k)\|}\Big)"
                 r"+\lambda\mathbf{x}_k,\qquad \lambda=10^{-4}")
        st.latex(r"\mathbf{v}_{k+1}=\gamma\,\mathbf{v}_k+\mathbf{g}_k,\qquad "
                 r"\mathbf{x}_{k+1}=\mathbf{x}_k-\alpha_k\,\mathbf{v}_{k+1},\qquad \gamma=0.9")
        st.markdown("**Learning rate**: linear warm-up for $K_w$ iterations, then cosine decay to 0 at the last "
                    "iteration $K$ (values per stage in tab 1; $\\alpha_0$ = 0.01 for stage 1, 0.003 for stage 2):")
        st.latex(r"\alpha_k=\begin{cases}\alpha_0\,\dfrac{k+1}{K_w}, & k<K_w\\[6pt]"
                 r"\alpha_0\cdot\tfrac12\Big[1+\cos\Big(\pi\,\dfrac{k-K_w}{K-K_w}\Big)\Big], & k\ge K_w\end{cases}")
        k = list(range(0, 11250, 50))
        a = [0.01 * (i + 1) / 500 if i < 500 else 0.01 * 0.5 * (1 + math.cos(math.pi * (i - 500) / (11250 - 500)))
             for i in k]
        fig = go.Figure(go.Scatter(x=k, y=a, mode="lines", line=dict(color="#A85D0C")))
        fig.update_layout(height=200, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="iteration k (stage 1)",
                          yaxis_title="α_k", plot_bgcolor="#FFFFFF", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})
        st.markdown("**Mixed precision** on the GPU: the forward and backward passes run in 16-bit floats; the loss "
                    "is multiplied by a scale $S$ before backpropagation so small gradients do not underflow, and "
                    "the gradients are divided by $S$ again before clipping (`torch.amp.GradScaler`; a step with "
                    "an overflow is skipped and $S$ halved).\n\n"
                    "**Stopping**: fixed number of epochs; the weights of the epoch with the best validation AP are "
                    "kept (`best.pt`), which works like early stopping.")

    # ---------------------------------------------------- 5. curves and results ---
    with tabs[4]:
        cols = st.columns(len(histories) or 1)
        for col, (run, h) in zip(cols, histories.items()):
            with col:
                if h is None:
                    st.caption(f"{run}: no history.csv")
                    continue
                fig = go.Figure()
                for c, name in [("train_total", "F(x) total"), ("train_loss_classifier", "F_cls"),
                                ("train_loss_box_reg", "F_box"), ("train_loss_objectness", "F_obj"),
                                ("train_loss_rpn_box_reg", "F_rpn-box")]:
                    if c in h:
                        fig.add_trace(go.Scatter(x=h.epoch, y=h[c], name=name, mode="lines+markers",
                                                 marker=dict(size=4)))
                fig.add_trace(go.Scatter(x=h.epoch, y=h.val_ap, name="validation AP", yaxis="y2",
                                         line=dict(color="#15212B", dash="dot")))
                fig.update_layout(title=dict(text={"ai2_coco": "Stage 1: Ai2", "hormuz_ft": "Stage 2: Hormuz"}
                                             .get(run, run), font=dict(size=13)),
                                  height=300, margin=dict(l=10, r=10, t=40, b=10), xaxis_title="epoch",
                                  yaxis=dict(title="training loss (mean per epoch)", type="log"),
                                  yaxis2=dict(title="AP", overlaying="y", side="right", range=[0, 1]),
                                  legend=dict(orientation="h", y=-0.3, font=dict(size=10)),
                                  plot_bgcolor="#FFFFFF", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})
        rows = []
        for run, m in metrics.items():
            for split in ("val", "test"):
                if split in m:
                    v = m[split]
                    rows.append({"Stage": run, "Split": split, "Chips": v["n_images"], "Ships": v["n_gt"],
                                 "AP": v["ap"], "Precision": v["precision"], "Recall": v["recall"], "F1": v["f1"],
                                 "Count error / chip": v["count_mae"], "Count bias / chip": v["count_bias"]})
        if rows:
            st.dataframe(pd.DataFrame(rows).style.format(precision=3), hide_index=True, width="stretch")
        st.caption("Scores at score threshold 0.5. The test chips (stage 2) were scored once, after training. "
                   "Recall is high and precision lower: the detector rarely misses a ship but also marks some "
                   "wakes, small boats and bright waves; the size filter (≥ 150 m) removes most of those from the "
                   "supply series.")

    # --------------------------------------------------------- 6. boxes to barrels ---
    with tabs[5]:
        st.markdown("The detector gives *where* the ships are. Their size comes from the near-infrared band, "
                    "where a hull is much brighter than water: pixels brighter than the local water median + 4 "
                    "robust standard deviations, the blob under the box, and its principal axes "
                    "(for a bar of length $L$ the variance along it is $L^2/12$):")
        st.latex(r"L=10\,\text{m}\cdot\sqrt{12\,\lambda_1+1},\qquad "
                 r"\text{DWT}=300{,}000\,\text{t}\cdot\Big(\frac{L}{330\,\text{m}}\Big)^{3.3},\qquad "
                 r"\text{barrels}=7.33\cdot\text{DWT}")
        st.markdown("Ships ≥ 150 m count as tanker-size (Aframax, Suezmax, VLCC; also large container and LNG "
                    "ships), 60-150 m medium, < 60 m small. The supply series (s06-s07) adds up the tanker-size "
                    "capacity in the transit lanes per image and converts it to million barrels per day with a "
                    "factor fitted on 2023-2025 AIS data. The factor matches the average level only: week by week "
                    "the satellite flow is uncorrelated with AIS (r = −0.13), though both show the 2026 closure.")
