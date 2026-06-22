import marimo

__generated_with = "0.23.10"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    from pathlib import Path

    return Path, mo, pd


@app.cell
def _(Path, pd):
    DATA = Path("notebooks/data/ppo_cartpole_study.csv")
    df = pd.read_csv(DATA)

    PARAMS = ["clip_epsilon", "gae_lambda", "entropy_coeff", "critic_coeff"]
    PARAM_LABELS = {
        "clip_epsilon":  "Clip ε",
        "gae_lambda":    "GAE λ",
        "entropy_coeff": "Entropy Coeff",
        "critic_coeff":  "Critic Coeff",
    }
    DEFAULTS = {
        "clip_epsilon": 0.2,
        "gae_lambda": 0.95,
        "entropy_coeff": 0.0,
        "critic_coeff": 1.0,
    }
    METRICS = {
        "eval_return_mean":     "Eval Return (mean)",
        "eval_return_std":      "Eval Return (std)",
        "train_loss_objective": "Loss — Objective",
        "train_loss_critic":    "Loss — Critic",
        "train_loss_entropy":    "Loss — Entropy",
    }
    return DEFAULTS, PARAMS, PARAM_LABELS, df


@app.cell
def _(mo):
    mo.md(r"""
    # PPO Hyperparameter Study

    **CartPole-v1 · ClipPPOLoss · One-at-a-time sweep**

    Shared backbone (MLP) with two heads: actor logits → `OneHotCategorical`,
    value head → scalar V(s). Trained with clipped PPO surrogate + GAE.

    **Fixed settings:** 30K frames · 4 parallel envs · `frames_per_batch=1024` ·
    `mini_batch_size=64` · `num_epochs=4` · eval every 5,120 frames · 10 eval episodes.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## PPO Loss (clip variant)

    $$\mathcal{L}^{\text{CLIP}} = -\mathbb{E}\!\left[
      \min\!\big(r_t \hat{A}_t,\;
      \text{clip}(r_t, 1{-}\varepsilon, 1{+}\varepsilon)\, \hat{A}_t\big)
    \right]$$

    $$\mathcal{L} = \mathcal{L}^{\text{CLIP}}
      + c_v \, \mathcal{L}^{\text{VF}}
      + c_{\text{ent}} \, \mathcal{H}[\pi]$$

    - $r_t = \exp(\log \pi_\theta - \log \pi_{\theta_{\text{old}}})$ — importance ratio
    - $\hat{A}_t$ — GAE advantage, $\lambda$ controls bias/variance tradeoff
    - $\varepsilon$ clips the ratio → trust region
    - $c_v$ balances value-function learning
    - $c_{\text{ent}}$ encourages exploration
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Raw Data & Chart Builder

    Click the **chart builder** button (bottom-left of the table below) to
    explore the data interactively — pick X, Y, color, mark type, and marimo
    generates Altair/Vega-Lite code you can paste into a new cell.

    No Altair import needed; the chart builder is built into marimo.
    """)
    return


@app.cell
def _(df, mo):
    mo.ui.table(df, page_size=15)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Summary Grid — Final Eval Return across all parameters
    """)
    return


@app.cell
def _(DEFAULTS, PARAMS, PARAM_LABELS, alt, df, mo, pd):
    _all_final = []
    for p in PARAMS:
        _sub = df[(df["param_name"] == p) & (df["eval_return_mean"].notna())]
        _f = _sub.groupby(["param_value", "seed"])["eval_return_mean"].last().reset_index()
        _a = _f.groupby("param_value")["eval_return_mean"].agg(["mean", "std"]).reset_index()
        _a["param"] = PARAM_LABELS[p]
        _a["param_value_str"] = _a["param_value"].astype(str)
        _a["is_default"] = _a["param_value"] == DEFAULTS[p]
        _all_final.append(_a)
    combined = pd.concat(_all_final, ignore_index=True)

    grid = (
        alt.Chart(combined, height=400)
        .mark_bar()
        .encode(
            x=alt.X("param_value_str:N", title=""),
            y=alt.Y("mean:Q", title="Final Eval Return"),
            color=alt.Color(
                "is_default:N",
                legend=None,
                scale=alt.Scale(domain=[True, False], range=["#C44E52", "#4C72B0"]),
            ),
            column=alt.Column("param:N", title="", sort=PARAMS),
            tooltip=["param", "param_value_str", "mean", "std"],
        )
        .properties(title="Final Eval Return across all hyperparameters")
    )
    grid_chart = mo.ui.altair_chart(grid)
    grid_chart
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Key Takeaways

    1. **Clip ε**: Smaller ε (0.1) performs best on CartPole — tighter trust
       region leads to more stable learning. Larger ε (0.3–0.4) allows too-large
       updates and destabilises training.

    2. **GAE λ**: Higher λ (0.99) reduces bias and works well on CartPole's
       short episodes. Lower λ (0.8) adds bias that hurts early learning.

    3. **Entropy coefficient**: On CartPole, exploration bonus is **not
       helpful** — the default 0.0 is best. High entropy (0.5) significantly
       hurts final performance.

    4. **Critic coefficient**: Moderate values (0.5–1.0) work well. Very low
       (0.1) under-weights the value loss; very high (2.0) can overfit the
       critic at the expense of policy quality.

    > **Note:** These are **CartPole-specific** findings. Atari (e.g. Breakout)
    > benefits from non-zero entropy (0.01) and lower critic coefficient (0.5).
    """)
    return


if __name__ == "__main__":
    app.run()
