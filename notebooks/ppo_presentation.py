import marimo

__generated_with = "0.23.10"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    from pathlib import Path

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Proximal Policy Optimization

    _Introduction to Deep Reinforcement Learning_

    _Carl Julius Martensen_

    _23/06/2026_
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Relation to "Classic" Optimization - The idea

    Many optimization algorithms tackle the _nonlinear program_

    $$\min_x f(x) \\
    \text{s.t.} \quad g(x) \leq 0$$

    by transforming it into a _quadratic program_

    $$\min_x x^T F x \\
    \text{s.t.} \quad G x \leq 0 \\
    \quad \lvert x - x' \rvert \leq \epsilon $$

    where $F = \partial x^2 f(x)|_{x = x'}$ and $G = \partial x g(x) |_{x = x'}$ .
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Bridge: Trust Region → Clipping

    In policy optimisation, set $x \leftrightarrow \theta$ and $f \leftrightarrow -J(\theta)$.
    **TRPO** (Schulman 2015) formalises the trust-region idea with a KL constraint:

    $$\max_\theta \underbrace{\mathbb{E}_{t}\!\left[\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_\text{old}}(a_t|s_t)} A_t\right]}_{\mathcal{L}(\theta_\text{old},\,\theta)} \quad\text{s.t.}\quad D_\text{KL}\!\left(\pi_{\theta_\text{old}} \,\|\, \pi_\theta\right) \leq \delta$$

    The ratio $r_t(\theta) = \dfrac{\pi_\theta(a_t|s_t)}{\pi_{\theta_\text{old}}(a_t|s_t)}$ is the policy-space analogue of $\|x - x'\|$:
    $r_t = 1$ means the policy is unchanged; $r_t \gg 1$ means that action became much more likely.

    **PPO** (Schulman 2017) swaps the expensive conjugate-gradient KL step for a simple **clip**:

    $$\mathcal{L}^\text{CLIP}(\theta) = \mathbb{E}_t\!\left[\min\!\left(r_t(\theta)\, A_t,\;\operatorname{clip}\!\left(r_t(\theta),\,1-\varepsilon,\,1+\varepsilon\right) A_t\right)\right]$$

    The `min` is a one-sided barrier:
    - $A_t > 0$ (good action): gain is **capped** at $r_t = 1+\varepsilon$ — no incentive to make the action _much_ more likely.
    - $A_t < 0$ (bad action): penalty is **floored** at $r_t = 1-\varepsilon$ — no incentive to keep penalising the action further.

    | Classic QP | TRPO | PPO |
    |---|---|---|
    | $\|x - x'\| \leq \epsilon$ (hard) | $D_\text{KL} \leq \delta$ (hard) | $r_t \in [1-\varepsilon,\,1+\varepsilon]$ (soft) |
    | Quadratic solve | Conjugate gradient | First-order Adam |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Algorithm

    **Initialise** policy $\pi(\cdot|s;\theta)$ and value function $V(s;\phi)$

    **For** each iteration:

    1. Collect $N$ transitions $(s_t, a_t, r_t, s_{t+1})$ using $\pi_{\theta_\text{old}}$

    2. Compute **GAE** advantages and value targets (no gradient):

    $$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t), \qquad
      A_t = \sum_{k=0}^{\infty}(\gamma\lambda)^k \delta_{t+k}, \qquad
      V_t^\text{target} = A_t + V(s_t)$$

    3. **Normalise** advantages over the full rollout: $\hat{A}_t = (A_t - \mu_A)\,/\,(\sigma_A + 10^{-8})$

    4. **For** $K$ epochs, **for** each mini-batch $\mathcal{B}$ (without replacement):

    $$r_t = \exp\!\bigl(\log\pi_\theta(a_t|s_t) - \log\pi_{\theta_\text{old}}(a_t|s_t)\bigr)$$

    $$\mathcal{L} = \underbrace{-\mathbb{E}_\mathcal{B}\!\left[\min\!\left(r_t \hat{A}_t,\;\operatorname{clip}(r_t, 1-\varepsilon, 1+\varepsilon)\hat{A}_t\right)\right]}_{\text{policy}} + c_1\underbrace{\mathbb{E}_\mathcal{B}\!\left[\left(V_\phi(s_t) - V_t^\text{target}\right)^2\right]}_{\text{critic}} - c_2\underbrace{H\!\left[\pi_\theta(\cdot|s_t)\right]}_{\text{entropy}}$$

    $$\theta,\phi \;\leftarrow\; \text{Adam}\!\left(\nabla_{\theta,\phi}\,\mathcal{L}\right)$$

    5. Set $\theta_\text{old} \leftarrow \theta$ and **discard** the rollout data (on-policy)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Implementation

    **Shared backbone.** Actor and critic share a common MLP via TorchRL's `ActorValueOperator`.
    The backbone runs once per forward pass and feeds two separate linear heads:

    ```
    obs  →  [backbone MLP]  →  hidden  →  [actor head]  →  logits  →  OneHotCategorical(a)
                                       →  [value head]  →  V(s)
    ```

    **Factory pattern.** The network is injected as `network(obs_shape, action_dim) → (common, actor_head, value_head)`.
    Default: 2-layer Tanh MLP (`[64, 64]`).
    Atari variant: `make_nature_cnn_ppo_shared` — Nature-CNN backbone followed by a linear head.

    **On-policy buffer.** A `TensorDictReplayBuffer` with `SamplerWithoutReplacement` holds exactly
    one rollout. It is emptied and refilled each iteration; each epoch sees every sample exactly once.

    **GAE + advantage normalisation.** GAE is computed once over the full rollout under `torch.no_grad()`.
    Advantages are normalised over the *entire rollout* before loading the buffer.
    (`ClipPPOLoss` is instantiated with `normalize_advantage=False` — see Caveats.)

    **Loss terms:**

    | Term | TorchRL key | Default coefficient |
    |---|---|---|
    | Clipped surrogate | `loss_objective` | 1.0 |
    | Critic (Smooth L1) | `loss_critic` | `critic_coeff = 1.0` |
    | Entropy bonus | `loss_entropy` | `entropy_coeff = 0.0` |

    **Gradient clipping.** `clip_grad_norm_` with `max_grad_norm = 1.0` is applied before every Adam step.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Caveats

    **Advantage normalisation must happen globally, not per mini-batch.**
    `ClipPPOLoss` is constructed with `normalize_advantage=False`.
    Per-mini-batch normalisation uses a different mean/std for each mini-batch — the advantage
    baseline shifts between batches, distorting which actions are relatively good or bad within the rollout.

    **`functional=False` in `ClipPPOLoss`.**
    `functional=True` enables module functionalisation for meta-RL (higher-order gradients).
    It adds significant overhead and can silently break shared-parameter updates; unnecessary for standard PPO.

    **Action spec unbatching for `ParallelEnv`.**
    `ParallelEnv` embeds the `num_envs` dimension into the spec shape.
    `setup()` strips the batch dims before constructing `ProbabilisticActor`, otherwise the
    distribution shape is wrong and sampling silently produces incorrect actions.

    **Discrete actions only (this implementation).**
    The actor uses `OneHotCategorical`. Continuous PPO requires a different distribution
    (e.g. `TanhNormal`) and a two-headed actor module outputting `loc` and `scale`.

    **No warm-up. `init_random_frames = 0`.**
    Unlike off-policy algorithms (DQN, DDPG), PPO must collect data _with the current policy_
    to compute valid log-probabilities for the ratio $r_t$.
    Random pre-collection gives stale log-probs and produces incorrect $r_t$ values.

    **`vectorized=True` in GAE.**
    Parallelises the advantage computation over the environment batch dimension.
    Required for correctness with `num_envs > 1`; negligible cost otherwise.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Dashboard
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Here an interactive dashboard using Plotly should run different settings of hyperparameters for the cartpole environment.
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
