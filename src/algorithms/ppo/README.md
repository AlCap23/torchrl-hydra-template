# Proximal Policy Optimization (PPO)

**Paper:** Schulman et al. (2017), [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347).

On-policy **actor-critic** for **continuous** (or discrete) control. Each collector
batch is one rollout; advantages are computed with GAE; then the policy and value
networks are updated for `n_epochs` passes of mini-batches and the data is discarded.

## Key ideas

- **Clipped surrogate objective.** The policy gradient is taken on
  $\min\!\bigl(\rho_t A_t,\; \operatorname{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon)\, A_t\bigr)$
  where $\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\text{old}}}(a_t \mid s_t)$ is the
  importance ratio. The clip limits how far the policy can move per update, which is
  what makes PPO stable. The importance ratio is computed inside `ClipPPOLoss` from
  the actor log-prob at the current parameters and the snapshot stored in the
  rollout (`action_log_prob`).
- **Multiple epochs over each rollout.** The same data is reused for `n_epochs`
  independent passes of mini-batch updates (default 4) — but with the clip and
  the KL approximation, the policy cannot drift arbitrarily far in those passes.
- **GAE advantages.** Same as A2C: Generalized Advantage Estimation balances
  bias and variance when computing $A_t$ from the rollout.
- **Optional value clipping.** `clip_value=True` adds a second PPO-style clip on
  the value loss: $V_\text{clipped} = V_{\text{old}} + \operatorname{clip}(V - V_{\text{old}}, -\varepsilon, \varepsilon)$, which further stabilises the critic.
- **Normalised advantages.** `normalize_advantage=True` divides $A_t$ by its
  rollout-level standard deviation before computing the surrogate. Helps when
  advantage scales vary across iterations.
- **On-policy schedule.** No long-term replay buffer, no target networks, no
  warm-up. The on-policy `TensorDictReplayBuffer` is sized to
  `frames_per_batch`, and `SamplerWithoutReplacement` yields a fresh random
  permutation on each `iter(buf)` call, giving PPO its `n_epochs` independent
  passes.
- **Stochastic actor.** `TanhNormal` distribution over bounded actions; collection
  uses `ExplorationType.RANDOM`, evaluation uses the distribution mode (deterministic).
- **Diagnostics.** The loss returns `clip_fraction` (fraction of samples whose
  ratio was clipped) and `kl_approx` (approximate KL between old and new policy).
  These are the standard PPO health metrics — a healthy run has
  `clip_fraction < 0.2` and `kl_approx` slowly growing.

## Pseudocode

1. Initialise policy $\pi(\cdot \mid s; \theta)$ and value function $V(s; \phi)$.

**For each iteration:**

2. Roll out $N$ steps with $\pi_{\text{old}}$ to obtain trajectory
   $(s_t, a_t, r_t, s_{t+1})$ *and* the per-step log-prob
   $\log \pi_{\text{old}}(a_t \mid s_t)$ (stored in `action_log_prob`).
3. Compute GAE advantages $A_t$ and value targets $V^{\text{target}}_t$.

**For each epoch** ($K$ passes over the rollout):

4. **For each mini-batch** (sampled without replacement):
   - Compute importance ratio
     $\rho_t = \exp\!\bigl(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\text{old}}(a_t \mid s_t)\bigr)$.
   - $L^{\text{CLIP}} \leftarrow \min\bigl(\rho_t A_t,\; \operatorname{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon)\, A_t\bigr)$.
   - $L^V \leftarrow \bigl(V(s_t; \phi) - V^{\text{target}}_t\bigr)^2$ (optionally value-clipped).
   - $L^H \leftarrow -\mathcal{H}\bigl[\pi_\theta(\cdot \mid s_t)\bigr]$.
   - One backward pass and optimiser step on $-L^{\text{CLIP}} + c_v L^V - c_H L^H$.

## Implementation in this template

| Resource | Path |
|----------|------|
| Algorithm | [`ppo.py`](ppo.py) |
| HPs | [`configs/algorithm/ppo.yaml`](../../../configs/algorithm/ppo.yaml) |
| Experiment | [`configs/experiment/ppo/halfcheetah.yaml`](../../../configs/experiment/ppo/halfcheetah.yaml) |

```shell
python src/train.py experiment=ppo/halfcheetah
```

### Mapping pseudocode → code

| Pseudocode step | Where in code |
|-----------------|---------------|
| Stochastic policy π | `actor_network()` → `ProbabilisticActor` + `TanhNormal` (with `return_log_prob=True`) |
| Value V(s) | `value_network()` → `ValueOperator` |
| Rollout collection | Trainer `Collector` with `get_explore_policy()` |
| GAE advantages | `step()` → `adv_module(batch)` under `no_grad` |
| On-policy buffer | `TensorDictReplayBuffer` + `SamplerWithoutReplacement` |
| Multi-epoch schedule | Outer `for _epoch in range(self.n_epochs)` in `step()` |
| Clipped surrogate + entropy + critic | `ClipPPOLoss` → single `optimizer.step()` |

Reference implementation: [torchrl SOTA PPO](https://github.com/pytorch/rl/blob/main/sota-implementations/ppo/ppo.py).

## Experimental results

**Live W&B table (canonical):** [LatentLab/torchrl-hydra-template — Table](https://wandb.ai/LatentLab/torchrl-hydra-template/table)

| Run | Environment | Config | Seed | Frames | Eval return | Notes |
|-----|-------------|--------|------|--------|-------------|-------|
| — | — | — | — | — | — | No finished runs tagged ``template`` yet — see [W&B table](https://wandb.ai/LatentLab/torchrl-hydra-template/table) |
