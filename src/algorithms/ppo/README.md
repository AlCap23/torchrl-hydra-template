# PPO — Proximal Policy Optimization (Discrete Actions)

Implementation of PPO with clipped surrogate objective for discrete
action spaces, built on TorchRL's `ClipPPOLoss` and `ActorValueOperator`.

## Algorithm overview

PPO is an on-policy policy-gradient algorithm. Each iteration:
1. **Collect** a rollout of `frames_per_batch` transitions using the current
   stochastic policy across `num_envs` parallel environments.
2. **Estimate advantages** via Generalized Advantage Estimation (GAE).
3. **Normalize advantages** over the entire rollout (not per mini-batch).
4. **Update** for `num_epochs` passes, each split into mini-batches sampled
   without replacement. Each mini-batch produces one gradient step with
   the clipped surrogate loss + value loss + entropy bonus.

## Architecture: shared backbone + two heads

The actor and critic share a common backbone via `ActorValueOperator`:

```
Observation → [common backbone] → hidden → [actor head] → logits → OneHotCategorical → action
                                      └→ [value head] → V(s)
```

The backbone is called once per forward pass. `get_policy_operator()`
returns `common + actor_head` (used by the collector); `get_value_operator()`
returns `common + value_head` (used by GAE and the loss). The `ClipPPOLoss`
receives both operators and propagates gradients through the shared backbone.

### Network factories

| Factory | Use case | Backbone | Heads |
|---|---|---|---|
| `make_mlp_ppo_shared` | Classic control (CartPole) | MLP `[64, 64]` → 64-dim hidden | Linear(64, action_dim), Linear(64, 1) |
| `make_nature_cnn_ppo_shared` | Atari | Nature CNN → 512-dim hidden | Linear(512, action_dim), Linear(512, 1) |

The Nature-CNN factory uses **orthogonal initialization** with the scaling
factors from the official PPO (37 implementation details, #2/#8):
- Hidden layers (CNN + MLP): orthogonal init, gain = `sqrt(2)`
- Policy head: orthogonal init, gain = `0.01` (near-uniform initial policy)
- Value head: orthogonal init, gain = `1.0`
- All biases: zero

The MLP factory uses default initialization (no orthogonal init).

## Implementation details checklist

Checked against "The 37 Implementation Details of PPO"
([blog post](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)).

### Core details (13)

| # | Detail | Status | How |
|---|---|---|---|
| 1 | Vectorized architecture | ✅ | `ParallelEnv` with `num_envs` parallel workers |
| 2 | Orthogonal weight init | ✅ (Atari) | `_init_orthogonal` in `make_nature_cnn_ppo_shared`; hidden √2, policy 0.01, value 1.0 |
| 3 | Adam optimizer eps=1e-5 | ✅ | `adam_eps` kwarg (default `1e-5`) |
| 4 | LR linear annealing to 0 | ✅ | `lr_annealing` kwarg; manual LR update per rollout based on `frames_seen / total_frames` |
| 5 | GAE | ✅ | `torchrl.objectives.value.GAE` with `gamma`, `gae_lambda`, `vectorized=True` |
| 6 | Mini-batch updates (shuffle, no replacement) | ✅ | `SamplerWithoutReplacement` in `TensorDictReplayBuffer` |
| 7 | Advantage normalization | ✅ | Over the **entire rollout** before mini-batching (not per mini-batch) |
| 8 | Clipped surrogate objective | ✅ | `ClipPPOLoss` with `clip_epsilon` |
| 9 | Value function loss clipping | ✅ | `clip_value=True` in `ClipPPOLoss` |
| 10 | Overall loss + entropy bonus | ✅ | `loss = loss_objective + loss_critic + loss_entropy` |
| 11 | Global gradient clipping | ✅ | `nn.utils.clip_grad_norm_` with `max_grad_norm` |
| 12 | Debug variables | ✅ | Logs `train/kl_div`, `train/clip_fraction` |
| 13 | Shared networks (Atari) / separate (MuJoCo) | ✅ | `ActorValueOperator` with shared backbone |

### Atari-specific details (9)

| # | Detail | Status | How |
|---|---|---|---|
| 1 | NoopResetEnv (1–30 no-ops on reset) | ✅ | `AtariPreprocessing(noop_max=30)` |
| 2 | MaxAndSkipEnv (frame_skip=4 + max-pool last 2 frames) | ✅ | `AtariPreprocessing(frame_skip=4)` with internal max-pooling |
| 3 | EpisodicLifeEnv (end episode on life loss) | ✅ | `AtariPreprocessing(terminal_on_life_loss=True)` |
| 4 | FireResetEnv (press FIRE on reset) | ✅ | Custom `FireResetEnv` wrapper in `factory.py`; `fire_reset: true` in env config |
| 5 | WarpFrame (grayscale + resize 84×84) | ✅ | `AtariPreprocessing(grayscale_obs=True, screen_size=84)` |
| 6 | ClipRewardEnv (reward to {-1, 0, +1}) | ✅ | `SignTransform(in_keys=[reward])` |
| 7 | FrameStack (stack 4 frames) | ✅ | `CatFrames(N=4, dim=-3)` |
| 8 | Shared Nature-CNN + orthogonal init | ✅ | `make_nature_cnn_ppo_shared` with `_init_orthogonal` |
| 9 | Observation normalization | ✅ | `VecNorm` in train configs (running mean/std); `scale_obs=False` in AtariPreprocessing |

## Hyperparameters

### Classic control (CartPole-v1)

| Parameter | Value | Notes |
|---|---|---|
| `lr` | `3e-4` | Constant (no annealing) |
| `gamma` | `0.99` | |
| `gae_lambda` | `0.95` | |
| `clip_epsilon` | `0.2` | |
| `entropy_coeff` | `0.0` | No exploration bonus (CartPole doesn't need it) |
| `critic_coeff` | `1.0` | |
| `loss_critic_type` | `smooth_l1` | Huber loss |
| `normalize_advantage` | `true` | Over full rollout |
| `clip_value` | `true` | Value function clipping |
| `max_grad_norm` | `1.0` | |
| `mini_batch_size` | `64` | |
| `num_epochs` | `10` | |
| `frames_per_batch` | `640` | |
| `num_envs` | `4` | |

### Atari (Breakout, Pong)

| Parameter | Value | Notes |
|---|---|---|
| `lr` | `2.5e-4` | Linear annealing to 0 over `total_frames` |
| `adam_eps` | `1e-5` | Official PPO value (not PyTorch default `1e-8`) |
| `gamma` | `0.99` | |
| `gae_lambda` | `0.95` | |
| `clip_epsilon` | `0.1` | Tighter than classic control |
| `entropy_coeff` | `0.01` | Exploration bonus |
| `critic_coeff` | `0.5` | Half the policy loss weight |
| `loss_critic_type` | `smooth_l1` | Huber loss |
| `normalize_advantage` | `true` | Over full rollout |
| `clip_value` | `true` | Value function clipping within `clip_epsilon` |
| `max_grad_norm` | `0.5` | |
| `mini_batch_size` | `256` | 4 mini-batches per epoch (1024 / 256) |
| `num_epochs` | `4` | |
| `frames_per_batch` | `1024` | 128 steps × 8 envs |
| `num_envs` | `8` | |
| `total_frames` | `10,000,000` | Standard for Atari |

These match the official PPO Atari hyperparameters from
`openai/baselines/baselines/ppo2/defaults.py`:
`nsteps=128, nminibatches=4, lam=0.95, gamma=0.99, noptepochs=4, ent_coef=0.01, lr=2.5e-4, cliprange=0.1`.

## Logged metrics

| Metric | Description | Healthy range |
|---|---|---|
| `train/loss_objective` | Clipped surrogate policy loss | Negative, decreasing |
| `train/loss_critic` | Value function loss (smooth_l1) | Positive, decreasing |
| `train/loss_entropy` | Entropy bonus loss | Negative (subtracted from total) |
| `train/kl_div` | Approximate KL divergence between old/new policy | < 0.02; if too high, policy is changing too fast |
| `train/clip_fraction` | Fraction of samples where PPO ratio was clipped | 5–15%; very high means policy is changing too fast |
| `train/episode_reward` | Mean reward of completed episodes in the batch | Increasing |
| `train/episode_length` | Mean length of completed episodes | Increasing |
| `time/collect` | Wall-clock time for rollout collection | — |
| `time/step` | Wall-clock time for training updates | — |
| `time/speed` | Frames per second | — |

## Caveats and known limitations

### 1. Discrete actions only

This implementation uses `OneHotCategorical` distributions. It does **not**
support continuous action spaces. Extending to continuous control would
require switching to `TanhNormal` (or similar) and the continuous-action
details from the blog post (state-independent log std, action clipping,
observation/reward normalization via `VecNormalize`, etc.).

### 2. Atari preprocessing via gymnasium's `AtariPreprocessing`

The Atari environment pipeline uses `gymnasium.wrappers.AtariPreprocessing`
rather than TorchRL's individual transforms (`NoopResetEnv`,
`MaxAndSkipEnv`, etc.). This is because TorchRL's `GymEnv` with `frame_skip`
does **not** max-pool over frames — it only repeats the action and sums
rewards. Missing max-pooling causes the agent to miss flickering Atari
objects (e.g. the ball in Breakout appears only on alternating frames).

The `AtariPreprocessing` wrapper handles frame skip + max-pool + grayscale +
resize + life loss + noop reset + [0,1] scaling all in one step. The
`GymWrapper` is then used instead of `GymEnv` to wrap the pre-processed
gym env for TorchRL.

### 3. Observation key is `"observation"`, not `"pixels"`

When using `atari_preprocessing: true`, the factory uses `GymWrapper`
(which does not rename the observation key). The preprocessed frames are
exposed as `"observation"`, not `"pixels"` (which is a `GymEnv`-specific
key). The `ppo_atari.yaml` config sets `obs_key: observation` accordingly.

### 4. Advantage normalization is over the full rollout, not per mini-batch

The official PPO normalizes advantages at the **mini-batch level**
(blog post, detail #7). However, the "37 Implementation Details" blog
notes that Andrychowicz et al. (2021) found per-mini-batch vs. full-batch
normalization makes little difference. We normalize over the full rollout
(before mini-batching) because it is more principled: all mini-batches
share the same statistics.

### 5. Value loss type: smooth_l1, not MSE

The official PPO uses MSE for the value loss. We use `smooth_l1` (Huber
loss) which is more robust to outliers. The blog post's reference
implementation uses MSE. This is unlikely to matter for performance but is
a deviation from the reference.

### 6. Learning rate annealing is manual, not via `LambdaLR`

PyTorch's `LambdaLR` counts internal steps (one per `step()` call), but
PPO's LR schedule is based on the fraction of **total frames** collected.
Using `LambdaLR` directly would decay the LR far too slowly (by a factor
of `frames_per_batch / total_frames` per rollout instead of 1/total_frames).
We track `_frames_seen` manually and update `param_groups['lr']` per
rollout.

### 7. No early stopping based on KL divergence

The official PPO does not implement early stopping (it runs a fixed number
of epochs). Some implementations (e.g. SpinningUp) stop training if the KL
divergence exceeds a threshold. We log `train/kl_div` for monitoring but
do not implement early stopping. If KL divergence is consistently above
0.02, consider reducing `num_epochs` or `lr`.

### 8. No LSTM support

This implementation does not support recurrent policies (LSTM). The
blog post details 5 LSTM-specific implementation details (state
initialization, reset on episode end, sequential mini-batches, state
reconstruction during training) that would need to be added.

### 9. No observation normalization for classic control

For CartPole and other classic control tasks, observations are not
normalized (no `VecNormalize`). The blog post recommends observation
normalization for MuJoCo/continuous control but not for classic control.
If using PPO on MuJoCo environments, you would need to add
`VecNormalize` to the environment transforms.

### 10. VecNorm is used for observation normalization (train only)

Training configs use `VecNorm` for running mean/std normalization of
observations. This standardizes pixel inputs to roughly mean=0, std=1,
which is critical for CNN learning. `AtariPreprocessing` is set to
`scale_obs=False` — VecNorm handles the normalization instead.

VecNorm's running statistics are **not checkpointed**, so eval configs
drop VecNorm entirely. This means eval observations are in [0, 255] range
(after `AtariPreprocessing` without `scale_obs`). The policy was trained
on VecNorm-normalized observations, so eval rewards may not perfectly
reflect what the policy could achieve with matching normalization. This
is a known trade-off: checkpoint-safe eval vs. observation normalization.

Previous versions tried replacing VecNorm with `scale_obs=True` (simple
[0,1] scaling), but this significantly degraded Breakout performance
because [0,1] inputs are not zero-centered, making the CNN's job harder.

### 11. Atari-specific settings are in the config, not the defaults

The following settings are **not** the `__init__` defaults but are
explicitly set in `configs/algorithm/ppo_atari.yaml`:

| Setting | Default (`__init__`) | Atari config | Reason |
|---|---|---|---|
| `adam_eps` | `1e-8` (PyTorch) | `1e-5` | Official PPO uses TensorFlow's default eps; larger eps helps Atari stability |
| `clip_value` | `False` | `True` | Value clipping prevents large value jumps on Atari's long training |
| `lr_annealing` | `False` | `True` | Linear LR decay to 0 over 10M frames |
| `clip_epsilon` | `0.2` | `0.1` | Tighter trust region for Atari |
| `entropy_coeff` | `0.0` | `0.01` | Exploration bonus needed for Atari |
| `critic_coeff` | `1.0` | `0.5` | Downweight value loss relative to policy loss |
| `max_grad_norm` | `1.0` | `0.5` | Tighter gradient clipping |
| `num_epochs` | `10` | `4` | Fewer epochs to prevent policy drift |

Using the Atari defaults on classic control tasks (CartPole) degrades
performance — the larger `adam_eps`, value clipping, and tighter
`clip_epsilon` over-constrain the simple learning dynamics. Conversely,
using the CartPole defaults on Atari would miss critical stability
mechanisms.

### 12. `functional=False` in `ClipPPOLoss`

The loss module is instantiated with `functional=False` to avoid the
overhead of module functionalization (a feature for meta-RL). This means
the implementation does not support meta-RL or distributed training (DDP,
FSDP) out of the box. Set `functional=True` if those features are needed.

### 13. `compile_policy` is experimental

The `compile_policy` kwarg enables `torch.compile` on the policy during
collection. This can speed up collection (especially for CNN policies on
GPU) but may cause compilation errors with certain network architectures
or PyTorch versions. It is disabled by default.

## File structure

```
src/algorithms/ppo/
├── __init__.py          # exports PPOAlgorithm
├── ppo.py               # PPOAlgorithm class
└── README.md            # this file

src/networks.py
├── make_mlp_ppo_shared       # MLP shared backbone factory (CartPole)
├── make_nature_cnn_ppo_shared # Nature-CNN shared backbone factory (Atari)
└── _init_orthogonal           # orthogonal init helper

configs/
├── algorithm/
│   ├── ppo.yaml               # CartPole defaults
│   └── ppo_atari.yaml         # Atari defaults (with LR annealing, etc.)
├── experiment/ppo/
│   ├── cartpole.yaml          # CartPole-v1 experiment
│   ├── breakout.yaml          # ALE/Breakout-v5 experiment
│   └── pong.yaml              # ALE/Pong-v5 experiment
├── environment/
│   ├── breakout_train.yaml    # Breakout with AtariPreprocessing + FireResetEnv
│   ├── breakout_eval.yaml     # Breakout eval (no SignTransform, no VecNorm)
│   ├── pong_ppo_train.yaml   # Pong with AtariPreprocessing
│   └── pong_ppo_eval.yaml     # Pong eval
└── logger/
    ├── wandb.yaml             # default wandb config
    ├── wandb_cartpole.yaml    # wandb with CartPole tag
    ├── wandb_breakout.yaml    # wandb with Breakout tag
    └── wandb_pong.yaml        # wandb with Pong tag

src/environments/factory.py    # make_env with atari_preprocessing + fire_reset support
```

## References

- Schulman et al. (2017), "Proximal Policy Optimization Algorithms"
  https://arxiv.org/abs/1707.06347
- "The 37 Implementation Details of PPO"
  https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/
- TorchRL ClipPPOLoss docs
  https://docs.pytorch.org/rl/main/reference/generated/torchrl.objectives.ClipPPOLoss.html
- Andrychowicz et al. (2021), "What Matters in On-Policy Reinforcement Learning"
  https://arxiv.org/abs/2006.05979
- Engstrom, Ilyas et al. (2020), "Implementation Matters in Deep Policy Gradients"
  https://arxiv.org/abs/2005.12729