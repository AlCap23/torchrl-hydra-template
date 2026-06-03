"""Proximal Policy Optimization (PPO).

Schulman et al. (2017), "Proximal Policy Optimization Algorithms."
https://arxiv.org/abs/1707.06347

Pseudocode:
    Initialise policy pi(.|s; theta) and value V(s; phi)
    For each iteration:
        Roll out N steps with pi_old -> trajectory (s_t, a_t, r_t, s_{t+1})
        Compute GAE advantages A_t and value targets V^target_t
        For each epoch (K passes) and each minibatch (sampled without replacement):
            ratio = exp(log pi_theta(a_t|s_t) - log pi_old(a_t|s_t))
            L_clip = min(ratio * A_t, clip(ratio, 1 - eps, 1 + eps) * A_t)
            L_v   = (V(s_t; phi) - V^target_t)^2   (optionally value-clipped)
            L_H   = -entropy[pi_theta(.|s_t)]
            theta, phi <- gradient step on -L_clip + c_v * L_v - c_H * L_H
        theta_old = theta   (implicitly: the collector rebuilds pi_old next iter)

Defaults match the torchrl SOTA reference for HalfCheetah-v4
(https://github.com/pytorch/rl/blob/main/sota-implementations/ppo/ppo.py).
"""
from __future__ import annotations

import functools
from typing import Callable

import torch
import torch.nn as nn
from tensordict import TensorDict
from tensordict.nn import NormalParamExtractor, TensorDictModule
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.envs import EnvBase
from torchrl.envs.utils import ExplorationType
from torchrl.modules import ProbabilisticActor, TanhNormal, ValueOperator
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE

from src.algorithms.base import BaseAlgorithm, CollectorConfig, TrainingState
from src.networks import make_mlp_a2c_actor, make_mlp_a2c_value


class PPOAlgorithm(BaseAlgorithm):
    """Clipped PPO for continuous control.

    On-policy: each collected rollout is consumed in ``n_epochs`` passes of
    mini-batch updates (sampled without replacement) and then discarded. No
    long-term replay buffer, no target networks, no warm-up phase. The
    importance ratio is computed inside :class:`ClipPPOLoss` from the actor
    log-prob at the current parameters and the snapshot stored in the rollout
    (``action_log_prob``).
    """

    def __init__(
        self,
        device: torch.device | None = None,
        *,
        # --- Design choices: factories injected as Callables ---------------
        # Factories called as ``factory(obs_shape, action_dim)`` in ``setup``.
        # The actor body outputs ``2 * action_dim`` features, split by
        # ``NormalParamExtractor`` into ``loc`` and ``scale`` for TanhNormal.
        actor_network: Callable[[tuple[int, ...], int], nn.Module] = functools.partial(
            make_mlp_a2c_actor,
            num_cells=[64, 64],
            activation_class=nn.Tanh,
        ),
        value_network: Callable[[tuple[int, ...], int], nn.Module] = functools.partial(
            make_mlp_a2c_value,
            num_cells=[64, 64],
            activation_class=nn.Tanh,
        ),
        obs_key: str = "observation",
        # --- PPO objective -------------------------------------------------
        clip_epsilon: float = 0.2,
        entropy_coeff: float = 0.01,
        critic_coeff: float = 0.5,
        loss_critic_type: str = "smooth_l1",
        normalize_advantage: bool = True,
        clip_value: bool = True,
        # --- Advantage estimation -----------------------------------------
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        # --- Optimisation --------------------------------------------------
        lr: float = 3e-4,
        weight_decay: float = 0.0,
        max_grad_norm: float = 1.0,
        # --- Data + update schedule ---------------------------------------
        frames_per_batch: int = 2048,
        mini_batch_size: int = 64,
        n_epochs: int = 4,                # K passes over each rollout
        max_frames_per_traj: int = -1,
    ) -> None:
        super().__init__(device)
        self._make_actor_network = actor_network
        self._make_value_network = value_network
        self.obs_key = obs_key
        self.clip_epsilon = clip_epsilon
        self.entropy_coeff = entropy_coeff
        self.critic_coeff = critic_coeff
        self.loss_critic_type = loss_critic_type
        self.normalize_advantage = normalize_advantage
        self.clip_value = clip_value
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.frames_per_batch = frames_per_batch
        self.mini_batch_size = mini_batch_size
        self.n_epochs = n_epochs
        self.max_frames_per_traj = max_frames_per_traj

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self, make_env: Callable[[], EnvBase]) -> None:
        # Read env specs from a short-lived proof environment.
        proof_env = make_env()
        obs_shape = tuple(proof_env.observation_spec[self.obs_key].shape)
        action_spec = proof_env.action_spec
        action_dim = int(action_spec.shape[-1])

        # 1. Stochastic actor: MLP -> NormalParamExtractor -> TanhNormal.
        #    ``return_log_prob=True`` is required: PPO needs the snapshot
        #    log-prob to compute the importance ratio.
        actor_mlp = self._make_actor_network(obs_shape, action_dim).to(self.device)
        actor_module = TensorDictModule(
            nn.Sequential(actor_mlp, NormalParamExtractor()),
            in_keys=[self.obs_key],
            out_keys=["loc", "scale"],
        )
        self.actor = ProbabilisticActor(
            module=actor_module,
            spec=action_spec,
            in_keys=["loc", "scale"],
            distribution_class=TanhNormal,
            distribution_kwargs={
                "low": action_spec.space.low,
                "high": action_spec.space.high,
                "tanh_loc": False,
            },
            return_log_prob=True,
            default_interaction_type=ExplorationType.RANDOM,
        ).to(self.device)

        # 2. State-value critic. ``ValueOperator`` writes ``state_value``,
        #    the key both ``GAE`` and ``ClipPPOLoss`` consume by default.
        value_mlp = self._make_value_network(obs_shape, action_dim).to(self.device)
        self.critic = ValueOperator(
            module=value_mlp,
            in_keys=[self.obs_key],
        ).to(self.device)

        # 3. Clipped PPO loss (surrogate + entropy + critic). The loss reads
        #    ``action_log_prob`` (snapshot from the collector) and
        #    ``advantage`` / ``value_target`` (filled by GAE under no_grad).
        self.loss_module = ClipPPOLoss(
            actor_network=self.actor,
            critic_network=self.critic,
            clip_epsilon=self.clip_epsilon,
            entropy_coeff=self.entropy_coeff,
            critic_coeff=self.critic_coeff,
            loss_critic_type=self.loss_critic_type,
            normalize_advantage=self.normalize_advantage,
            clip_value=self.clip_value,
        )

        # 4. GAE advantage estimator. Applied to the rollout once per
        #    iteration (under no_grad) so its outputs feed the loss as fixed
        #    targets, not gradient-tracked tensors.
        self.adv_module = GAE(
            gamma=self.gamma,
            lmbda=self.gae_lambda,
            value_network=self.critic,
            average_gae=False,
            device=self.device,
        )

        # 5. On-policy mini-batch buffer. Holds exactly one rollout, sampled
        #    without replacement. Each call to ``iter(buf)`` yields a fresh
        #    random permutation, giving PPO its ``n_epochs`` independent
        #    passes over the same data.
        self.data_buffer = TensorDictReplayBuffer(
            storage=LazyTensorStorage(self.frames_per_batch, device=self.device),
            sampler=SamplerWithoutReplacement(),
            batch_size=self.mini_batch_size,
        )

        # 6. Single Adam over actor + critic params (disjoint sets).
        self.optimizer = torch.optim.Adam(
            self.loss_module.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

    def get_collector_config(self) -> CollectorConfig:
        return CollectorConfig(
            frames_per_batch=self.frames_per_batch,
            init_random_frames=0,
            max_frames_per_traj=self.max_frames_per_traj,
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def step(self, batch: TensorDict) -> dict[str, float]:
        """One collector iteration: GAE -> ``n_epochs`` passes of mini-batches."""
        batch = batch.reshape(-1)

        # Compute GAE advantages and value targets in-place on the rollout.
        with torch.no_grad():
            batch = self.adv_module(batch)

        # Reset and load the on-policy buffer for this iteration only.
        self.data_buffer.empty()
        self.data_buffer.extend(batch)

        n_per_epoch = max(1, batch.numel() // self.mini_batch_size)
        n_steps = self.n_epochs * n_per_epoch

        obj = torch.zeros(n_steps, device=self.device)
        crit = torch.zeros(n_steps, device=self.device)
        ent = torch.zeros(n_steps, device=self.device)
        clip_frac = torch.zeros(n_steps, device=self.device)
        kl = torch.zeros(n_steps, device=self.device)

        k = 0
        for _epoch in range(self.n_epochs):
            for mb in self.data_buffer:
                mb = mb.to(self.device)
                loss_td = self.loss_module(mb)
                # ClipPPOLoss already returns a combined ``loss`` field if
                # ``separate_losses=False`` (the default), but we sum the
                # named terms explicitly to be robust to future flag flips.
                loss = (
                    loss_td["loss_objective"]
                    + loss_td["loss_critic"]
                    + loss_td["loss_entropy"]
                )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.loss_module.parameters(), self.max_grad_norm)
                self.optimizer.step()

                obj[k] = loss_td["loss_objective"].detach()
                crit[k] = loss_td["loss_critic"].detach()
                ent[k] = loss_td["loss_entropy"].detach()
                clip_frac[k] = loss_td["clip_fraction"].detach()
                kl[k] = loss_td["kl_approx"].detach()
                k += 1

        return {
            "train/loss_objective": obj[:k].mean().item(),
            "train/loss_critic": crit[:k].mean().item(),
            "train/loss_entropy": ent[:k].mean().item(),
            "train/clip_fraction": clip_frac[:k].mean().item(),
            "train/kl_approx": kl[:k].mean().item(),
        }

    # ------------------------------------------------------------------
    # Policy access
    # ------------------------------------------------------------------

    def get_policy(self) -> TensorDictModule:
        # The trainer wraps eval rollouts in ``set_exploration_type(MODE)``,
        # which makes the same actor return the distribution mode (deterministic).
        return self.actor

    def get_explore_policy(self) -> TensorDictModule:
        # Default interaction type is RANDOM, so collection samples stochastically.
        return self.actor

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _get_training_state(self) -> TrainingState:
        return TrainingState(
            step=0,
            policy_state_dict=self.loss_module.state_dict(),
            optimizer_state_dict=self.optimizer.state_dict(),
        )

    def _load_training_state(self, state: TrainingState) -> None:
        self.loss_module.load_state_dict(state.policy_state_dict)
        self.optimizer.load_state_dict(state.optimizer_state_dict)
