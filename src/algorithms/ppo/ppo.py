"""Proximal Policy Optimization (PPO) — discrete actions.

Schulman et al. (2017), "Proximal Policy Optimization Algorithms."
https://arxiv.org/abs/1707.06347

Pseudocode:
    Initialise policy pi(.|s; theta) and value V(s; phi)
    For each iteration:
        Roll out N steps with pi -> trajectory (s_t, a_t, r_t, s_{t+1})
        Compute GAE advantages A_t and value targets V^target_t
        For K epochs:
            For each minibatch (sampled without replacement):
                r_t = exp(log pi_new(a_t|s_t) - log pi_old(a_t|s_t))
                L^CLIP = mean( min(r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t) )
                L^VF   = (V(s_t; phi) - V^target_t)^2
                L^S    = beta * H[pi(.|s_t)]
                One backward + step with summed (L^CLIP + L^VF + L^S)

This implementation uses ``OneHotCategorical`` for discrete action spaces.
The actor and value function share a common backbone via
``ActorValueOperator`` (see the torchrl ClipPPOLoss docs):
the backbone maps the observation to a hidden embedding, and two separate
heads produce action logits and a scalar value estimate respectively.
"""
from __future__ import annotations

import functools
from typing import Callable

import torch
import torch.nn as nn
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.envs import EnvBase
from torchrl.envs.utils import ExplorationType
from torchrl.modules import (
    ActorValueOperator,
    OneHotCategorical,
    ProbabilisticActor,
    SafeModule,
    ValueOperator,
)
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE

from src.algorithms.base import BaseAlgorithm, CollectorConfig, TrainingState
from src.networks import make_mlp_ppo_shared


class PPOAlgorithm(BaseAlgorithm):
    """Proximal Policy Optimization for discrete action spaces.

    On-policy: each collected rollout is consumed in ``num_epochs`` passes of
    mini-batch updates (sampled without replacement) and discarded. No
    long-term replay buffer, no target networks, no warm-up phase.

    The actor and critic share a common backbone (MLP or CNN). The backbone
    produces a hidden embedding from the observation; a policy head maps it
    to categorical logits and a value head maps it to a scalar V(s).
    """

    def __init__(
        self,
        device: torch.device | None = None,
        *,
        # --- Design choices: factory injected as a Callable ----------------
        # Factory called as ``factory(obs_shape, action_dim)`` in ``setup``.
        # Must return ``(common, actor_head, value_head)`` where:
        #   - ``common``:  nn.Module mapping obs -> hidden embedding
        #   - ``actor_head``: nn.Linear mapping hidden -> action_dim logits
        #   - ``value_head``:  nn.Linear mapping hidden -> 1
        network: Callable[
            [tuple[int, ...], int], tuple[nn.Module, nn.Module, nn.Module]
        ] = functools.partial(
            make_mlp_ppo_shared,
            num_cells=[64, 64],
            activation_class=nn.Tanh,
        ),
        obs_key: str = "observation",
        # --- Optimisation --------------------------------------------------
        lr: float = 3e-4,
        weight_decay: float = 0.0,
        adam_eps: float = 1e-8,       # PyTorch default; Atari config overrides to 1e-5
        lr_annealing: bool = False,   # linear LR decay to 0 over total_frames
        total_frames: int = 0,       # used for LR annealing schedule
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coeff: float = 0.0,
        critic_coeff: float = 1.0,
        loss_critic_type: str = "smooth_l1",
        normalize_advantage: bool = True,
        clip_value: bool = False,      # Atari config enables this
        max_grad_norm: float = 1.0,
        mini_batch_size: int = 64,
        num_epochs: int = 10,
        # --- Data collection ----------------------------------------------
        frames_per_batch: int = 640,
        max_frames_per_traj: int = -1,
        compile_policy: bool = False,  # torch.compile the policy during collection
    ) -> None:
        super().__init__(device)
        self._make_network = network
        self.obs_key = obs_key
        self.lr = lr
        self.weight_decay = weight_decay
        self.adam_eps = adam_eps
        self.lr_annealing = lr_annealing
        self.total_frames = total_frames
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coeff = entropy_coeff
        self.critic_coeff = critic_coeff
        self.loss_critic_type = loss_critic_type
        self.normalize_advantage = normalize_advantage
        self.clip_value = clip_value
        self.max_grad_norm = max_grad_norm
        self.mini_batch_size = mini_batch_size
        self.num_epochs = num_epochs
        self.frames_per_batch = frames_per_batch
        self.max_frames_per_traj = max_frames_per_traj
        self.compile_policy = compile_policy

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self, make_env: Callable[[], EnvBase]) -> None:
        # Read env specs from a short-lived proof environment.
        # ParallelEnv includes the num_envs dimension in the spec shapes,
        # so we strip the batch dims to get the per-env observation shape
        # and action spec.
        proof_env = make_env()
        batch_dims = len(proof_env.batch_size) if proof_env.batch_size else 0
        obs_shape = tuple(proof_env.observation_spec[self.obs_key].shape)
        obs_shape = obs_shape[batch_dims:]
        action_spec = proof_env.action_spec
        action_dim = int(action_spec.space.n)
        if batch_dims > 0:
            action_spec = action_spec[0]  # unbatched spec for ProbabilisticActor

        # 1. Shared backbone + two heads from the factory.
        common, actor_head, value_head = self._make_network(obs_shape, action_dim)
        common = common.to(self.device)
        actor_head = actor_head.to(self.device)
        value_head = value_head.to(self.device)

        # 2. Wrap the common backbone as a TensorDictModule writing "hidden".
        common_operator = SafeModule(
            module=common,
            in_keys=[self.obs_key],
            out_keys=["hidden"],
        )

        # 3. Policy head: hidden -> logits -> OneHotCategorical.
        actor_head_module = TensorDictModule(
            actor_head,
            in_keys=["hidden"],
            out_keys=["logits"],
        )
        policy_operator = ProbabilisticActor(
            module=actor_head_module,
            spec=action_spec,
            in_keys=["logits"],
            distribution_class=OneHotCategorical,
            return_log_prob=True,
            default_interaction_type=ExplorationType.RANDOM,
        )

        # 4. Value head: hidden -> scalar V(s).
        value_operator = ValueOperator(
            module=value_head,
            in_keys=["hidden"],
        )

        # 5. Combine into a single ActorValueOperator so the backbone is
        #    shared and called once per forward pass.
        self.model = ActorValueOperator(
            common_operator=common_operator,
            policy_operator=policy_operator,
            value_operator=value_operator,
        ).to(self.device)

        # Standalone operators for collector, GAE, and loss.
        self.actor = self.model.get_policy_operator()
        self.critic = self.model.get_value_operator()

        # 6. PPO loss (clipped surrogate + entropy bonus + critic loss).
        #    functional=False avoids the overhead of module functionalization
        #    (intended for meta-RL), which is unnecessary here.
        self.loss_module = ClipPPOLoss(
            actor_network=self.actor,
            critic_network=self.critic,
            clip_epsilon=self.clip_epsilon,
            entropy_bonus=bool(self.entropy_coeff > 0),
            entropy_coeff=self.entropy_coeff,
            critic_coeff=self.critic_coeff,
            loss_critic_type=self.loss_critic_type,
            normalize_advantage=False,  # normalized over the full rollout in step()
            clip_value=self.clip_value,  # clip value updates within clip_epsilon
            functional=False,
        )

        # 7. GAE advantage estimator. Applied to the rollout once per
        #    iteration (under no_grad) so its outputs feed the loss as fixed
        #    targets, not gradient-tracked tensors.
        #    vectorized=True parallelises the GAE computation across the
        #    batch dimension (beneficial with multiple parallel envs).
        self.adv_module = GAE(
            gamma=self.gamma,
            lmbda=self.gae_lambda,
            value_network=self.critic,
            average_gae=False,
            vectorized=True,
            device=self.device,
        )

        # 8. On-policy mini-batch buffer: holds exactly one rollout, sampled
        #    without replacement so a single epoch covers each sample once.
        self.data_buffer = TensorDictReplayBuffer(
            storage=LazyTensorStorage(self.frames_per_batch, device=self.device),
            sampler=SamplerWithoutReplacement(),
            batch_size=self.mini_batch_size,
        )

        # 9. Single Adam over all shared + head params.
        #    eps=1e-5 matches the official PPO (37 impl details #3).
        self.optimizer = torch.optim.Adam(
            self.loss_module.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
            eps=self.adam_eps,
        )

        # 10. Learning rate annealing schedule (37 impl details #4).
        #     Official PPO anneals LR linearly to 0 based on the fraction of
        #     total_frames collected, not per-gradient-step. We track frames
        #     in ``step()`` and update the LR manually.
        if self.lr_annealing and self.total_frames > 0:
            self._frames_seen = 0
        self.lr_scheduler = None  # manual LR control in step()

    def get_collector_config(self) -> CollectorConfig:
        return CollectorConfig(
            frames_per_batch=self.frames_per_batch,
            init_random_frames=0,
            max_frames_per_traj=self.max_frames_per_traj,
            compile_policy=self.compile_policy,
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def step(self, batch: TensorDict) -> dict[str, float]:
        """One collector iteration: GAE -> normalize advantages -> multiple epochs of mini-batch updates."""
        batch = batch.reshape(-1)

        # Compute GAE advantages and value targets in-place on the rollout.
        with torch.no_grad():
            batch = self.adv_module(batch)

            # Normalize advantages over the ENTIRE rollout before mini-batching.
            # This is critical: per-mini-batch normalization (as done by
            # ClipPPOLoss with normalize_advantage=True) uses different
            # statistics for each mini-batch, which is incorrect. Standard
            # PPO normalizes once over the full batch.
            if self.normalize_advantage:
                adv = batch["advantage"]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                batch["advantage"] = adv

        # Reset and load the on-policy buffer for this iteration only.
        self.data_buffer.empty()
        self.data_buffer.extend(batch)

        # Update learning rate based on fraction of total frames seen.
        if self.lr_annealing and self.total_frames > 0:
            self._frames_seen += batch.numel()
            frac = max(1.0 - self._frames_seen / self.total_frames, 0.0)
            for pg in self.optimizer.param_groups:
                pg['lr'] = self.lr * frac

        n = max(1, batch.numel() // self.mini_batch_size)
        total = n * self.num_epochs
        crit = torch.zeros(total, device=self.device)
        obj = torch.zeros(total, device=self.device)
        ent = torch.zeros(total, device=self.device)
        kl = torch.zeros(total, device=self.device)
        clip_frac = torch.zeros(total, device=self.device)
        idx = 0

        for _epoch in range(self.num_epochs):
            for mb in self.data_buffer:
                loss_td = self.loss_module(mb)
                loss = (
                    loss_td["loss_objective"]
                    + loss_td["loss_critic"]
                )
                if "loss_entropy" in loss_td.keys():
                    loss = loss + loss_td["loss_entropy"]

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.loss_module.parameters(), self.max_grad_norm
                )
                self.optimizer.step()

                if idx < total:
                    crit[idx] = loss_td["loss_critic"].detach()
                    obj[idx] = loss_td["loss_objective"].detach()
                    if "loss_entropy" in loss_td.keys():
                        ent[idx] = loss_td["loss_entropy"].detach()
                    if "kl_approx" in loss_td.keys():
                        kl[idx] = loss_td["kl_approx"].detach()
                    if "clip_fraction" in loss_td.keys():
                        clip_frac[idx] = loss_td["clip_fraction"].detach()
                idx += 1

        return {
            "train/loss_critic": crit.mean().item(),
            "train/loss_objective": obj.mean().item(),
            "train/loss_entropy": ent.mean().item(),
            "train/kl_div": kl.mean().item(),
            "train/clip_fraction": clip_frac.mean().item(),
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