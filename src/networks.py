"""Network factories used by ``configs/algorithm/*.yaml``.

Each factory takes ``(obs_shape, action_dim)`` positionally and keeps the
rest as keyword-only args, so a Hydra ``_partial_`` config can pre-bind the
kwargs while the algorithm's ``setup()`` supplies the runtime shape and
action count. ``action_dim`` is the discrete action count for value-based
algorithms (DQN) and the continuous action vector size for actor/critic
algorithms (DDPG).
"""
from __future__ import annotations

import math
from typing import Sequence, Type

import torch
import torch.nn as nn
from torchrl.modules import ConvNet, MLP


def make_mlp_q_net(
    obs_shape: Sequence[int],
    num_actions: int,
    *,
    num_cells: Sequence[int],
    activation_class: Type[nn.Module],
) -> nn.Module:
    """Plain MLP Q-network. Flattens ``obs_shape`` to ``in_features``."""
    return MLP(
        in_features=int(math.prod(obs_shape)),
        out_features=num_actions,
        num_cells=list(num_cells),
        activation_class=activation_class,
    )


def make_mlp_ddpg_actor(
    obs_shape: Sequence[int],
    action_dim: int,
    *,
    num_cells: Sequence[int],
    activation_class: Type[nn.Module],
) -> nn.Module:
    """MLP body for a DDPG deterministic actor.

    Returns an MLP mapping the flattened observation to ``action_dim``
    unbounded outputs. The algorithm wraps this with ``TanhModule`` to
    rescale to the action spec, so this factory must NOT apply tanh itself.
    """
    return MLP(
        in_features=int(math.prod(obs_shape)),
        out_features=action_dim,
        num_cells=list(num_cells),
        activation_class=activation_class,
    )


def make_mlp_ddpg_critic(
    obs_shape: Sequence[int],
    action_dim: int,
    *,
    num_cells: Sequence[int],
    activation_class: Type[nn.Module],
) -> nn.Module:
    """MLP body for a DDPG state-action value (critic).

    Returns an MLP mapping the concatenated ``[obs, action]`` vector to a
    single Q-value. ``ValueOperator`` concatenates inputs along the last
    dim before calling the module.
    """
    return MLP(
        in_features=int(math.prod(obs_shape)) + int(action_dim),
        out_features=1,
        num_cells=list(num_cells),
        activation_class=activation_class,
    )


def make_mlp_a2c_actor(
    obs_shape: Sequence[int],
    action_dim: int,
    *,
    num_cells: Sequence[int],
    activation_class: Type[nn.Module],
) -> nn.Module:
    """MLP body for an A2C stochastic actor.

    Returns an MLP mapping the flattened observation to ``2 * action_dim``
    outputs. The algorithm chains it with ``NormalParamExtractor`` to split
    the output into ``loc`` and (positive) ``scale`` for a TanhNormal policy.
    """
    return MLP(
        in_features=int(math.prod(obs_shape)),
        out_features=2 * int(action_dim),
        num_cells=list(num_cells),
        activation_class=activation_class,
    )


def make_mlp_a2c_value(
    obs_shape: Sequence[int],
    action_dim: int,
    *,
    num_cells: Sequence[int],
    activation_class: Type[nn.Module],
) -> nn.Module:
    """MLP body for an A2C state-value critic.

    Takes ``(obs_shape, action_dim)`` for signature parity with the actor
    factory; ``action_dim`` is unused — the critic estimates V(s) only.
    Returns an MLP mapping the flattened observation to a single value.
    """
    del action_dim  # signature parity with actor factory
    return MLP(
        in_features=int(math.prod(obs_shape)),
        out_features=1,
        num_cells=list(num_cells),
        activation_class=activation_class,
    )


def make_mlp_ppo_shared(
    obs_shape: Sequence[int],
    action_dim: int,
    *,
    num_cells: Sequence[int],
    activation_class: Type[nn.Module],
) -> tuple[nn.Module, nn.Module, nn.Module]:
    """Shared MLP backbone + separate actor/value heads for PPO.

    Returns ``(common, actor_head, value_head)``:
      - ``common``:  MLP mapping the flattened observation to a hidden vector
        of width ``num_cells[-1]``.
      - ``actor_head``: ``nn.Linear`` mapping the hidden vector to
        ``action_dim`` raw logits.
      - ``value_head``: ``nn.Linear`` mapping the hidden vector to a single
        scalar V(s).

    The algorithm wraps these in an ``ActorValueOperator`` so the backbone
    is shared between the policy and value estimation.
    """
    hidden_dim = num_cells[-1]
    common = MLP(
        in_features=int(math.prod(obs_shape)),
        out_features=hidden_dim,
        num_cells=list(num_cells)[:-1],
        activation_class=activation_class,
    )
    actor_head = nn.Linear(hidden_dim, action_dim)
    value_head = nn.Linear(hidden_dim, 1)
    return common, actor_head, value_head


def _init_orthogonal(module: nn.Module, gain: float = math.sqrt(2)) -> None:
    """Orthogonal init for weights, zero init for biases (37 impl details #2)."""
    for layer in module.modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            nn.init.orthogonal_(layer.weight, gain=gain)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)


def make_nature_cnn_ppo_shared(
    obs_shape: Sequence[int],
    action_dim: int,
    *,
    num_cells_cnn: Sequence[int] = (32, 64, 64),
    kernel_sizes: Sequence[int] = (8, 4, 3),
    strides: Sequence[int] = (4, 2, 1),
    num_cells_mlp: Sequence[int] = (512,),
    activation_class: Type[nn.Module] = nn.ReLU,
) -> tuple[nn.Module, nn.Module, nn.Module]:
    """Shared Nature-CNN backbone + separate actor/value heads for PPO on Atari.

    Uses orthogonal weight initialization with scaling from the official PPO:
      - Hidden (CNN + MLP): orthogonal init with gain sqrt(2)
      - Policy head:       orthogonal init with gain 0.01
      - Value head:         orthogonal init with gain 1.0
    Biases initialized to 0.

    Returns ``(common, actor_head, value_head)``.
    """
    cnn = ConvNet(
        activation_class=activation_class,
        num_cells=list(num_cells_cnn),
        kernel_sizes=list(kernel_sizes),
        strides=list(strides),
    )
    with torch.no_grad():
        cnn_out = cnn(torch.zeros(1, *obs_shape))
    hidden_dim = num_cells_mlp[-1]
    common = nn.Sequential(
        cnn,
        MLP(
            in_features=cnn_out.shape[-1],
            out_features=hidden_dim,
            num_cells=list(num_cells_mlp)[:-1],
            activation_class=activation_class,
        ),
    )
    actor_head = nn.Linear(hidden_dim, action_dim)
    value_head = nn.Linear(hidden_dim, 1)

    # Orthogonal initialization with proper scaling (37 impl details #2 / #8).
    _init_orthogonal(common, gain=math.sqrt(2))
    _init_orthogonal(actor_head, gain=0.01)
    _init_orthogonal(value_head, gain=1.0)

    return common, actor_head, value_head


def NatureDQN(
    obs_shape: Sequence[int],
    num_actions: int,
    *,
    num_cells_cnn: Sequence[int] = (32, 64, 64),
    kernel_sizes: Sequence[int] = (8, 4, 3),
    strides: Sequence[int] = (4, 2, 1),
    num_cells_mlp: Sequence[int] = (512,),
    activation_class: Type[nn.Module] = nn.ReLU,
) -> nn.Module:
    """ConvNet -> MLP Q-network from Mnih et al. 2015 (\"Nature DQN\")."""
    cnn = ConvNet(
        activation_class=activation_class,
        num_cells=list(num_cells_cnn),
        kernel_sizes=list(kernel_sizes),
        strides=list(strides),
    )
    with torch.no_grad():
        cnn_out = cnn(torch.zeros(1, *obs_shape))
    mlp = MLP(
        in_features=cnn_out.shape[-1],
        out_features=num_actions,
        num_cells=list(num_cells_mlp),
        activation_class=activation_class,
    )
    return nn.Sequential(cnn, mlp)
