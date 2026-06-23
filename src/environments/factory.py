"""Environment factory for gymnasium-backed TorchRL envs.

Builds a (possibly vectorised) ``TransformedEnv`` from a small parameter
set and an explicit list of transform descriptors.

Each transform descriptor is a dict with a ``_target_`` key (a dotted path
to a ``torchrl.envs.transforms`` class) plus its constructor kwargs.
Transforms are instantiated fresh per ``make_env()`` call so each env has
independent transform state.
"""
from __future__ import annotations

import importlib
from contextlib import nullcontext
from functools import partial
from typing import Sequence


def make_env(
    name: str,
    num_envs: int = 1,
    device: str = "cpu",
    transforms: list | None = None,
    gym_kwargs: dict | None = None,
    gym_backend: str | None = None,
    atari_preprocessing: bool = False,
    fire_reset: bool = False,
    **_: object,
):
    """Build a (possibly vectorised) ``TransformedEnv`` for a gymnasium env.

    Args:
        name: gymnasium env name (e.g. ``"CartPole-v1"``).
        num_envs: number of parallel envs (>1 -> ``ParallelEnv``).
        device: target device string. ``ParallelEnv`` workers always run on
            CPU because CUDA contexts cannot survive ``fork``; the collector
            moves data to ``device`` after collection.
        transforms: list of ``_target_``-keyed dicts to apply on top of the
            base env. ``None`` or empty -> bare base env.
        gym_kwargs: extra kwargs passed straight to ``GymEnv`` (e.g.
            ``{"frame_skip": 4, "from_pixels": True}``).
        gym_backend: optional gym backend name for ``set_gym_backend``
            (e.g. ``"gymnasium"``); if ``None`` torchrl picks the default.
        atari_preprocessing: if ``True``, wrap the raw gym env with
            ``gymnasium.wrappers.AtariPreprocessing`` before passing it to
            ``GymWrapper``. This handles frame-skip with max-pooling (to
            suppress Atari flicker), grayscale, resize to 84×84, and
            terminal-on-life-loss.  When enabled, ``gym_kwargs`` should set
            ``frame_skip=1`` and ``from_pixels=True`` so that GymWrapper
            exposes the preprocessed frames as ``"pixels"``.
        fire_reset: if ``True``, wrap the env with ``FireResetEnv`` so that
            ``FIRE`` is pressed automatically on reset (required by
            Breakout and some other Atari games).
    """
    worker_device = "cpu" if num_envs > 1 else device

    env_fn = partial(
        _make_gymnasium_env,
        name=name,
        transforms=transforms,
        device=worker_device,
        gym_kwargs=gym_kwargs,
        gym_backend=gym_backend,
        atari_preprocessing=atari_preprocessing,
        fire_reset=fire_reset,
    )

    if num_envs > 1:
        from torchrl.envs import ParallelEnv

        return ParallelEnv(num_envs, env_fn, mp_start_method="spawn")
    return env_fn()


def _instantiate_transform(cfg: dict):
    """Instantiate a transform from a ``_target_``-keyed dict (no Hydra runtime)."""
    cfg = dict(cfg)  # copy — don't mutate the caller
    target = cfg.pop("_target_")
    module_path, class_name = target.rsplit(".", 1)
    cls = getattr(importlib.import_module(module_path), class_name)
    return cls(**cfg)


class FireResetEnv:
    """Gymnasium wrapper that presses FIRE on reset for games that need it.

    Some Atari games (e.g. Breakout) require pressing FIRE to start play.
    Without this wrapper the agent must waste exploration learning to press
    FIRE, which significantly slows training.

    If the environment's action space does not contain a FIRE action (action
    index 1), this wrapper is a no-op.
    """

    def __init__(self, env):
        self.env = env
        import gymnasium as gym
        assert isinstance(env.action_space, gym.spaces.Discrete), (
            "FireResetEnv only supports Discrete action spaces"
        )
        self._fire_action = 1  # FIRE is action 1 in ALE
        self._noop_action = 0  # NOOP is action 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Press FIRE to start the game
        obs, _, terminated, truncated, info = self.env.step(self._fire_action)
        if terminated or truncated:
            obs, info = self.env.reset(**kwargs)
        return obs, info

    def step(self, action):
        return self.env.step(action)

    def close(self):
        return self.env.close()

    def __getattr__(self, name):
        return getattr(self.env, name)


def _make_gymnasium_env(
    name: str,
    transforms: list | None,
    device: str,
    gym_kwargs: dict | None = None,
    gym_backend: str | None = None,
    atari_preprocessing: bool = False,
    fire_reset: bool = False,
):
    from torchrl.envs import GymEnv, GymWrapper, TransformedEnv
    from torchrl.envs.transforms import Compose

    if not atari_preprocessing:
        # Standard path: GymEnv with optional frame_skip
        backend_ctx = nullcontext()
        if gym_backend is not None:
            from torchrl.envs import set_gym_backend
            backend_ctx = set_gym_backend(gym_backend)

        with backend_ctx:
            base_env = GymEnv(name, device=device, **(gym_kwargs or {}))

        if not transforms:
            return base_env

        transform_objects = [_instantiate_transform(t) for t in transforms]
        return TransformedEnv(base_env, Compose(*transform_objects))

    # Atari path: build raw gym env → AtariPreprocessing → FireResetEnv → GymWrapper
    import gymnasium as gym
    from gymnasium.wrappers import AtariPreprocessing

    backend_ctx = nullcontext()
    if gym_backend is not None:
        from torchrl.envs import set_gym_backend
        backend_ctx = set_gym_backend(gym_backend)

    # Filter out torchrl/GymEnv-specific kwargs that gym.make doesn't understand.
    # When using AtariPreprocessing, frame skipping is handled by the wrapper,
    # so we set frameskip=1 on the raw gym env.
    _gym_kwargs = {
        k: v for k, v in (gym_kwargs or {}).items()
        if k not in ("frame_skip", "from_pixels", "pixels_only", "categorical_action_encoding")
    }
    _gym_kwargs.setdefault("frameskip", 1)

    with backend_ctx:
        # Register ALE envs if not already registered
        try:
            import ale_py
            gym.register_envs(ale_py)
        except ImportError:
            pass
        raw_env = gym.make(name, **_gym_kwargs)

    # Extract AtariPreprocessing kwargs from gym_kwargs or use defaults
    atari_kwargs = dict(
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        terminal_on_life_loss=True,
                        scale_obs=True,    # scale observations from [0, 255] to [0, 1]
        grayscale_obs=True,
        grayscale_newaxis=True,
    )
    raw_env = AtariPreprocessing(raw_env, **atari_kwargs)

    if fire_reset:
        raw_env = FireResetEnv(raw_env)

    base_env = GymWrapper(
        raw_env,
        device=device,
        categorical_action_encoding=False,
    )

    if not transforms:
        return base_env

    transform_objects = [_instantiate_transform(t) for t in transforms]
    return TransformedEnv(base_env, Compose(*transform_objects))
