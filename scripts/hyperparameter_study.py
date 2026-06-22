"""PPO Hyperparameter Study on CartPole-v1.

Varies one hyperparameter at a time while keeping the others at defaults.
Records periodic evaluation returns for each (param, value, seed) triple
and writes everything to a CSV for analysis in Quarto notebooks.

Usage:
    python scripts/hyperparameter_study.py
    python scripts/hyperparameter_study.py --total_frames 50000 --seeds 1 2 3
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

# ── Study design ────────────────────────────────────────────────────────────

# Default PPO CartPole hyperparameters (from configs/algorithm/ppo.yaml).
DEFAULTS: dict[str, float] = {
    "clip_epsilon": 0.2,
    "gae_lambda": 0.95,
    "entropy_coeff": 0.0,
    "critic_coeff": 1.0,
}

# Values to sweep for each parameter (one-at-a-time design).
SWEEP: dict[str, list[float]] = {
    "clip_epsilon":  [0.05, 0.1, 0.2, 0.3, 0.4],
    "gae_lambda":    [0.80, 0.90, 0.95, 0.99, 1.0],
    "entropy_coeff": [0.0,  0.01, 0.05, 0.1,  0.5],
    "critic_coeff":  [0.1,  0.25, 0.5,  1.0,  2.0],
}

# Fixed study parameters.
STUDY_PARAMS = dict(
    total_frames=30_000,
    frames_per_batch=1024,
    num_envs=4,
    log_every_n_steps=999_999,   # suppress trainer logging
    mini_batch_size=64,
    num_epochs=4,
)

OUTPUT_DIR = Path("notebooks/data")


# ── Training loop with periodic evaluation ─────────────────────────────────


def run_one_config(
    overrides: list[str],
    eval_every: int = 5_000,
    num_eval_episodes: int = 10,
) -> list[dict[str, Any]]:
    """Train one config and return a list of evaluation records.

    Each record is a flat dict with the eval metrics plus the current step
    and training losses.
    """
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.utils import get_class, instantiate

    from src.environments.environment import Environment
    from src.utils.seeding import seed_everything

    CONFIGS_DIR = str(Path("configs").resolve())
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=CONFIGS_DIR, version_base="1.3"):
        cfg = compose(config_name="train", overrides=overrides)

    seed_everything(int(cfg.trainer.seed))

    env_kwargs = {
        k: v
        for k, v in OmegaConf.to_container(cfg.environment, resolve=True).items()
        if k != "_target_"
    }
    environment = Environment(**env_kwargs)
    algorithm = instantiate(cfg.algorithm, device=None)

    TrainerClass = get_class(cfg.trainer._target_)
    trainer = TrainerClass(
        cfg=cfg,
        algorithm=algorithm,
        environment=environment,
    )
    trainer.callbacks = []  # no loggers, no checkpoints, no progress bar
    trainer.setup()

    records: list[dict[str, Any]] = []
    collector_iter = iter(trainer.collector)

    while True:
        try:
            batch = next(collector_iter)
        except StopIteration:
            break

        batch_frames = batch.numel()
        trainer._step += batch_frames
        metrics = trainer.algorithm.step(batch)

        # Periodic + final evaluation.
        crossed = (trainer._step - batch_frames) // eval_every < trainer._step // eval_every
        is_last = trainer._step >= int(cfg.trainer.total_frames)
        if crossed or is_last:
            eval_metrics = trainer.evaluate(num_eval_episodes)
            record = {
                "step": trainer._step,
                "eval_return_mean": eval_metrics["eval/return_mean"],
                "eval_return_std": eval_metrics["eval/return_std"],
                "train_loss_objective": metrics.get("train/loss_objective", float("nan")),
                "train_loss_critic": metrics.get("train/loss_critic", float("nan")),
                "train_loss_entropy": metrics.get("train/loss_entropy", float("nan")),
            }
            records.append(record)

    trainer.collector.shutdown()
    return records


# ── Main ────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="PPO CartPole hyperparameter study")
    parser.add_argument("--total_frames", type=int, default=STUDY_PARAMS["total_frames"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--eval_every", type=int, default=5_000)
    parser.add_argument("--num_eval_episodes", type=int, default=10)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "ppo_cartpole_study.csv"

    fieldnames = [
        "param_name",
        "param_value",
        "seed",
        "step",
        "eval_return_mean",
        "eval_return_std",
        "train_loss_objective",
        "train_loss_critic",
        "train_loss_entropy",
    ]

    # Append mode: if the CSV already exists, continue from where we left off
    # (skip configs that already have rows).
    existing: set[tuple[str, float, int]] = set()
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing.add((row["param_name"], float(row["param_value"]), int(row["seed"])))
        print(f"Found {len(existing)} existing runs in {csv_path}, will skip those.")

    total_runs = sum(len(vals) for vals in SWEEP.values()) * len(args.seeds)
    run_idx = 0

    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not csv_path.exists() or csv_path.stat().st_size == 0:
            writer.writeheader()

        for param_name, values in SWEEP.items():
            for value in values:
                for seed in args.seeds:
                    run_idx += 1
                    key = (param_name, value, seed)
                    if key in existing:
                        print(f"[{run_idx}/{total_runs}] SKIP  {param_name}={value} seed={seed} (already done)")
                        continue

                    # Build overrides: start from defaults, override the swept param.
                    overrides = [
                        "experiment=ppo/cartpole",
                        "logger=[]",
                        "trainer.accelerator=cpu",
                        "trainer.devices=[0]",
                        "checkpoint.save_dir=/tmp/hydra_study",
                        "checkpoint.save_last=false",
                        "checkpoint.save_every_n_steps=999999999",
                        "hydra.run.dir=/tmp/hydra_study",
                        f"trainer.total_frames={args.total_frames}",
                        f"trainer.seed={seed}",
                        f"trainer.num_envs={STUDY_PARAMS['num_envs']}",
                        f"trainer.log_every_n_steps={STUDY_PARAMS['log_every_n_steps']}",
                        f"algorithm.frames_per_batch={STUDY_PARAMS['frames_per_batch']}",
                        f"algorithm.mini_batch_size={STUDY_PARAMS['mini_batch_size']}",
                        f"algorithm.num_epochs={STUDY_PARAMS['num_epochs']}",
                    ]

                    # Apply all defaults so non-swept params are at their standard values.
                    for dk, dv in DEFAULTS.items():
                        overrides.append(f"algorithm.{dk}={dv}")
                    # Override the swept parameter.
                    overrides.append(f"algorithm.{param_name}={value}")

                    print(f"[{run_idx}/{total_runs}] RUN   {param_name}={value} seed={seed} ...", end=" ", flush=True)
                    t0 = time.perf_counter()

                    records = run_one_config(
                        overrides,
                        eval_every=args.eval_every,
                        num_eval_episodes=args.num_eval_episodes,
                    )

                    elapsed = time.perf_counter() - t0
                    final_return = records[-1]["eval_return_mean"] if records else float("nan")
                    print(f"done ({elapsed:.1f}s, final_return={final_return:.1f})")

                    for rec in records:
                        row = {
                            "param_name": param_name,
                            "param_value": value,
                            "seed": seed,
                            **rec,
                        }
                        writer.writerow(row)
                    f.flush()

    print(f"\nResults saved to {csv_path}")


if __name__ == "__main__":
    main()