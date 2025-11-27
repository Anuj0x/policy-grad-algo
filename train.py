#!/usr/bin/env python3
"""
Minimal training script for the unified Policy Gradient Framework.

This script provides simple examples of how to train different RL algorithms
using the modernized framework.
"""

from absl import app, flags
from rl_framework import (
    PPOConfig, REINFORCEConfig, A2CConfig, TRPOConfig, VMPOConfig,
    run_experiment
)

FLAGS = flags.FLAGS

flags.DEFINE_string('algorithm', 'ppo', 'Algorithm to run: ppo, reinforce, a2c, trpo, vmpo')
flags.DEFINE_string('env_id', 'Humanoid-v4', 'Environment ID')
flags.DEFINE_integer('total_timesteps', int(1e6), 'Total training timesteps')
flags.DEFINE_integer('seed', 42, 'Random seed')
flags.DEFINE_boolean('cpu', False, 'Force CPU training')


def create_config(algorithm: str, env_id: str, total_timesteps: int, seed: int) -> object:
    """Create algorithm configuration based on command line arguments."""

    base_config = {
        'env_id': env_id,
        'total_timesteps': total_timesteps,
        'seed': seed,
        'platform': 'cpu' if FLAGS.cpu else 'gpu',
    }

    if algorithm == 'ppo':
        return PPOConfig(**base_config)
    elif algorithm == 'reinforce':
        return REINFORCEConfig(**base_config)
    elif algorithm == 'a2c':
        return A2CConfig(**base_config)
    elif algorithm == 'trpo':
        return TRPOConfig(**base_config)
    elif algorithm == 'vmpo':
        return VMPOConfig(**base_config)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")


def main(_):
    """Main training function."""
    config = create_config(
        algorithm=FLAGS.algorithm,
        env_id=FLAGS.env_id,
        total_timesteps=FLAGS.total_timesteps,
        seed=FLAGS.seed
    )

    print(f"Starting {FLAGS.algorithm.upper()} training on {FLAGS.env_id}")
    print(f"Total timesteps: {FLAGS.total_timesteps:,}")
    print(f"Seed: {FLAGS.seed}")

    run_experiment(config)


if __name__ == '__main__':
    app.run(main)
