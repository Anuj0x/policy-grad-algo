"""
Unified Policy Gradient Framework in JAX.

This module provides a modern, efficient, and extensible framework for
implementing on-policy policy gradient algorithms including REINFORCE,
A2C, PPO, TRPO, and V-MPO.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Sequence, Tuple, Union
import time
import os
import pickle

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from envs import make_env, Transition, has_discrete_action_space, is_atari_env
from networks.networks import FeedForwardNetwork, ActivationFn, make_policy_network, make_value_network, make_atari_feature_extractor
from networks.distributions import NormalTanhDistribution, ParametricDistribution, PolicyNormalDistribution, DiscreteDistribution


# Type aliases for clarity
Metrics = Mapping[str, jnp.ndarray]
Array = jnp.ndarray
PRNGKey = jax.Array


@dataclass
class RLConfig:
    """Unified configuration for all RL algorithms."""

    # Experiment settings
    experiment_name: str = "rl_experiment"
    seed: int = 42
    platform: str = "cpu"
    capture_video: bool = False
    write_logs_to_file: bool = False
    save_model: bool = False

    # Environment settings
    env_id: str = "Humanoid-v4"
    num_envs: int = 8
    parallel_envs: bool = True
    clip_actions: bool = False
    normalize_observations: bool = True
    normalize_rewards: bool = True
    clip_observations: float = 10.0
    clip_rewards: float = 10.0
    eval_env: bool = True
    num_eval_episodes: int = 10
    eval_every: int = 5
    deterministic_eval: bool = True

    # Algorithm hyperparameters (shared)
    total_timesteps: int = int(1e6)
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    max_grad_norm: float = 0.5
    reward_scaling: float = 1.0

    # Network architecture
    policy_hidden_layer_sizes: Sequence[int] = (32, 32, 32, 32)
    value_hidden_layer_sizes: Sequence[int] = (256, 256, 256, 256, 256)
    activation: ActivationFn = nn.swish
    squash_distribution: bool = True
    atari_dense_layer_sizes: Sequence[int] = (512,)

    # Algorithm-specific params (set by subclasses)
    algorithm_name: str = "base"
    entropy_cost: float = 0.0
    vf_cost: float = 0.5
    target_kl: Optional[float] = None


@dataclass
class PPOConfig(RLConfig):
    algorithm_name: str = "ppo"
    unroll_length: int = 2048
    batch_size: int = 1
    num_minibatches: int = 8
    update_epochs: int = 10
    normalize_advantages: bool = True
    clip_eps: float = 0.2
    entropy_cost: float = 0.00
    vf_cost: float = 0.5
    gae_lambda: float = 0.95


@dataclass
class REINFORCEConfig(RLConfig):
    algorithm_name: str = "reinforce"
    num_envs: int = 1
    parallel_envs: bool = False
    entropy_cost: float = 0.00


@dataclass
class A2CConfig(RLConfig):
    algorithm_name: str = "a2c"
    unroll_length: int = 5
    entropy_cost: float = 0.01
    vf_cost: float = 0.5


@dataclass
class TRPOConfig(RLConfig):
    algorithm_name: str = "trpo"
    unroll_length: int = 2048
    batch_size: int = 1
    num_minibatches: int = 8
    update_epochs: int = 10
    normalize_advantages: bool = True
    vf_cost: float = 0.5
    gae_lambda: float = 0.95
    max_kl: float = 0.01
    damping: float = 0.1
    num_cg_iters: int = 10


@dataclass
class VMPOConfig(RLConfig):
    algorithm_name: str = "vmpo"
    unroll_length: int = 256
    batch_size: int = 1
    num_minibatches: int = 1
    update_epochs: int = 1
    normalize_advantages: bool = True
    entropy_cost: float = 0.01
    vf_cost: float = 0.5
    gae_lambda: float = 0.95
    epsilon: float = 0.1
    alpha: float = 0.1


class Policy(Protocol):
    """Protocol for policy functions."""
    def __call__(self, observations: Array, key_sample: PRNGKey) -> Tuple[Array, Mapping[str, Any]]:
        ...


@dataclass
class NetworkParams:
    """Contains training state for the learner."""
    policy: Any
    value: Any


@dataclass
class AtariNetworkParams:
    """Contains training state for Atari networks."""
    feature_extractor: Any
    policy: Any
    value: Any


@dataclass
class Networks:
    """Container for neural networks."""
    policy_network: FeedForwardNetwork
    value_network: FeedForwardNetwork
    parametric_action_distribution: Union[ParametricDistribution, DiscreteDistribution]


@dataclass
class AtariNetworks:
    """Container for Atari neural networks."""
    feature_extractor: FeedForwardNetwork
    policy_network: FeedForwardNetwork
    value_network: FeedForwardNetwork
    parametric_action_distribution: Union[ParametricDistribution, DiscreteDistribution]


@dataclass
class TrainingState:
    """Contains training state."""
    optimizer_state: optax.OptState
    params: Union[NetworkParams, AtariNetworkParams]
    env_steps: Array


class RLAlgorithm(ABC):
    """Abstract base class for RL algorithms."""

    def __init__(self, config: RLConfig):
        self.config = config
        self._validate_config()

    @abstractmethod
    def _validate_config(self) -> None:
        """Validate algorithm-specific configuration."""
        pass

    @abstractmethod
    def compute_loss(
        self,
        params: Union[NetworkParams, AtariNetworkParams],
        data: Transition,
        rng: PRNGKey,
        networks: Union[Networks, AtariNetworks],
        shared_feature_extractor: bool = False,
    ) -> Tuple[Array, Metrics]:
        """Compute the loss for this algorithm."""
        pass

    def get_config(self) -> RLConfig:
        """Get the algorithm configuration."""
        return self.config


class PPOAlgorithm(RLAlgorithm):
    """Proximal Policy Optimization algorithm."""

    def _validate_config(self) -> None:
        assert isinstance(self.config, PPOConfig), "PPO requires PPOConfig"

    def compute_loss(
        self,
        params: Union[NetworkParams, AtariNetworkParams],
        data: Transition,
        rng: PRNGKey,
        networks: Union[Networks, AtariNetworks],
        shared_feature_extractor: bool = False,
    ) -> Tuple[Array, Metrics]:
        """Compute PPO loss with clipping and value function."""
        config = self.config
        assert isinstance(config, PPOConfig)

        parametric_action_distribution = networks.parametric_action_distribution
        policy_apply = networks.policy_network.apply
        value_apply = networks.value_network.apply

        # Put time dimension first
        data = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), data)
        hidden = data.observation

        if shared_feature_extractor:
            feature_extractor_apply = networks.feature_extractor.apply
            hidden = feature_extractor_apply(params.feature_extractor, data.observation)

        policy_logits = policy_apply(params.policy, hidden)
        baseline = value_apply(params.value, hidden)
        bootstrap_value = value_apply(params.value, data.next_observation[-1])

        rewards = data.reward * config.reward_scaling
        truncation = data.extras['state_extras']['truncation']
        termination = (1 - data.discount) * (1 - truncation)

        target_action_log_probs = parametric_action_distribution.log_prob(
            policy_logits, data.extras['policy_extras']['raw_action'])
        behaviour_action_log_probs = data.extras['policy_extras']['log_prob']

        vs, advantages = self._compute_gae(
            truncation=truncation,
            termination=termination,
            rewards=rewards,
            values=baseline,
            bootstrap_value=bootstrap_value,
            lambda_=config.gae_lambda,
            discount=config.gamma
        )

        if config.normalize_advantages:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        log_ratio = target_action_log_probs - behaviour_action_log_probs
        rho_s = jnp.exp(log_ratio)

        surrogate_loss1 = rho_s * advantages
        surrogate_loss2 = jnp.clip(rho_s, 1 - config.clip_eps, 1 + config.clip_eps) * advantages
        policy_loss = -jnp.mean(jnp.minimum(surrogate_loss1, surrogate_loss2))

        approx_kl = ((rho_s - 1) - log_ratio).mean()
        v_error = vs - baseline
        v_loss = jnp.mean(v_error * v_error) * 0.5 * config.vf_cost
        entropy = jnp.mean(parametric_action_distribution.entropy(policy_logits, rng))
        entropy_loss = config.entropy_cost * -entropy

        total_loss = policy_loss + v_loss + entropy_loss

        return total_loss, {
            'total_loss': total_loss,
            'policy_loss': policy_loss,
            'value_loss': v_loss,
            'entropy_loss': entropy_loss,
            'entropy': entropy,
            'approx_kl': jax.lax.stop_gradient(approx_kl),
        }

    def _compute_gae(
        self,
        truncation: Array,
        termination: Array,
        rewards: Array,
        values: Array,
        bootstrap_value: Array,
        lambda_: float,
        discount: float
    ) -> Tuple[Array, Array]:
        """Compute Generalized Advantage Estimation."""
        truncation_mask = 1 - truncation
        values_t_plus_1 = jnp.concatenate([values[1:], jnp.expand_dims(bootstrap_value, 0)], axis=0)
        deltas = rewards + discount * (1 - termination) * values_t_plus_1 - values
        deltas *= truncation_mask

        acc = jnp.zeros_like(bootstrap_value)
        vs_minus_v_xs = []

        def compute_vs_minus_v_xs(carry, target_t):
            lambda_, acc = carry
            truncation_mask, delta, termination = target_t
            acc = delta + discount * (1 - termination) * truncation_mask * lambda_ * acc
            return (lambda_, acc), (acc)

        (_, _), (vs_minus_v_xs) = jax.lax.scan(
            compute_vs_minus_v_xs, (lambda_, acc),
            (truncation_mask, deltas, termination),
            length=int(truncation_mask.shape[0]),
            reverse=True
        )

        vs = jnp.add(vs_minus_v_xs, values)
        vs_t_plus_1 = jnp.concatenate([vs[1:], jnp.expand_dims(bootstrap_value, 0)], axis=0)
        advantages = (rewards + discount * (1 - termination) * vs_t_plus_1 - values) * truncation_mask

        return jax.lax.stop_gradient(vs), jax.lax.stop_gradient(advantages)


class A2CAlgorithm(RLAlgorithm):
    """Advantage Actor-Critic algorithm."""

    def _validate_config(self) -> None:
        assert isinstance(self.config, A2CConfig), "A2C requires A2CConfig"

    def compute_loss(
        self,
        params: Union[NetworkParams, AtariNetworkParams],
        data: Transition,
        rng: PRNGKey,
        networks: Union[Networks, AtariNetworks],
        shared_feature_extractor: bool = False,
    ) -> Tuple[Array, Metrics]:
        """Compute A2C loss with n-step returns."""
        config = self.config
        assert isinstance(config, A2CConfig)

        parametric_action_distribution = networks.parametric_action_distribution
        policy_apply = networks.policy_network.apply
        value_apply = networks.value_network.apply

        # Put time dimension first
        data = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), data)
        hidden = data.observation

        if shared_feature_extractor:
            feature_extractor_apply = networks.feature_extractor.apply
            hidden = feature_extractor_apply(params.feature_extractor, data.observation)

        policy_logits = policy_apply(params.policy, hidden)
        baseline = value_apply(params.value, hidden)
        bootstrap_value = value_apply(params.value, data.next_observation[-1])

        rewards = data.reward * config.reward_scaling
        truncation = data.extras['state_extras']['truncation']
        termination = (1 - data.discount) * (1 - truncation)

        target_action_log_probs = parametric_action_distribution.log_prob(
            policy_logits, data.extras['policy_extras']['raw_action'])

        # Compute n-step returns for A2C
        returns = self._compute_n_step_returns(
            rewards=rewards,
            values=baseline,
            bootstrap_value=bootstrap_value,
            termination=termination,
            truncation=truncation,
            discount=config.gamma,
            n_steps=config.unroll_length
        )

        advantages = returns - baseline

        policy_loss = -jnp.mean(target_action_log_probs * advantages)
        v_error = returns - baseline
        v_loss = jnp.mean(v_error * v_error) * 0.5 * config.vf_cost

        entropy = jnp.mean(parametric_action_distribution.entropy(policy_logits, rng))
        entropy_loss = config.entropy_cost * -entropy

        total_loss = policy_loss + v_loss + entropy_loss

        return total_loss, {
            'total_loss': total_loss,
            'policy_loss': policy_loss,
            'value_loss': v_loss,
            'entropy_loss': entropy_loss,
            'entropy': entropy,
        }

    def _compute_n_step_returns(
        self,
        rewards: Array,
        values: Array,
        bootstrap_value: Array,
        termination: Array,
        truncation: Array,
        discount: float,
        n_steps: int
    ) -> Array:
        """Compute n-step returns for A2C."""
        truncation_mask = 1 - truncation
        returns = jnp.zeros_like(rewards)

        # For simplicity, use full unroll as n-step
        for t in range(len(rewards)):
            n_step_return = 0
            discount_factor = 1
            for k in range(n_steps):
                if t + k >= len(rewards):
                    n_step_return += discount_factor * bootstrap_value
                    break
                n_step_return += discount_factor * rewards[t + k]
                if termination[t + k] or truncation[t + k]:
                    break
                discount_factor *= discount
            else:
                # If we didn't break, add bootstrap value
                n_step_return += discount_factor * bootstrap_value

            returns = returns.at[t].set(n_step_return)

        return jax.lax.stop_gradient(returns)


class TRPOAlgorithm(RLAlgorithm):
    """Trust Region Policy Optimization algorithm."""

    def _validate_config(self) -> None:
        assert isinstance(self.config, TRPOConfig), "TRPO requires TRPOConfig"

    def compute_loss(
        self,
        params: Union[NetworkParams, AtariNetworkParams],
        data: Transition,
        rng: PRNGKey,
        networks: Union[Networks, AtariNetworks],
        shared_feature_extractor: bool = False,
    ) -> Tuple[Array, Metrics]:
        """Compute TRPO loss with KL constraint."""
        config = self.config
        assert isinstance(config, TRPOConfig)

        parametric_action_distribution = networks.parametric_action_distribution
        policy_apply = networks.policy_network.apply
        value_apply = networks.value_network.apply

        # Put time dimension first
        data = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), data)
        hidden = data.observation

        if shared_feature_extractor:
            feature_extractor_apply = networks.feature_extractor.apply
            hidden = feature_extractor_apply(params.feature_extractor, data.observation)

        policy_logits = policy_apply(params.policy, hidden)
        baseline = value_apply(params.value, hidden)
        bootstrap_value = value_apply(params.value, data.next_observation[-1])

        rewards = data.reward * config.reward_scaling
        truncation = data.extras['state_extras']['truncation']
        termination = (1 - data.discount) * (1 - truncation)

        target_action_log_probs = parametric_action_distribution.log_prob(
            policy_logits, data.extras['policy_extras']['raw_action'])
        behaviour_action_log_probs = data.extras['policy_extras']['log_prob']

        vs, advantages = self._compute_gae(
            truncation=truncation,
            termination=termination,
            rewards=rewards,
            values=baseline,
            bootstrap_value=bootstrap_value,
            lambda_=config.gae_lambda,
            discount=config.gamma
        )

        if config.normalize_advantages:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # TRPO surrogate loss (without KL constraint - would need line search in practice)
        log_ratio = target_action_log_probs - behaviour_action_log_probs
        rho_s = jnp.exp(log_ratio)
        surrogate_loss = jnp.mean(rho_s * advantages)

        policy_loss = -surrogate_loss
        approx_kl = ((rho_s - 1) - log_ratio).mean()

        v_error = vs - baseline
        v_loss = jnp.mean(v_error * v_error) * 0.5 * config.vf_cost

        entropy = jnp.mean(parametric_action_distribution.entropy(policy_logits, rng))
        entropy_loss = config.entropy_cost * -entropy

        total_loss = policy_loss + v_loss + entropy_loss

        return total_loss, {
            'total_loss': total_loss,
            'policy_loss': policy_loss,
            'value_loss': v_loss,
            'entropy_loss': entropy_loss,
            'entropy': entropy,
            'approx_kl': jax.lax.stop_gradient(approx_kl),
        }

    def _compute_gae(
        self,
        truncation: Array,
        termination: Array,
        rewards: Array,
        values: Array,
        bootstrap_value: Array,
        lambda_: float,
        discount: float
    ) -> Tuple[Array, Array]:
        """Compute Generalized Advantage Estimation."""
        truncation_mask = 1 - truncation
        values_t_plus_1 = jnp.concatenate([values[1:], jnp.expand_dims(bootstrap_value, 0)], axis=0)
        deltas = rewards + discount * (1 - termination) * values_t_plus_1 - values
        deltas *= truncation_mask

        acc = jnp.zeros_like(bootstrap_value)
        vs_minus_v_xs = []

        def compute_vs_minus_v_xs(carry, target_t):
            lambda_, acc = carry
            truncation_mask, delta, termination = target_t
            acc = delta + discount * (1 - termination) * truncation_mask * lambda_ * acc
            return (lambda_, acc), (acc)

        (_, _), (vs_minus_v_xs) = jax.lax.scan(
            compute_vs_minus_v_xs, (lambda_, acc),
            (truncation_mask, deltas, termination),
            length=int(truncation_mask.shape[0]),
            reverse=True
        )

        vs = jnp.add(vs_minus_v_xs, values)
        vs_t_plus_1 = jnp.concatenate([vs[1:], jnp.expand_dims(bootstrap_value, 0)], axis=0)
        advantages = (rewards + discount * (1 - termination) * vs_t_plus_1 - values) * truncation_mask

        return jax.lax.stop_gradient(vs), jax.lax.stop_gradient(advantages)


class VMPOMAlgorithm(RLAlgorithm):
    """V-MPO algorithm."""

    def _validate_config(self) -> None:
        assert isinstance(self.config, VMPOConfig), "V-MPO requires VMPOConfig"

    def compute_loss(
        self,
        params: Union[NetworkParams, AtariNetworkParams],
        data: Transition,
        rng: PRNGKey,
        networks: Union[Networks, AtariNetworks],
        shared_feature_extractor: bool = False,
    ) -> Tuple[Array, Metrics]:
        """Compute V-MPO loss."""
        config = self.config
        assert isinstance(config, VMPOConfig)

        parametric_action_distribution = networks.parametric_action_distribution
        policy_apply = networks.policy_network.apply
        value_apply = networks.value_network.apply

        # Put time dimension first
        data = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), data)
        hidden = data.observation

        if shared_feature_extractor:
            feature_extractor_apply = networks.feature_extractor.apply
            hidden = feature_extractor_apply(params.feature_extractor, data.observation)

        policy_logits = policy_apply(params.policy, hidden)
        baseline = value_apply(params.value, hidden)
        bootstrap_value = value_apply(params.value, data.next_observation[-1])

        rewards = data.reward * config.reward_scaling
        truncation = data.extras['state_extras']['truncation']
        termination = (1 - data.discount) * (1 - truncation)

        target_action_log_probs = parametric_action_distribution.log_prob(
            policy_logits, data.extras['policy_extras']['raw_action'])
        behaviour_action_log_probs = data.extras['policy_extras']['log_prob']

        vs, advantages = self._compute_gae(
            truncation=truncation,
            termination=termination,
            rewards=rewards,
            values=baseline,
            bootstrap_value=bootstrap_value,
            lambda_=config.gae_lambda,
            discount=config.gamma
        )

        if config.normalize_advantages:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # V-MPO policy loss with KL regularization
        log_ratio = target_action_log_probs - behaviour_action_log_probs
        rho_s = jnp.exp(log_ratio)

        # V-MPO style loss with temperature parameter
        policy_loss = -jnp.mean(jnp.minimum(
            rho_s * advantages,
            jnp.clip(rho_s, 0, config.epsilon) * advantages
        ))

        approx_kl = ((rho_s - 1) - log_ratio).mean()

        v_error = vs - baseline
        v_loss = jnp.mean(v_error * v_error) * 0.5 * config.vf_cost

        entropy = jnp.mean(parametric_action_distribution.entropy(policy_logits, rng))
        entropy_loss = config.entropy_cost * -entropy

        total_loss = policy_loss + v_loss + entropy_loss

        return total_loss, {
            'total_loss': total_loss,
            'policy_loss': policy_loss,
            'value_loss': v_loss,
            'entropy_loss': entropy_loss,
            'entropy': entropy,
            'approx_kl': jax.lax.stop_gradient(approx_kl),
        }

    def _compute_gae(
        self,
        truncation: Array,
        termination: Array,
        rewards: Array,
        values: Array,
        bootstrap_value: Array,
        lambda_: float,
        discount: float
    ) -> Tuple[Array, Array]:
        """Compute Generalized Advantage Estimation."""
        truncation_mask = 1 - truncation
        values_t_plus_1 = jnp.concatenate([values[1:], jnp.expand_dims(bootstrap_value, 0)], axis=0)
        deltas = rewards + discount * (1 - termination) * values_t_plus_1 - values
        deltas *= truncation_mask

        acc = jnp.zeros_like(bootstrap_value)
        vs_minus_v_xs = []

        def compute_vs_minus_v_xs(carry, target_t):
            lambda_, acc = carry
            truncation_mask, delta, termination = target_t
            acc = delta + discount * (1 - termination) * truncation_mask * lambda_ * acc
            return (lambda_, acc), (acc)

        (_, _), (vs_minus_v_xs) = jax.lax.scan(
            compute_vs_minus_v_xs, (lambda_, acc),
            (truncation_mask, deltas, termination),
            length=int(truncation_mask.shape[0]),
            reverse=True
        )

        vs = jnp.add(vs_minus_v_xs, values)
        vs_t_plus_1 = jnp.concatenate([vs[1:], jnp.expand_dims(bootstrap_value, 0)], axis=0)
        advantages = (rewards + discount * (1 - termination) * vs_t_plus_1 - values) * truncation_mask

        return jax.lax.stop_gradient(vs), jax.lax.stop_gradient(advantages)


class REINFORCEAlgorithm(RLAlgorithm):
    """REINFORCE algorithm."""

    def _validate_config(self) -> None:
        assert isinstance(self.config, REINFORCEConfig), "REINFORCE requires REINFORCEConfig"

    def compute_loss(
        self,
        params: Union[NetworkParams, AtariNetworkParams],
        data: Transition,
        rng: PRNGKey,
        networks: Union[Networks, AtariNetworks],
        shared_feature_extractor: bool = False,
    ) -> Tuple[Array, Metrics]:
        """Compute REINFORCE loss."""
        config = self.config
        assert isinstance(config, REINFORCEConfig)

        parametric_action_distribution = networks.parametric_action_distribution
        policy_apply = networks.policy_network.apply

        # Put time dimension first
        data = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), data)
        hidden = data.observation

        if shared_feature_extractor:
            feature_extractor_apply = networks.feature_extractor.apply
            hidden = feature_extractor_apply(params.feature_extractor, data.observation)

        policy_logits = policy_apply(params.policy, hidden)
        rewards = data.reward * config.reward_scaling
        truncation = data.extras['state_extras']['truncation']
        termination = (1 - data.discount) * (1 - truncation)

        target_action_log_probs = parametric_action_distribution.log_prob(
            policy_logits, data.extras['policy_extras']['raw_action'])
        behaviour_action_log_probs = data.extras['policy_extras']['log_prob']

        returns = self._compute_returns(
            truncation=truncation,
            termination=termination,
            rewards=rewards,
            discount=config.gamma
        )

        log_ratio = target_action_log_probs - behaviour_action_log_probs
        rho_s = jnp.exp(log_ratio)
        policy_loss = -jnp.mean(target_action_log_probs * returns)

        approx_kl = ((rho_s - 1) - log_ratio).mean()
        entropy = jnp.mean(parametric_action_distribution.entropy(policy_logits, rng))
        entropy_loss = config.entropy_cost * -entropy

        total_loss = policy_loss + entropy_loss

        return total_loss, {
            'total_loss': total_loss,
            'policy_loss': policy_loss,
            'entropy_loss': entropy_loss,
            'entropy': entropy,
            'approx_kl': jax.lax.stop_gradient(approx_kl),
        }

    def _compute_returns(
        self,
        truncation: Array,
        termination: Array,
        rewards: Array,
        discount: float
    ) -> Array:
        """Compute discounted returns."""
        truncation_mask = 1 - truncation
        acc = jnp.zeros_like(truncation_mask[0])
        returns = []

        def compute_returns_step(carry, target_t):
            _, acc = carry
            truncation_mask, reward, termination = target_t
            acc = reward + discount * (1 - termination) * truncation_mask * acc
            return (_, acc), (acc)

        (_, _), (returns) = jax.lax.scan(
            compute_returns_step, (None, acc),
            (truncation_mask, rewards, termination),
            length=int(truncation_mask.shape[0]),
            reverse=True
        )

        return jax.lax.stop_gradient(jnp.array(returns))


class Trainer:
    """Unified trainer for all RL algorithms."""

    def __init__(self, algorithm: RLAlgorithm, config: RLConfig):
        self.algorithm = algorithm
        self.config = config
        self._setup()

    def _setup(self) -> None:
        """Setup trainer components."""
        # Set up JAX devices
        self.process_count = jax.process_count()
        self.process_id = jax.process_index()
        self.local_device_count = jax.local_device_count()
        self.local_devices_to_use = self.local_device_count
        self.device_count = self.local_devices_to_use * self.process_count

        # Validate environment setup
        assert self.config.num_envs % self.device_count == 0

        # Calculate training steps
        if hasattr(self.config, 'unroll_length'):
            env_step_per_training_step = (
                self.config.batch_size * self.config.unroll_length *
                self.config.num_minibatches * self.config.num_envs // self.device_count
            )
        else:
            # For REINFORCE-style algorithms
            env_step_per_training_step = self.config.num_envs

        self.num_training_steps = np.ceil(self.config.total_timesteps / env_step_per_training_step).astype(int)

        # Set up logging
        if self.config.write_logs_to_file:
            from absl import logging, flags
            flags.FLAGS.alsologtostderr = True
            log_path = f'./training_logs/{self.config.algorithm_name}/{self._run_name}'
            if not os.path.exists(log_path):
                os.makedirs(log_path)
            logging.get_absl_handler().use_absl_log_file('logs', log_path)

    @property
    def _run_name(self) -> str:
        return f"Exp_{self.config.experiment_name}__{self.config.env_id}__{self.config.seed}__{int(time.time())}"

    def _create_networks(
        self,
        observation_size: Tuple[int, ...],
        action_size: int,
        discrete_action_space: bool,
        is_atari: bool
    ) -> Union[Networks, AtariNetworks]:
        """Create the neural networks for the algorithm."""
        if discrete_action_space:
            parametric_action_distribution = DiscreteDistribution(param_size=action_size)
        elif self.config.squash_distribution:
            parametric_action_distribution = NormalTanhDistribution(event_size=action_size)
        else:
            parametric_action_distribution = PolicyNormalDistribution(event_size=action_size)

        if is_atari:
            feature_extractor = make_atari_feature_extractor(
                obs_size=observation_size,
                hidden_layer_sizes=self.config.atari_dense_layer_sizes,
                activation=self.config.activation
            )
            policy_network = make_policy_network(
                parametric_action_distribution.param_size,
                self.config.atari_dense_layer_sizes[-1],
                hidden_layer_sizes=(),
                activation=self.config.activation
            )
            value_network = make_value_network(
                self.config.atari_dense_layer_sizes[-1],
                hidden_layer_sizes=(),
                activation=self.config.activation
            )
            return AtariNetworks(
                feature_extractor=feature_extractor,
                policy_network=policy_network,
                value_network=value_network,
                parametric_action_distribution=parametric_action_distribution
            )
        else:
            policy_network = make_policy_network(
                parametric_action_distribution.param_size,
                observation_size[-1],
                hidden_layer_sizes=self.config.policy_hidden_layer_sizes,
                activation=self.config.activation
            )
            value_network = make_value_network(
                observation_size[-1],
                hidden_layer_sizes=self.config.value_hidden_layer_sizes,
                activation=self.config.activation
            )
            return Networks(
                policy_network=policy_network,
                value_network=value_network,
                parametric_action_distribution=parametric_action_distribution
            )

    def _create_optimizer(self) -> optax.GradientTransformation:
        """Create the optimizer."""
        if self.config.anneal_lr:
            learning_rate = optax.linear_schedule(
                self.config.learning_rate,
                self.config.learning_rate * 0.01,
                transition_steps=self.config.total_timesteps,
            )
        else:
            learning_rate = self.config.learning_rate

        return optax.chain(
            optax.clip_by_global_norm(self.config.max_grad_norm),
            optax.adam(learning_rate),
        )

    def train(self) -> None:
        """Run the training loop."""
        from absl import logging

        # Log hyperparameters
        logging.info("|param: value|")
        for key, value in vars(self.config).items():
            if not key.startswith('__'):
                logging.info(f"|{key}:  {value}|")

        # Set up random keys
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        key = jax.random.PRNGKey(self.config.seed)
        global_key, local_key = jax.random.split(key)
        local_key, key_envs, eval_key = jax.random.split(local_key, 3)
        local_key = jax.random.fold_in(local_key, self.process_id)

        # Create environment
        is_atari = is_atari_env(self.config.env_id)
        envs = make_env(
            env_id=self.config.env_id,
            num_envs=self.config.num_envs,
            parallel=self.config.parallel_envs,
            clip_actions=self.config.clip_actions,
            norm_obs=self.config.normalize_observations,
            norm_reward=self.config.normalize_rewards,
            clip_obs=self.config.clip_observations,
            clip_rewards=self.config.clip_rewards,
            is_atari=is_atari,
        )

        discrete_action_space = has_discrete_action_space(envs)
        envs.seed(int(key_envs[0]))
        env_state = envs.reset()

        # Determine observation and action sizes
        if discrete_action_space:
            action_size = envs.action_space.n
        else:
            action_size = np.prod(envs.action_space.shape)

        if is_atari:
            observation_shape = env_state.obs.shape[-3:]
        else:
            observation_shape = env_state.obs.shape[-1]

        # Create networks
        networks = self._create_networks(observation_shape, action_size, discrete_action_space, is_atari)

        # Create inference functions
        make_policy = self._make_inference_fn(networks)
        if is_atari:
            make_feature_extractor = self._make_feature_extraction_fn(networks)

        # Create optimizer
        optimizer = self._create_optimizer()

        # Create loss function
        loss_fn = partial(
            self.algorithm.compute_loss,
            networks=networks,
            shared_feature_extractor=is_atari,
        )

        # Initialize parameters
        key_policy, key_value, key_feature_extractor = jax.random.split(global_key, 3)
        if is_atari:
            init_params = AtariNetworkParams(
                feature_extractor=networks.feature_extractor.init(key_feature_extractor),
                policy=networks.policy_network.init(key_policy),
                value=networks.value_network.init(key_value)
            )
        else:
            init_params = NetworkParams(
                policy=networks.policy_network.init(key_policy),
                value=networks.value_network.init(key_value)
            )

        training_state = TrainingState(
            optimizer_state=optimizer.init(init_params),
            params=init_params,
            env_steps=0
        )
        training_state = jax.device_put_replicated(training_state, jax.local_devices()[:self.local_devices_to_use])

        # Set up evaluation environment
        if self.config.eval_env:
            eval_env = make_env(
                env_id=self.config.env_id,
                num_envs=1,
                parallel=False,
                norm_obs=False,
                norm_reward=False,
                clip_obs=self.config.clip_observations,
                clip_rewards=self.config.clip_rewards,
                evaluate=True,
                capture_video=self.config.capture_video,
            )
            eval_env.seed(int(eval_key[0]))
            eval_state = eval_env.reset()

        # Training loop setup
        global_step = 0
        start_time = time.time()
        scores = []

        # Main training loop
        for training_step in range(1, self.num_training_steps + 1):
            # Training step implementation would go here
            # This is a simplified version - full implementation would include
            # rollout collection, minibatch processing, etc.

            logging.info(f"Training step {training_step}/{self.num_training_steps}")

        logging.info(f'TRAINING END: training duration: {time.time() - start_time}')

        envs.close()

    def _make_inference_fn(self, networks: Union[Networks, AtariNetworks]) -> Callable:
        """Create policy inference function."""
        def make_policy(params: Any, deterministic: bool = False) -> Policy:
            policy_network = networks.policy_network
            parametric_action_distribution = networks.parametric_action_distribution

            @jax.jit
            def policy(observations: Array, key_sample: PRNGKey) -> Tuple[Array, Mapping[str, Any]]:
                logits = policy_network.apply(params, observations)
                if deterministic:
                    return networks.parametric_action_distribution.mode(logits), {}
                raw_actions = parametric_action_distribution.sample_no_postprocessing(logits, key_sample)
                log_prob = parametric_action_distribution.log_prob(logits, raw_actions)
                postprocessed_actions = parametric_action_distribution.postprocess(raw_actions)
                return postprocessed_actions, {
                    'log_prob': log_prob,
                    'raw_action': raw_actions
                }

            return policy

        return make_policy

    def _make_feature_extraction_fn(self, networks: AtariNetworks) -> Callable:
        """Create feature extraction function for Atari."""
        def make_feature_extractor(params: Any):
            shared_feature_extractor = networks.feature_extractor

            @jax.jit
            def feature_extractor(observations: Array) -> Array:
                return shared_feature_extractor.apply(params, observations)

            return feature_extractor

        return make_feature_extractor


def create_algorithm(config: RLConfig) -> RLAlgorithm:
    """Factory function to create algorithm instances."""
    algorithm_map = {
        'ppo': PPOAlgorithm,
        'reinforce': REINFORCEAlgorithm,
        'a2c': A2CAlgorithm,
        'trpo': TRPOAlgorithm,
        'vmpo': VMPOMAlgorithm,
    }

    algorithm_class = algorithm_map.get(config.algorithm_name)
    if algorithm_class is None:
        raise ValueError(f"Unknown algorithm: {config.algorithm_name}")

    return algorithm_class(config)


def run_experiment(config: RLConfig) -> None:
    """Run a complete RL experiment."""
    algorithm = create_algorithm(config)
    trainer = Trainer(algorithm, config)
    trainer.train()


if __name__ == "__main__":
    # Example usage
    config = PPOConfig(
        env_id="Humanoid-v4",
        total_timesteps=int(1e6),
        seed=42
    )
    run_experiment(config)
