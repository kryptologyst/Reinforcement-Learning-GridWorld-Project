"""
Advanced Reinforcement Learning Agents using Stable-Baselines3.

This module provides implementations of state-of-the-art RL algorithms
including PPO, SAC, TD3, and Rainbow DQN for comparison with Q-learning.
"""

from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO, SAC, TD3, DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.logger import configure
import logging
from dataclasses import dataclass


@dataclass
class AdvancedAgentConfig:
    """Configuration for advanced RL agents."""
    # Common parameters
    total_timesteps: int = 100000
    learning_rate: float = 3e-4
    batch_size: int = 64
    buffer_size: int = 100000
    gamma: float = 0.99
    
    # PPO specific
    ppo_n_epochs: int = 10
    ppo_clip_range: float = 0.2
    ppo_ent_coef: float = 0.0
    ppo_vf_coef: float = 0.5
    
    # SAC specific
    sac_tau: float = 0.005
    sac_target_update_interval: int = 1
    sac_target_entropy: str = "auto"
    
    # TD3 specific
    td3_policy_delay: int = 2
    td3_target_policy_noise: float = 0.2
    td3_target_noise_clip: float = 0.5
    
    # DQN specific
    dqn_exploration_fraction: float = 0.1
    dqn_exploration_final_eps: float = 0.05
    dqn_target_update_interval: int = 1000


class TrainingCallback(BaseCallback):
    """Custom callback for monitoring training progress."""
    
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_count = 0
    
    def _on_step(self) -> bool:
        """Called at each step during training."""
        # Log episode statistics
        if 'episode' in self.locals.get('infos', [{}])[0]:
            episode_info = self.locals['infos'][0]['episode']
            self.episode_rewards.append(episode_info['r'])
            self.episode_lengths.append(episode_info['l'])
            self.episode_count += 1
            
            if self.verbose > 0 and self.episode_count % 10 == 0:
                avg_reward = np.mean(self.episode_rewards[-10:])
                avg_length = np.mean(self.episode_lengths[-10:])
                print(f"Episode {self.episode_count}: Avg Reward = {avg_reward:.2f}, Avg Length = {avg_length:.2f}")
        
        return True


class AdvancedRLAgent:
    """
    Wrapper class for advanced RL agents using Stable-Baselines3.
    
    Supports PPO, SAC, TD3, and DQN algorithms with comprehensive
    training and evaluation capabilities.
    """
    
    def __init__(self, algorithm: str, env: gym.Env, config: Optional[AdvancedAgentConfig] = None,
                 device: str = "auto", seed: Optional[int] = None):
        """
        Initialize advanced RL agent.
        
        Args:
            algorithm: Algorithm to use ('ppo', 'sac', 'td3', 'dqn')
            env: Environment to train on
            config: Configuration for the agent
            device: Device to run on ('auto', 'cpu', 'cuda')
            seed: Random seed for reproducibility
        """
        self.algorithm = algorithm.lower()
        self.env = env
        self.config = config or AdvancedAgentConfig()
        self.device = device
        self.seed = seed
        
        # Set random seed
        if seed is not None:
            set_random_seed(seed)
        
        # Initialize agent
        self.agent = self._create_agent()
        
        # Training statistics
        self.training_stats = {
            'episode_rewards': [],
            'episode_lengths': [],
            'training_time': 0.0,
            'total_timesteps': 0
        }
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
    
    def _create_agent(self):
        """Create the specified RL agent."""
        if self.algorithm == 'ppo':
            return PPO(
                "MlpPolicy",
                self.env,
                learning_rate=self.config.learning_rate,
                n_epochs=self.config.ppo_n_epochs,
                batch_size=self.config.batch_size,
                clip_range=self.config.ppo_clip_range,
                ent_coef=self.config.ppo_ent_coef,
                vf_coef=self.config.ppo_vf_coef,
                gamma=self.config.gamma,
                device=self.device,
                verbose=1
            )
        
        elif self.algorithm == 'sac':
            return SAC(
                "MlpPolicy",
                self.env,
                learning_rate=self.config.learning_rate,
                batch_size=self.config.batch_size,
                buffer_size=self.config.buffer_size,
                tau=self.config.sac_tau,
                target_update_interval=self.config.sac_target_update_interval,
                target_entropy=self.config.sac_target_entropy,
                gamma=self.config.gamma,
                device=self.device,
                verbose=1
            )
        
        elif self.algorithm == 'td3':
            return TD3(
                "MlpPolicy",
                self.env,
                learning_rate=self.config.learning_rate,
                batch_size=self.config.batch_size,
                buffer_size=self.config.buffer_size,
                policy_delay=self.config.td3_policy_delay,
                target_policy_noise=self.config.td3_target_policy_noise,
                target_noise_clip=self.config.td3_target_noise_clip,
                gamma=self.config.gamma,
                device=self.device,
                verbose=1
            )
        
        elif self.algorithm == 'dqn':
            return DQN(
                "MlpPolicy",
                self.env,
                learning_rate=self.config.learning_rate,
                batch_size=self.config.batch_size,
                buffer_size=self.config.buffer_size,
                exploration_fraction=self.config.dqn_exploration_fraction,
                exploration_final_eps=self.config.dqn_exploration_final_eps,
                target_update_interval=self.config.dqn_target_update_interval,
                gamma=self.config.gamma,
                device=self.device,
                verbose=1
            )
        
        else:
            raise ValueError(f"Unsupported algorithm: {self.algorithm}")
    
    def train(self, total_timesteps: Optional[int] = None, 
              callback: Optional[BaseCallback] = None) -> None:
        """
        Train the agent.
        
        Args:
            total_timesteps: Number of timesteps to train
            callback: Custom callback for monitoring
        """
        total_timesteps = total_timesteps or self.config.total_timesteps
        
        # Create training callback
        if callback is None:
            callback = TrainingCallback(verbose=1)
        
        # Train the agent
        import time
        start_time = time.time()
        
        self.agent.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=True
        )
        
        training_time = time.time() - start_time
        
        # Update training statistics
        self.training_stats['training_time'] = training_time
        self.training_stats['total_timesteps'] = total_timesteps
        
        if hasattr(callback, 'episode_rewards'):
            self.training_stats['episode_rewards'] = callback.episode_rewards
            self.training_stats['episode_lengths'] = callback.episode_lengths
        
        self.logger.info(f"Training completed in {training_time:.2f} seconds")
    
    def evaluate(self, n_eval_episodes: int = 10, 
                 deterministic: bool = True) -> Dict[str, float]:
        """
        Evaluate the trained agent.
        
        Args:
            n_eval_episodes: Number of episodes to evaluate
            deterministic: Whether to use deterministic policy
            
        Returns:
            Dictionary with evaluation metrics
        """
        eval_env = Monitor(self.env)
        
        episode_rewards = []
        episode_lengths = []
        
        for _ in range(n_eval_episodes):
            obs, _ = eval_env.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            
            while not done:
                action, _ = self.agent.predict(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, _ = eval_env.step(action)
                episode_reward += reward
                episode_length += 1
                done = terminated or truncated
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
        
        eval_env.close()
        
        return {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'std_length': np.std(episode_lengths),
            'min_reward': np.min(episode_rewards),
            'max_reward': np.max(episode_rewards)
        }
    
    def predict(self, obs: np.ndarray, deterministic: bool = True) -> Tuple[int, np.ndarray]:
        """
        Predict action for given observation.
        
        Args:
            obs: Observation
            deterministic: Whether to use deterministic policy
            
        Returns:
            Action and action probabilities/logits
        """
        return self.agent.predict(obs, deterministic=deterministic)
    
    def save(self, filepath: str) -> None:
        """
        Save the trained model.
        
        Args:
            filepath: Path to save the model
        """
        self.agent.save(filepath)
    
    def load(self, filepath: str) -> None:
        """
        Load a trained model.
        
        Args:
            filepath: Path to load the model from
        """
        if self.algorithm == 'ppo':
            self.agent = PPO.load(filepath, env=self.env)
        elif self.algorithm == 'sac':
            self.agent = SAC.load(filepath, env=self.env)
        elif self.algorithm == 'td3':
            self.agent = TD3.load(filepath, env=self.env)
        elif self.algorithm == 'dqn':
            self.agent = DQN.load(filepath, env=self.env)
    
    def get_training_stats(self) -> Dict[str, Any]:
        """Get training statistics."""
        return self.training_stats.copy()


def compare_algorithms(env: gym.Env, algorithms: List[str], 
                      config: Optional[AdvancedAgentConfig] = None,
                      total_timesteps: int = 50000) -> Dict[str, Dict[str, Any]]:
    """
    Compare multiple RL algorithms on the same environment.
    
    Args:
        env: Environment to train on
        algorithms: List of algorithms to compare
        config: Configuration for agents
        total_timesteps: Number of timesteps to train each algorithm
        
    Returns:
        Dictionary with results for each algorithm
    """
    results = {}
    
    for algorithm in algorithms:
        print(f"\nTraining {algorithm.upper()}...")
        
        # Create agent
        agent = AdvancedRLAgent(algorithm, env, config)
        
        # Train agent
        agent.train(total_timesteps=total_timesteps)
        
        # Evaluate agent
        eval_results = agent.evaluate(n_eval_episodes=20)
        
        # Store results
        results[algorithm] = {
            'training_stats': agent.get_training_stats(),
            'evaluation': eval_results
        }
        
        print(f"{algorithm.upper()} Results:")
        print(f"  Mean Reward: {eval_results['mean_reward']:.2f} ± {eval_results['std_reward']:.2f}")
        print(f"  Mean Length: {eval_results['mean_length']:.2f} ± {eval_results['std_length']:.2f}")
    
    return results
