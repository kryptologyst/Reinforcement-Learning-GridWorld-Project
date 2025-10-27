"""
Configuration management and logging utilities for RL experiments.

This module provides comprehensive configuration management using YAML,
logging setup with TensorBoard and Weights & Biases integration,
and experiment tracking capabilities.
"""

from typing import Dict, List, Tuple, Optional, Any, Union
import yaml
import json
import logging
import os
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime
import torch
import numpy as np
from tensorboardX import SummaryWriter
import wandb
from contextlib import contextmanager


@dataclass
class ExperimentConfig:
    """Main configuration class for RL experiments."""
    # Experiment metadata
    experiment_name: str = "rl_experiment"
    description: str = ""
    tags: List[str] = None
    
    # Environment configuration
    env_name: str = "GridWorld"
    env_config: Dict[str, Any] = None
    
    # Agent configuration
    agent_type: str = "q_learning"  # q_learning, ppo, sac, td3, dqn
    agent_config: Dict[str, Any] = None
    
    # Training configuration
    training_config: Dict[str, Any] = None
    
    # Logging configuration
    logging_config: Dict[str, Any] = None
    
    # Visualization configuration
    viz_config: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.tags is None:
            self.tags = []
        if self.env_config is None:
            self.env_config = {}
        if self.agent_config is None:
            self.agent_config = {}
        if self.training_config is None:
            self.training_config = {}
        if self.logging_config is None:
            self.logging_config = {}
        if self.viz_config is None:
            self.viz_config = {}


class ConfigManager:
    """Configuration manager for RL experiments."""
    
    def __init__(self, config_dir: str = "config"):
        """
        Initialize configuration manager.
        
        Args:
            config_dir: Directory to store configuration files
        """
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(exist_ok=True)
        
        # Default configurations
        self.default_configs = self._load_default_configs()
    
    def _load_default_configs(self) -> Dict[str, Dict[str, Any]]:
        """Load default configurations for different components."""
        return {
            "env": {
                "grid_size": 5,
                "start_pos": [0, 0],
                "goal_pos": [4, 4],
                "trap_positions": [[1, 3], [2, 2], [3, 1]],
                "goal_reward": 10.0,
                "trap_reward": -10.0,
                "step_reward": -0.1,
                "max_steps": 100
            },
            "q_learning": {
                "learning_rate": 0.1,
                "discount_factor": 0.9,
                "epsilon_start": 1.0,
                "epsilon_end": 0.01,
                "epsilon_decay": 0.995,
                "replay_buffer_size": 10000,
                "batch_size": 32,
                "use_neural_network": False
            },
            "ppo": {
                "learning_rate": 3e-4,
                "n_epochs": 10,
                "batch_size": 64,
                "clip_range": 0.2,
                "ent_coef": 0.0,
                "vf_coef": 0.5,
                "gamma": 0.99
            },
            "sac": {
                "learning_rate": 3e-4,
                "batch_size": 64,
                "buffer_size": 100000,
                "tau": 0.005,
                "target_update_interval": 1,
                "gamma": 0.99
            },
            "training": {
                "total_timesteps": 100000,
                "eval_frequency": 10000,
                "save_frequency": 50000,
                "log_frequency": 1000
            },
            "logging": {
                "use_tensorboard": True,
                "use_wandb": False,
                "log_level": "INFO",
                "save_logs": True
            }
        }
    
    def create_config(self, experiment_name: str, 
                     agent_type: str = "q_learning",
                     **kwargs) -> ExperimentConfig:
        """
        Create a new experiment configuration.
        
        Args:
            experiment_name: Name of the experiment
            agent_type: Type of agent to use
            **kwargs: Additional configuration parameters
            
        Returns:
            Experiment configuration object
        """
        config = ExperimentConfig(
            experiment_name=experiment_name,
            agent_type=agent_type
        )
        
        # Set default configurations
        config.env_config = self.default_configs["env"].copy()
        config.agent_config = self.default_configs[agent_type].copy()
        config.training_config = self.default_configs["training"].copy()
        config.logging_config = self.default_configs["logging"].copy()
        
        # Update with provided parameters
        for key, value in kwargs.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        return config
    
    def save_config(self, config: ExperimentConfig, filename: Optional[str] = None) -> str:
        """
        Save configuration to file.
        
        Args:
            config: Configuration to save
            filename: Filename to save to (optional)
            
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{config.experiment_name}_{timestamp}.yaml"
        
        filepath = self.config_dir / filename
        
        # Convert dataclass to dict for YAML serialization
        config_dict = asdict(config)
        
        with open(filepath, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
        
        return str(filepath)
    
    def load_config(self, filepath: str) -> ExperimentConfig:
        """
        Load configuration from file.
        
        Args:
            filepath: Path to configuration file
            
        Returns:
            Loaded configuration object
        """
        with open(filepath, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return ExperimentConfig(**config_dict)
    
    def list_configs(self) -> List[str]:
        """List all available configuration files."""
        return [f.name for f in self.config_dir.glob("*.yaml")]


class ExperimentLogger:
    """Comprehensive logging system for RL experiments."""
    
    def __init__(self, config: ExperimentConfig, log_dir: str = "logs"):
        """
        Initialize experiment logger.
        
        Args:
            config: Experiment configuration
            log_dir: Directory to store logs
        """
        self.config = config
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Create experiment-specific log directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_dir = self.log_dir / f"{config.experiment_name}_{timestamp}"
        self.experiment_dir.mkdir(exist_ok=True)
        
        # Setup logging
        self.logger = self._setup_logger()
        
        # Initialize external logging tools
        self.tensorboard_writer = None
        self.wandb_run = None
        
        if config.logging_config.get("use_tensorboard", True):
            self._setup_tensorboard()
        
        if config.logging_config.get("use_wandb", False):
            self._setup_wandb()
    
    def _setup_logger(self) -> logging.Logger:
        """Setup Python logging."""
        logger = logging.getLogger(self.config.experiment_name)
        logger.setLevel(getattr(logging, self.config.logging_config.get("log_level", "INFO")))
        
        # Remove existing handlers
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        # File handler
        log_file = self.experiment_dir / "experiment.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    def _setup_tensorboard(self) -> None:
        """Setup TensorBoard logging."""
        tb_dir = self.experiment_dir / "tensorboard"
        self.tensorboard_writer = SummaryWriter(str(tb_dir))
        self.logger.info(f"TensorBoard logging enabled: {tb_dir}")
    
    def _setup_wandb(self) -> None:
        """Setup Weights & Biases logging."""
        wandb.init(
            project="rl-gridworld",
            name=self.config.experiment_name,
            config=asdict(self.config),
            tags=self.config.tags
        )
        self.wandb_run = wandb.run
        self.logger.info("Weights & Biases logging enabled")
    
    def log_scalar(self, name: str, value: float, step: int) -> None:
        """
        Log scalar value.
        
        Args:
            name: Name of the metric
            value: Value to log
            step: Step number
        """
        if self.tensorboard_writer:
            self.tensorboard_writer.add_scalar(name, value, step)
        
        if self.wandb_run:
            wandb.log({name: value}, step=step)
        
        self.logger.debug(f"Logged {name}: {value} at step {step}")
    
    def log_histogram(self, name: str, values: np.ndarray, step: int) -> None:
        """
        Log histogram of values.
        
        Args:
            name: Name of the metric
            values: Values to create histogram from
            step: Step number
        """
        if self.tensorboard_writer:
            self.tensorboard_writer.add_histogram(name, values, step)
        
        if self.wandb_run:
            wandb.log({name: wandb.Histogram(values)}, step=step)
    
    def log_image(self, name: str, image: np.ndarray, step: int) -> None:
        """
        Log image.
        
        Args:
            name: Name of the image
            image: Image array
            step: Step number
        """
        if self.tensorboard_writer:
            self.tensorboard_writer.add_image(name, image, step)
        
        if self.wandb_run:
            wandb.log({name: wandb.Image(image)}, step=step)
    
    def log_text(self, name: str, text: str, step: int) -> None:
        """
        Log text.
        
        Args:
            name: Name of the text
            text: Text to log
            step: Step number
        """
        if self.tensorboard_writer:
            self.tensorboard_writer.add_text(name, text, step)
        
        if self.wandb_run:
            wandb.log({name: text}, step=step)
    
    def log_episode(self, episode: int, reward: float, length: int, 
                   additional_metrics: Optional[Dict[str, float]] = None) -> None:
        """
        Log episode statistics.
        
        Args:
            episode: Episode number
            reward: Episode reward
            length: Episode length
            additional_metrics: Additional metrics to log
        """
        self.log_scalar("episode/reward", reward, episode)
        self.log_scalar("episode/length", length, episode)
        
        if additional_metrics:
            for metric_name, metric_value in additional_metrics.items():
                self.log_scalar(f"episode/{metric_name}", metric_value, episode)
        
        self.logger.info(f"Episode {episode}: Reward={reward:.2f}, Length={length}")
    
    def log_training_step(self, step: int, loss: float, 
                         additional_metrics: Optional[Dict[str, float]] = None) -> None:
        """
        Log training step statistics.
        
        Args:
            step: Training step number
            loss: Training loss
            additional_metrics: Additional metrics to log
        """
        self.log_scalar("training/loss", loss, step)
        
        if additional_metrics:
            for metric_name, metric_value in additional_metrics.items():
                self.log_scalar(f"training/{metric_name}", metric_value, step)
    
    def save_checkpoint(self, agent, step: int, additional_data: Optional[Dict] = None) -> str:
        """
        Save training checkpoint.
        
        Args:
            agent: Agent to save
            step: Current step
            additional_data: Additional data to save
            
        Returns:
            Path to saved checkpoint
        """
        checkpoint_dir = self.experiment_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        
        checkpoint_path = checkpoint_dir / f"checkpoint_step_{step}.pt"
        
        checkpoint_data = {
            'step': step,
            'config': asdict(self.config),
            'timestamp': datetime.now().isoformat()
        }
        
        if additional_data:
            checkpoint_data.update(additional_data)
        
        # Save agent-specific data
        if hasattr(agent, 'save_model'):
            agent.save_model(str(checkpoint_path))
        else:
            torch.save(checkpoint_data, checkpoint_path)
        
        self.logger.info(f"Checkpoint saved: {checkpoint_path}")
        return str(checkpoint_path)
    
    def close(self) -> None:
        """Close all logging resources."""
        if self.tensorboard_writer:
            self.tensorboard_writer.close()
        
        if self.wandb_run:
            wandb.finish()
        
        self.logger.info("Experiment logging completed")


@contextmanager
def experiment_context(config: ExperimentConfig, log_dir: str = "logs"):
    """
    Context manager for experiment logging.
    
    Args:
        config: Experiment configuration
        log_dir: Directory to store logs
        
    Yields:
        ExperimentLogger instance
    """
    logger = ExperimentLogger(config, log_dir)
    try:
        yield logger
    finally:
        logger.close()
