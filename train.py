"""
Main training script for reinforcement learning experiments.

This module provides a comprehensive training pipeline with support for
multiple algorithms, configuration management, logging, and visualization.
"""

import argparse
import sys
import os
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np
import torch
import logging
from datetime import datetime

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.envs.gridworld import GridWorldEnv, GridWorldConfig, make_gridworld_env
from src.agents.q_learning import QLearningAgent, QLearningConfig
from src.agents.advanced_rl import AdvancedRLAgent, AdvancedAgentConfig, compare_algorithms
from src.utils.visualization import RLVisualizer, PlotConfig
from src.utils.config import ConfigManager, ExperimentConfig, experiment_context


def setup_logging(level: str = "INFO") -> None:
    """Setup basic logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
        ]
    )


def train_q_learning(env: GridWorldEnv, config: ExperimentConfig, logger) -> Dict[str, Any]:
    """
    Train Q-learning agent.
    
    Args:
        env: GridWorld environment
        config: Experiment configuration
        logger: Experiment logger
        
    Returns:
        Training results
    """
    agent_config = QLearningConfig(**config.agent_config)
    agent = QLearningAgent(
        state_dim=2,  # Grid world coordinates
        action_dim=4,  # 4 actions
        config=agent_config,
        use_neural_network=agent_config.use_neural_network
    )
    
    # Set grid size for tabular Q-learning
    if not agent_config.use_neural_network:
        agent.set_grid_size(env.grid_size)
    
    # Training parameters
    episodes = config.training_config.get('episodes', 1000)
    eval_frequency = config.training_config.get('eval_frequency', 100)
    
    episode_rewards = []
    episode_lengths = []
    
    logger.logger.info(f"Starting Q-learning training for {episodes} episodes")
    
    for episode in range(episodes):
        obs, _ = env.reset()
        total_reward = 0
        step_count = 0
        done = False
        
        while not done:
            action = agent.select_action(obs, training=True)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Store transition
            agent.store_transition(obs, action, reward, next_obs, done)
            
            # Learn from experience
            loss = agent.learn()
            
            obs = next_obs
            total_reward += reward
            step_count += 1
            
            # Log training step
            if loss is not None and step_count % 100 == 0:
                logger.log_training_step(step_count, loss)
        
        episode_rewards.append(total_reward)
        episode_lengths.append(step_count)
        
        # Log episode
        logger.log_episode(episode, total_reward, step_count)
        
        # Update epsilon
        agent.update_epsilon()
        
        # Evaluation
        if episode % eval_frequency == 0:
            eval_reward = evaluate_agent(agent, env, n_episodes=10)
            logger.log_scalar("evaluation/mean_reward", eval_reward, episode)
            logger.logger.info(f"Episode {episode}: Eval Reward = {eval_reward:.2f}")
        
        # Save checkpoint
        if episode % config.training_config.get('save_frequency', 500) == 0:
            logger.save_checkpoint(agent, episode)
    
    return {
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'agent': agent,
        'final_q_table': agent.q_table if not agent_config.use_neural_network else None
    }


def train_advanced_agent(env: GridWorldEnv, config: ExperimentConfig, logger) -> Dict[str, Any]:
    """
    Train advanced RL agent (PPO, SAC, TD3, DQN).
    
    Args:
        env: GridWorld environment
        config: Experiment configuration
        logger: Experiment logger
        
    Returns:
        Training results
    """
    agent_config = AdvancedAgentConfig(**config.agent_config)
    agent = AdvancedRLAgent(
        algorithm=config.agent_type,
        env=env,
        config=agent_config
    )
    
    # Train agent
    total_timesteps = config.training_config.get('total_timesteps', 50000)
    agent.train(total_timesteps=total_timesteps)
    
    # Evaluate agent
    eval_results = agent.evaluate(n_eval_episodes=20)
    
    logger.logger.info(f"Training completed. Final evaluation: {eval_results}")
    
    return {
        'agent': agent,
        'evaluation': eval_results,
        'training_stats': agent.get_training_stats()
    }


def evaluate_agent(agent, env: GridWorldEnv, n_episodes: int = 10) -> float:
    """
    Evaluate agent performance.
    
    Args:
        agent: Trained agent
        env: Environment
        n_episodes: Number of episodes to evaluate
        
    Returns:
        Mean episode reward
    """
    total_rewards = []
    
    for _ in range(n_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            if hasattr(agent, 'predict'):
                action, _ = agent.predict(obs, deterministic=True)
            else:
                action = agent.select_action(obs, training=False)
            
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        
        total_rewards.append(episode_reward)
    
    return np.mean(total_rewards)


def run_experiment(config: ExperimentConfig, render: bool = False) -> Dict[str, Any]:
    """
    Run a complete RL experiment.
    
    Args:
        config: Experiment configuration
        render: Whether to render the environment
        
    Returns:
        Experiment results
    """
    # Create environment
    env_config = GridWorldConfig(**config.env_config)
    env = make_gridworld_env(env_config, render_mode="human" if render else None)
    
    # Run experiment with logging
    with experiment_context(config) as logger:
        logger.logger.info(f"Starting experiment: {config.experiment_name}")
        logger.logger.info(f"Agent type: {config.agent_type}")
        logger.logger.info(f"Environment: {config.env_name}")
        
        # Train agent based on type
        if config.agent_type == "q_learning":
            results = train_q_learning(env, config, logger)
        else:
            results = train_advanced_agent(env, config, logger)
        
        # Final evaluation
        if config.agent_type == "q_learning":
            final_eval = evaluate_agent(results['agent'], env, n_episodes=20)
            results['final_evaluation'] = {'mean_reward': final_eval}
        else:
            results['final_evaluation'] = results['evaluation']
        
        logger.logger.info(f"Experiment completed. Final reward: {results['final_evaluation']['mean_reward']:.2f}")
        
        # Save results
        results['config'] = config
        results['timestamp'] = datetime.now().isoformat()
        
        return results
    
    env.close()


def compare_all_algorithms(env_config: Dict[str, Any], 
                          training_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compare all available algorithms on the same environment.
    
    Args:
        env_config: Environment configuration
        training_config: Training configuration
        
    Returns:
        Comparison results
    """
    env = make_gridworld_env(GridWorldConfig(**env_config))
    
    algorithms = ['q_learning', 'ppo', 'sac', 'dqn']
    results = {}
    
    for algorithm in algorithms:
        print(f"\nTraining {algorithm.upper()}...")
        
        config = ExperimentConfig(
            experiment_name=f"comparison_{algorithm}",
            agent_type=algorithm,
            env_config=env_config,
            training_config=training_config
        )
        
        if algorithm == 'q_learning':
            agent_config = QLearningConfig()
            agent = QLearningAgent(2, 4, agent_config, use_neural_network=False)
            agent.set_grid_size(env.grid_size)
            
            # Simple training loop
            episodes = training_config.get('episodes', 500)
            episode_rewards = []
            
            for episode in range(episodes):
                obs, _ = env.reset()
                total_reward = 0
                done = False
                
                while not done:
                    action = agent.select_action(obs, training=True)
                    next_obs, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    
                    agent.store_transition(obs, action, reward, next_obs, done)
                    agent.learn()
                    
                    obs = next_obs
                    total_reward += reward
                
                episode_rewards.append(total_reward)
                agent.update_epsilon()
            
            eval_reward = evaluate_agent(agent, env, n_episodes=20)
            results[algorithm] = {
                'episode_rewards': episode_rewards,
                'evaluation': {'mean_reward': eval_reward}
            }
        else:
            # Use advanced agents
            agent_config = AdvancedAgentConfig()
            agent = AdvancedRLAgent(algorithm, env, agent_config)
            agent.train(total_timesteps=training_config.get('total_timesteps', 20000))
            eval_results = agent.evaluate(n_eval_episodes=20)
            results[algorithm] = {
                'evaluation': eval_results,
                'training_stats': agent.get_training_stats()
            }
    
    env.close()
    return results


def main():
    """Main entry point for the training script."""
    parser = argparse.ArgumentParser(description="RL GridWorld Training")
    
    # Experiment configuration
    parser.add_argument("--experiment-name", type=str, default="gridworld_experiment",
                       help="Name of the experiment")
    parser.add_argument("--agent-type", type=str, default="q_learning",
                       choices=["q_learning", "ppo", "sac", "td3", "dqn"],
                       help="Type of RL agent to use")
    parser.add_argument("--compare-all", action="store_true",
                       help="Compare all available algorithms")
    
    # Environment configuration
    parser.add_argument("--grid-size", type=int, default=5,
                       help="Size of the grid world")
    parser.add_argument("--episodes", type=int, default=1000,
                       help="Number of training episodes")
    parser.add_argument("--total-timesteps", type=int, default=50000,
                       help="Total timesteps for advanced agents")
    
    # Training configuration
    parser.add_argument("--learning-rate", type=float, default=0.1,
                       help="Learning rate")
    parser.add_argument("--epsilon-start", type=float, default=1.0,
                       help="Starting epsilon for exploration")
    parser.add_argument("--epsilon-end", type=float, default=0.01,
                       help="Ending epsilon for exploration")
    
    # Logging and visualization
    parser.add_argument("--render", action="store_true",
                       help="Render the environment during training")
    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    parser.add_argument("--use-wandb", action="store_true",
                       help="Use Weights & Biases for logging")
    
    # Configuration management
    parser.add_argument("--config-file", type=str, default=None,
                       help="Path to configuration file")
    parser.add_argument("--save-config", type=str, default=None,
                       help="Path to save configuration file")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    try:
        if args.compare_all:
            # Compare all algorithms
            logger.info("Comparing all algorithms...")
            
            env_config = {
                "grid_size": args.grid_size,
                "start_pos": [0, 0],
                "goal_pos": [args.grid_size-1, args.grid_size-1]
            }
            
            training_config = {
                "episodes": args.episodes,
                "total_timesteps": args.total_timesteps
            }
            
            results = compare_all_algorithms(env_config, training_config)
            
            # Print comparison results
            print("\n" + "="*50)
            print("ALGORITHM COMPARISON RESULTS")
            print("="*50)
            for algorithm, result in results.items():
                mean_reward = result['evaluation']['mean_reward']
                print(f"{algorithm.upper():12}: {mean_reward:8.2f}")
            
            # Create visualization
            visualizer = RLVisualizer()
            visualizer.plot_algorithm_comparison(results, save_path="algorithm_comparison.png")
            
        else:
            # Single experiment
            config_manager = ConfigManager()
            
            if args.config_file:
                # Load configuration from file
                config = config_manager.load_config(args.config_file)
            else:
                # Create configuration from arguments
                config = config_manager.create_config(
                    experiment_name=args.experiment_name,
                    agent_type=args.agent_type,
                    env_config={
                        "grid_size": args.grid_size,
                        "start_pos": [0, 0],
                        "goal_pos": [args.grid_size-1, args.grid_size-1]
                    },
                    agent_config={
                        "learning_rate": args.learning_rate,
                        "epsilon_start": args.epsilon_start,
                        "epsilon_end": args.epsilon_end
                    },
                    training_config={
                        "episodes": args.episodes,
                        "total_timesteps": args.total_timesteps
                    },
                    logging_config={
                        "use_wandb": args.use_wandb
                    }
                )
            
            # Save configuration if requested
            if args.save_config:
                config_manager.save_config(config, args.save_config)
                logger.info(f"Configuration saved to {args.save_config}")
            
            # Run experiment
            results = run_experiment(config, render=args.render)
            
            # Create visualizations
            visualizer = RLVisualizer()
            
            if args.agent_type == "q_learning" and 'episode_rewards' in results:
                visualizer.plot_learning_curve(
                    results['episode_rewards'],
                    title=f"Q-Learning Training - {args.experiment_name}",
                    save_path=f"learning_curve_{args.experiment_name}.png"
                )
                
                if results.get('final_q_table') is not None:
                    visualizer.plot_policy_heatmap(
                        results['final_q_table'],
                        args.grid_size,
                        title=f"Learned Policy - {args.experiment_name}",
                        save_path=f"policy_{args.experiment_name}.png"
                    )
            
            logger.info(f"Experiment completed successfully!")
            logger.info(f"Final evaluation reward: {results['final_evaluation']['mean_reward']:.2f}")
    
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        raise


if __name__ == "__main__":
    main()
