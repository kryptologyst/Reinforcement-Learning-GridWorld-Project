"""
Streamlit dashboard for interactive RL training and visualization.

This module provides a web-based interface for running experiments,
monitoring training progress, and visualizing results.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
from pathlib import Path
import json
import time
from datetime import datetime

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from src.envs.gridworld import GridWorldEnv, GridWorldConfig, make_gridworld_env
from src.agents.q_learning import QLearningAgent, QLearningConfig
from src.agents.advanced_rl import AdvancedRLAgent, AdvancedAgentConfig
from src.utils.visualization import RLVisualizer, create_training_dashboard
from src.utils.config import ConfigManager, ExperimentConfig


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="RL GridWorld Dashboard",
        page_icon="🎯",
        layout="wide"
    )
    
    st.title("🎯 Reinforcement Learning GridWorld Dashboard")
    st.markdown("Interactive training and visualization for RL algorithms")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")
        
        # Experiment settings
        experiment_name = st.text_input("Experiment Name", value="streamlit_experiment")
        agent_type = st.selectbox(
            "Agent Type",
            ["q_learning", "ppo", "sac", "td3", "dqn"],
            index=0
        )
        
        # Environment settings
        st.subheader("Environment")
        grid_size = st.slider("Grid Size", 3, 10, 5)
        goal_reward = st.number_input("Goal Reward", value=10.0)
        trap_reward = st.number_input("Trap Reward", value=-10.0)
        step_reward = st.number_input("Step Reward", value=-0.1)
        
        # Training settings
        st.subheader("Training")
        if agent_type == "q_learning":
            episodes = st.number_input("Episodes", value=1000, min_value=100)
            learning_rate = st.number_input("Learning Rate", value=0.1, min_value=0.001, max_value=1.0)
            epsilon_start = st.number_input("Epsilon Start", value=1.0, min_value=0.0, max_value=1.0)
            epsilon_end = st.number_input("Epsilon End", value=0.01, min_value=0.0, max_value=1.0)
        else:
            total_timesteps = st.number_input("Total Timesteps", value=20000, min_value=1000)
            learning_rate = st.number_input("Learning Rate", value=3e-4, min_value=1e-5, max_value=1e-2)
        
        # Visualization settings
        st.subheader("Visualization")
        render_env = st.checkbox("Render Environment", value=False)
        show_policy = st.checkbox("Show Policy Heatmap", value=True)
    
    # Main content area
    tab1, tab2, tab3, tab4 = st.tabs(["Training", "Results", "Environment", "Comparison"])
    
    with tab1:
        st.header("Training")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            if st.button("Start Training", type="primary"):
                with st.spinner("Training in progress..."):
                    # Create environment
                    env_config = GridWorldConfig(
                        grid_size=grid_size,
                        goal_reward=goal_reward,
                        trap_reward=trap_reward,
                        step_reward=step_reward,
                        render_mode="human" if render_env else None
                    )
                    env = make_gridworld_env(env_config)
                    
                    # Create agent
                    if agent_type == "q_learning":
                        agent_config = QLearningConfig(
                            learning_rate=learning_rate,
                            epsilon_start=epsilon_start,
                            epsilon_end=epsilon_end
                        )
                        agent = QLearningAgent(2, 4, agent_config, use_neural_network=False)
                        agent.set_grid_size(grid_size)
                        
                        # Training loop
                        episode_rewards = []
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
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
                            
                            # Update progress
                            progress = (episode + 1) / episodes
                            progress_bar.progress(progress)
                            status_text.text(f"Episode {episode + 1}/{episodes} - Reward: {total_reward:.2f}")
                        
                        # Store results in session state
                        st.session_state['training_results'] = {
                            'agent': agent,
                            'episode_rewards': episode_rewards,
                            'agent_type': agent_type,
                            'config': {
                                'grid_size': grid_size,
                                'episodes': episodes,
                                'learning_rate': learning_rate
                            }
                        }
                        
                        st.success("Training completed!")
                    
                    else:
                        # Advanced agents
                        agent_config = AdvancedAgentConfig(
                            learning_rate=learning_rate,
                            total_timesteps=total_timesteps
                        )
                        agent = AdvancedRLAgent(agent_type, env, agent_config)
                        
                        # Train agent
                        agent.train(total_timesteps=total_timesteps)
                        
                        # Evaluate
                        eval_results = agent.evaluate(n_eval_episodes=20)
                        
                        # Store results
                        st.session_state['training_results'] = {
                            'agent': agent,
                            'evaluation': eval_results,
                            'agent_type': agent_type,
                            'config': {
                                'grid_size': grid_size,
                                'total_timesteps': total_timesteps,
                                'learning_rate': learning_rate
                            }
                        }
                        
                        st.success("Training completed!")
                    
                    env.close()
        
        with col2:
            st.subheader("Training Status")
            if 'training_results' in st.session_state:
                st.success("✅ Training Complete")
                results = st.session_state['training_results']
                
                if results['agent_type'] == 'q_learning':
                    st.metric("Episodes", results['config']['episodes'])
                    st.metric("Final Reward", f"{results['episode_rewards'][-1]:.2f}")
                else:
                    st.metric("Timesteps", results['config']['total_timesteps'])
                    st.metric("Mean Reward", f"{results['evaluation']['mean_reward']:.2f}")
            else:
                st.info("No training results available")
    
    with tab2:
        st.header("Results")
        
        if 'training_results' in st.session_state:
            results = st.session_state['training_results']
            
            if results['agent_type'] == 'q_learning' and 'episode_rewards' in results:
                # Learning curve
                st.subheader("Learning Curve")
                
                df = pd.DataFrame({
                    'Episode': range(len(results['episode_rewards'])),
                    'Reward': results['episode_rewards']
                })
                
                fig = px.line(df, x='Episode', y='Reward', title='Training Progress')
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
                
                # Statistics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Mean Reward", f"{np.mean(results['episode_rewards']):.2f}")
                with col2:
                    st.metric("Max Reward", f"{np.max(results['episode_rewards']):.2f}")
                with col3:
                    st.metric("Min Reward", f"{np.min(results['episode_rewards']):.2f}")
                with col4:
                    st.metric("Std Reward", f"{np.std(results['episode_rewards']):.2f}")
                
                # Policy visualization
                if show_policy and hasattr(results['agent'], 'q_table'):
                    st.subheader("Learned Policy")
                    
                    q_table = results['agent'].q_table
                    grid_size = results['config']['grid_size']
                    
                    # Create policy heatmap
                    best_actions = np.argmax(q_table, axis=2)
                    action_symbols = ['↑', '↓', '←', '→']
                    
                    # Policy matrix
                    policy_matrix = np.zeros((grid_size, grid_size))
                    for i in range(grid_size):
                        for j in range(grid_size):
                            policy_matrix[i, j] = best_actions[i, j]
                    
                    fig = go.Figure(data=go.Heatmap(
                        z=policy_matrix,
                        text=[[action_symbols[int(best_actions[i, j])] for j in range(grid_size)] 
                              for i in range(grid_size)],
                        texttemplate="%{text}",
                        textfont={"size": 20},
                        colorscale='viridis'
                    ))
                    
                    fig.update_layout(
                        title="Learned Policy (Action Map)",
                        xaxis_title="Column",
                        yaxis_title="Row",
                        height=400
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
            
            else:
                # Advanced agent results
                st.subheader("Evaluation Results")
                
                eval_results = results['evaluation']
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Mean Reward", f"{eval_results['mean_reward']:.2f}")
                with col2:
                    st.metric("Std Reward", f"{eval_results['std_reward']:.2f}")
                with col3:
                    st.metric("Mean Length", f"{eval_results['mean_length']:.2f}")
        
        else:
            st.info("No results available. Please run training first.")
    
    with tab3:
        st.header("Environment Visualization")
        
        # Environment parameters
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Grid World")
            
            # Create a simple grid visualization
            grid_size = st.slider("Grid Size", 3, 10, 5, key="env_grid_size")
            
            # Create grid
            grid = np.zeros((grid_size, grid_size))
            
            # Set goal and traps
            goal_pos = (grid_size-1, grid_size-1)
            trap_positions = [(1, 3), (2, 2), (3, 1)] if grid_size >= 5 else []
            
            # Create visualization
            fig = go.Figure()
            
            # Add grid cells
            for i in range(grid_size):
                for j in range(grid_size):
                    if (i, j) == goal_pos:
                        color = 'green'
                        symbol = 'G'
                    elif (i, j) in trap_positions:
                        color = 'red'
                        symbol = 'T'
                    else:
                        color = 'lightblue'
                        symbol = ''
                    
                    fig.add_trace(go.Scatter(
                        x=[j], y=[i],
                        mode='markers+text',
                        marker=dict(size=50, color=color),
                        text=symbol,
                        textfont=dict(size=20, color='white'),
                        showlegend=False
                    ))
            
            fig.update_layout(
                title="Grid World Environment",
                xaxis=dict(range=[-0.5, grid_size-0.5], showgrid=True),
                yaxis=dict(range=[-0.5, grid_size-0.5], showgrid=True),
                height=400,
                yaxis_scaleanchor="x",
                yaxis_scaleratio=1
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Environment Info")
            st.write(f"**Grid Size:** {grid_size}x{grid_size}")
            st.write(f"**Goal Position:** {goal_pos}")
            st.write(f"**Trap Positions:** {trap_positions}")
            st.write(f"**Actions:** Up, Down, Left, Right")
            st.write(f"**Rewards:**")
            st.write(f"- Goal: +10")
            st.write(f"- Trap: -10")
            st.write(f"- Step: -0.1")
    
    with tab4:
        st.header("Algorithm Comparison")
        
        if st.button("Run Comparison", type="primary"):
            with st.spinner("Running algorithm comparison..."):
                # Quick comparison with fewer episodes/timesteps
                env_config = GridWorldConfig(grid_size=grid_size)
                env = make_gridworld_env(env_config)
                
                algorithms = ['q_learning', 'ppo', 'dqn']
                comparison_results = {}
                
                for algorithm in algorithms:
                    st.write(f"Training {algorithm.upper()}...")
                    
                    if algorithm == 'q_learning':
                        agent_config = QLearningConfig()
                        agent = QLearningAgent(2, 4, agent_config, use_neural_network=False)
                        agent.set_grid_size(grid_size)
                        
                        # Quick training
                        episodes = 200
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
                        
                        # Evaluate
                        eval_reward = 0
                        for _ in range(10):
                            obs, _ = env.reset()
                            episode_reward = 0
                            done = False
                            
                            while not done:
                                action = agent.select_action(obs, training=False)
                                obs, reward, terminated, truncated, _ = env.step(action)
                                done = terminated or truncated
                                episode_reward += reward
                            
                            eval_reward += episode_reward
                        
                        comparison_results[algorithm] = {
                            'mean_reward': eval_reward / 10,
                            'episode_rewards': episode_rewards
                        }
                    
                    else:
                        # Advanced agents
                        agent_config = AdvancedAgentConfig(total_timesteps=5000)
                        agent = AdvancedRLAgent(algorithm, env, agent_config)
                        agent.train(total_timesteps=5000)
                        eval_results = agent.evaluate(n_eval_episodes=10)
                        comparison_results[algorithm] = {
                            'mean_reward': eval_results['mean_reward'],
                            'std_reward': eval_results['std_reward']
                        }
                
                env.close()
                
                # Display results
                st.subheader("Comparison Results")
                
                # Results table
                df_comparison = pd.DataFrame({
                    'Algorithm': list(comparison_results.keys()),
                    'Mean Reward': [results['mean_reward'] for results in comparison_results.values()]
                })
                
                st.dataframe(df_comparison, use_container_width=True)
                
                # Bar chart
                fig = px.bar(df_comparison, x='Algorithm', y='Mean Reward',
                           title='Algorithm Performance Comparison')
                st.plotly_chart(fig, use_container_width=True)
                
                # Learning curves for Q-learning
                if 'q_learning' in comparison_results and 'episode_rewards' in comparison_results['q_learning']:
                    st.subheader("Q-Learning Training Progress")
                    
                    df_q = pd.DataFrame({
                        'Episode': range(len(comparison_results['q_learning']['episode_rewards'])),
                        'Reward': comparison_results['q_learning']['episode_rewards']
                    })
                    
                    fig_q = px.line(df_q, x='Episode', y='Reward', title='Q-Learning Progress')
                    st.plotly_chart(fig_q, use_container_width=True)


if __name__ == "__main__":
    main()
