"""
Utility functions and visualization tools for reinforcement learning.

This module provides comprehensive visualization capabilities including
learning curves, policy visualization, training progress monitoring,
and performance comparison tools.
"""

from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from dataclasses import dataclass
import logging
from pathlib import Path


@dataclass
class PlotConfig:
    """Configuration for plotting."""
    figsize: Tuple[int, int] = (12, 8)
    dpi: int = 100
    style: str = 'seaborn-v0_8'
    color_palette: str = 'viridis'
    save_format: str = 'png'
    save_dpi: int = 300


class RLVisualizer:
    """
    Comprehensive visualization toolkit for reinforcement learning experiments.
    
    Provides methods for plotting learning curves, policy visualization,
    performance comparisons, and training progress monitoring.
    """
    
    def __init__(self, config: Optional[PlotConfig] = None):
        """
        Initialize RL visualizer.
        
        Args:
            config: Configuration for plotting
        """
        self.config = config or PlotConfig()
        self.setup_plotting()
        
        # Storage for multiple experiments
        self.experiments = {}
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
    
    def setup_plotting(self) -> None:
        """Setup matplotlib and seaborn plotting parameters."""
        plt.style.use(self.config.style)
        sns.set_palette(self.config.color_palette)
        
        # Set default figure parameters
        plt.rcParams['figure.figsize'] = self.config.figsize
        plt.rcParams['figure.dpi'] = self.config.dpi
        plt.rcParams['savefig.dpi'] = self.config.save_dpi
        plt.rcParams['savefig.format'] = self.config.save_format
    
    def plot_learning_curve(self, rewards: List[float], window_size: int = 100,
                           title: str = "Learning Curve", save_path: Optional[str] = None) -> None:
        """
        Plot learning curve with moving average.
        
        Args:
            rewards: List of episode rewards
            window_size: Window size for moving average
            title: Plot title
            save_path: Path to save the plot
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        episodes = range(len(rewards))
        
        # Raw rewards
        ax1.plot(episodes, rewards, alpha=0.3, color='lightblue', label='Raw Rewards')
        
        # Moving average
        if len(rewards) >= window_size:
            moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
            ax1.plot(range(window_size-1, len(rewards)), moving_avg, 
                    color='darkblue', linewidth=2, label=f'Moving Average ({window_size})')
        
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Reward')
        ax1.set_title(title)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Reward distribution
        ax2.hist(rewards, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        ax2.set_xlabel('Reward')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Reward Distribution')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.config.save_dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_policy_heatmap(self, q_table: np.ndarray, grid_size: int,
                           title: str = "Learned Policy", save_path: Optional[str] = None) -> None:
        """
        Plot policy as heatmap showing best action for each state.
        
        Args:
            q_table: Q-table with shape (grid_size, grid_size, num_actions)
            grid_size: Size of the grid
            title: Plot title
            save_path: Path to save the plot
        """
        # Get best action for each state
        best_actions = np.argmax(q_table, axis=2)
        
        # Create action symbols
        action_symbols = ['↑', '↓', '←', '→']
        action_names = ['Up', 'Down', 'Left', 'Right']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Policy heatmap
        im1 = ax1.imshow(best_actions, cmap='viridis', aspect='equal')
        ax1.set_title(f'{title} - Action Map')
        ax1.set_xlabel('Column')
        ax1.set_ylabel('Row')
        
        # Add action symbols
        for i in range(grid_size):
            for j in range(grid_size):
                ax1.text(j, i, action_symbols[best_actions[i, j]], 
                        ha='center', va='center', fontsize=16, fontweight='bold')
        
        # Colorbar
        cbar1 = plt.colorbar(im1, ax=ax1)
        cbar1.set_ticks(range(4))
        cbar1.set_ticklabels(action_names)
        
        # Q-value heatmap (max Q-value per state)
        max_q_values = np.max(q_table, axis=2)
        im2 = ax2.imshow(max_q_values, cmap='plasma', aspect='equal')
        ax2.set_title(f'{title} - Q-Values')
        ax2.set_xlabel('Column')
        ax2.set_ylabel('Row')
        
        # Add Q-value annotations
        for i in range(grid_size):
            for j in range(grid_size):
                ax2.text(j, i, f'{max_q_values[i, j]:.2f}', 
                        ha='center', va='center', fontsize=10, fontweight='bold')
        
        plt.colorbar(im2, ax=ax2, label='Max Q-Value')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.config.save_dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_algorithm_comparison(self, results: Dict[str, Dict[str, Any]],
                                metric: str = 'mean_reward',
                                title: str = "Algorithm Comparison",
                                save_path: Optional[str] = None) -> None:
        """
        Plot comparison of different algorithms.
        
        Args:
            results: Dictionary with results for each algorithm
            metric: Metric to compare
            title: Plot title
            save_path: Path to save the plot
        """
        algorithms = list(results.keys())
        values = [results[alg]['evaluation'][metric] for alg in algorithms]
        errors = [results[alg]['evaluation'][f'std_{metric.split("_")[1]}'] 
                 for alg in algorithms]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(algorithms, values, yerr=errors, capsize=5, 
                     color=plt.cm.viridis(np.linspace(0, 1, len(algorithms))))
        
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(errors)*0.1,
                   f'{value:.2f}', ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.config.save_dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_training_progress(self, training_data: Dict[str, List[float]],
                              title: str = "Training Progress",
                              save_path: Optional[str] = None) -> None:
        """
        Plot multiple training metrics over time.
        
        Args:
            training_data: Dictionary with metric names and values
            title: Plot title
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        metrics = list(training_data.keys())
        
        for i, metric in enumerate(metrics[:4]):  # Plot up to 4 metrics
            ax = axes[i]
            values = training_data[metric]
            
            ax.plot(values, linewidth=2)
            ax.set_title(metric.replace('_', ' ').title())
            ax.set_xlabel('Episode/Step')
            ax.set_ylabel('Value')
            ax.grid(True, alpha=0.3)
            
            # Add moving average if data is long enough
            if len(values) > 50:
                window = min(50, len(values) // 10)
                moving_avg = np.convolve(values, np.ones(window)/window, mode='valid')
                ax.plot(range(window-1, len(values)), moving_avg, 
                       color='red', alpha=0.7, linewidth=1, label=f'MA({window})')
                ax.legend()
        
        # Hide unused subplots
        for i in range(len(metrics), 4):
            axes[i].set_visible(False)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.config.save_dpi, bbox_inches='tight')
        
        plt.show()
    
    def create_interactive_plot(self, data: pd.DataFrame, 
                               x_col: str, y_col: str,
                               title: str = "Interactive Plot") -> go.Figure:
        """
        Create interactive plot using Plotly.
        
        Args:
            data: DataFrame with data to plot
            x_col: Column name for x-axis
            y_col: Column name for y-axis
            title: Plot title
            
        Returns:
            Plotly figure object
        """
        fig = px.line(data, x=x_col, y=y_col, title=title)
        fig.update_layout(
            xaxis_title=x_col.replace('_', ' ').title(),
            yaxis_title=y_col.replace('_', ' ').title(),
            hovermode='x unified'
        )
        return fig
    
    def save_experiment(self, name: str, data: Dict[str, Any]) -> None:
        """
        Save experiment data for later analysis.
        
        Args:
            name: Name of the experiment
            data: Experiment data to save
        """
        self.experiments[name] = data
        self.logger.info(f"Saved experiment: {name}")
    
    def load_experiment(self, name: str) -> Dict[str, Any]:
        """
        Load saved experiment data.
        
        Args:
            name: Name of the experiment
            
        Returns:
            Experiment data
        """
        if name not in self.experiments:
            raise KeyError(f"Experiment '{name}' not found")
        return self.experiments[name]
    
    def export_results(self, results: Dict[str, Any], 
                      filepath: str, format: str = 'json') -> None:
        """
        Export results to file.
        
        Args:
            results: Results to export
            filepath: Path to save the file
            format: Export format ('json', 'csv', 'pickle')
        """
        import json
        import pickle
        
        if format == 'json':
            with open(filepath, 'w') as f:
                json.dump(results, f, indent=2, default=str)
        elif format == 'pickle':
            with open(filepath, 'wb') as f:
                pickle.dump(results, f)
        elif format == 'csv':
            # Convert to DataFrame and save as CSV
            df = pd.DataFrame(results)
            df.to_csv(filepath, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        self.logger.info(f"Results exported to {filepath}")


def create_training_dashboard(experiments: Dict[str, Dict[str, Any]]) -> go.Figure:
    """
    Create an interactive dashboard for training results.
    
    Args:
        experiments: Dictionary with experiment results
        
    Returns:
        Plotly dashboard figure
    """
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Learning Curves', 'Performance Comparison', 
                       'Reward Distribution', 'Training Time'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    colors = px.colors.qualitative.Set1
    
    # Learning curves
    for i, (name, data) in enumerate(experiments.items()):
        if 'episode_rewards' in data:
            episodes = range(len(data['episode_rewards']))
            fig.add_trace(
                go.Scatter(x=list(episodes), y=data['episode_rewards'],
                          mode='lines', name=name, line=dict(color=colors[i % len(colors)])),
                row=1, col=1
            )
    
    # Performance comparison
    algorithms = list(experiments.keys())
    mean_rewards = [experiments[alg]['evaluation']['mean_reward'] for alg in algorithms]
    std_rewards = [experiments[alg]['evaluation']['std_reward'] for alg in algorithms]
    
    fig.add_trace(
        go.Bar(x=algorithms, y=mean_rewards, error_y=dict(type='data', array=std_rewards),
               name='Mean Reward', marker_color=colors[0]),
        row=1, col=2
    )
    
    # Reward distribution (using first experiment as example)
    if experiments:
        first_exp = list(experiments.values())[0]
        if 'episode_rewards' in first_exp:
            fig.add_trace(
                go.Histogram(x=first_exp['episode_rewards'], name='Reward Distribution'),
                row=2, col=1
            )
    
    # Training time comparison
    training_times = [experiments[alg]['training_stats']['training_time'] for alg in algorithms]
    fig.add_trace(
        go.Bar(x=algorithms, y=training_times, name='Training Time (s)',
               marker_color=colors[1]),
        row=2, col=2
    )
    
    # Update layout
    fig.update_layout(
        title_text="RL Training Dashboard",
        showlegend=True,
        height=800
    )
    
    return fig
