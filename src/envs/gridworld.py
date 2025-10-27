"""
Modern GridWorld Environment using Gymnasium interface.

This module implements a customizable grid world environment for reinforcement learning,
supporting both discrete and continuous action spaces, various reward structures,
and comprehensive observation modes.
"""

from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from dataclasses import dataclass


@dataclass
class GridWorldConfig:
    """Configuration class for GridWorld environment."""
    grid_size: int = 5
    start_pos: Tuple[int, int] = (0, 0)
    goal_pos: Tuple[int, int] = (4, 4)
    trap_positions: List[Tuple[int, int]] = None
    goal_reward: float = 10.0
    trap_reward: float = -10.0
    step_reward: float = -0.1
    max_steps: int = 100
    render_mode: Optional[str] = None
    
    def __post_init__(self):
        if self.trap_positions is None:
            # Adjust trap positions based on grid size
            if self.grid_size >= 5:
                self.trap_positions = [(1, 3), (2, 2), (3, 1)]
            else:
                self.trap_positions = []
        
        # Adjust goal position if it's out of bounds
        if self.goal_pos[0] >= self.grid_size or self.goal_pos[1] >= self.grid_size:
            self.goal_pos = (self.grid_size - 1, self.grid_size - 1)


class GridWorldEnv(gym.Env):
    """
    A customizable GridWorld environment for reinforcement learning.
    
    The agent navigates a grid to reach a goal while avoiding traps.
    Supports various observation modes and reward structures.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(self, config: Optional[GridWorldConfig] = None):
        """
        Initialize the GridWorld environment.
        
        Args:
            config: Configuration object for the environment
        """
        super().__init__()
        
        self.config = config or GridWorldConfig()
        
        # Validate configuration
        self._validate_config()
        
        # Environment state
        self.grid_size = self.config.grid_size
        self.start_pos = self.config.start_pos
        self.goal_pos = self.config.goal_pos
        self.trap_positions = set(self.config.trap_positions)
        self.max_steps = self.config.max_steps
        
        # Action space: 0=Up, 1=Down, 2=Left, 3=Right
        self.action_space = spaces.Discrete(4)
        
        # Observation space: agent position (row, col)
        self.observation_space = spaces.Box(
            low=0, high=self.grid_size - 1, shape=(2,), dtype=np.int32
        )
        
        # State variables
        self.agent_pos = self.start_pos
        self.step_count = 0
        
        # Action mapping
        self.action_mapping = {
            0: (-1, 0),  # Up
            1: (1, 0),   # Down
            2: (0, -1),  # Left
            3: (0, 1)    # Right
        }
        
        # Rendering
        self.render_mode = self.config.render_mode
        self.fig = None
        self.ax = None
    
    def _validate_config(self) -> None:
        """Validate the configuration parameters."""
        if self.config.grid_size <= 0:
            raise ValueError("Grid size must be positive")
        
        if not (0 <= self.config.start_pos[0] < self.config.grid_size and
                0 <= self.config.start_pos[1] < self.config.grid_size):
            raise ValueError("Start position must be within grid bounds")
        
        if not (0 <= self.config.goal_pos[0] < self.config.grid_size and
                0 <= self.config.goal_pos[1] < self.config.grid_size):
            raise ValueError("Goal position must be within grid bounds")
        
        for trap_pos in self.config.trap_positions:
            if not (0 <= trap_pos[0] < self.config.grid_size and
                    0 <= trap_pos[1] < self.config.grid_size):
                raise ValueError(f"Trap position {trap_pos} must be within grid bounds")
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Random seed for reproducibility
            options: Additional options for reset
            
        Returns:
            Initial observation and info dictionary
        """
        super().reset(seed=seed)
        
        self.agent_pos = self.start_pos
        self.step_count = 0
        
        observation = np.array(self.agent_pos, dtype=np.int32)
        info = {"step_count": self.step_count}
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: Action to take (0-3)
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        
        # Move agent
        dr, dc = self.action_mapping[action]
        new_row = np.clip(self.agent_pos[0] + dr, 0, self.grid_size - 1)
        new_col = np.clip(self.agent_pos[1] + dc, 0, self.grid_size - 1)
        self.agent_pos = (new_row, new_col)
        self.step_count += 1
        
        # Calculate reward and termination
        reward = self._calculate_reward()
        terminated = self._is_terminated()
        truncated = self.step_count >= self.max_steps
        
        observation = np.array(self.agent_pos, dtype=np.int32)
        info = {
            "step_count": self.step_count,
            "agent_pos": self.agent_pos,
            "action": action
        }
        
        return observation, reward, terminated, truncated, info
    
    def _calculate_reward(self) -> float:
        """Calculate reward based on current state."""
        if self.agent_pos == self.goal_pos:
            return self.config.goal_reward
        elif self.agent_pos in self.trap_positions:
            return self.config.trap_reward
        else:
            return self.config.step_reward
    
    def _is_terminated(self) -> bool:
        """Check if episode is terminated."""
        return (self.agent_pos == self.goal_pos or 
                self.agent_pos in self.trap_positions)
    
    def render(self) -> Optional[np.ndarray]:
        """
        Render the environment.
        
        Returns:
            RGB array if render_mode is 'rgb_array', None otherwise
        """
        if self.render_mode == "rgb_array":
            return self._render_rgb_array()
        elif self.render_mode == "human":
            self._render_human()
            return None
        else:
            return None
    
    def _render_rgb_array(self) -> np.ndarray:
        """Render environment as RGB array."""
        # Create a simple RGB representation
        rgb_array = np.zeros((self.grid_size, self.grid_size, 3), dtype=np.uint8)
        
        # Set colors for different cell types
        rgb_array[self.goal_pos] = [0, 255, 0]  # Green for goal
        for trap_pos in self.trap_positions:
            rgb_array[trap_pos] = [255, 0, 0]  # Red for traps
        
        # Agent position (blue)
        rgb_array[self.agent_pos] = [0, 0, 255]
        
        return rgb_array
    
    def _render_human(self) -> None:
        """Render environment for human viewing."""
        if self.fig is None:
            self.fig, self.ax = plt.subplots(figsize=(8, 8))
            self.ax.set_xlim(-0.5, self.grid_size - 0.5)
            self.ax.set_ylim(-0.5, self.grid_size - 0.5)
            self.ax.set_aspect('equal')
            self.ax.invert_yaxis()
        
        self.ax.clear()
        
        # Draw grid
        for i in range(self.grid_size + 1):
            self.ax.axhline(y=i-0.5, color='black', linewidth=1)
            self.ax.axvline(x=i-0.5, color='black', linewidth=1)
        
        # Draw goal
        goal_rect = patches.Rectangle(
            (self.goal_pos[1]-0.4, self.goal_pos[0]-0.4), 0.8, 0.8,
            linewidth=2, edgecolor='green', facecolor='lightgreen'
        )
        self.ax.add_patch(goal_rect)
        self.ax.text(self.goal_pos[1], self.goal_pos[0], 'G', 
                    ha='center', va='center', fontsize=16, fontweight='bold')
        
        # Draw traps
        for trap_pos in self.trap_positions:
            trap_rect = patches.Rectangle(
                (trap_pos[1]-0.4, trap_pos[0]-0.4), 0.8, 0.8,
                linewidth=2, edgecolor='red', facecolor='lightcoral'
            )
            self.ax.add_patch(trap_rect)
            self.ax.text(trap_pos[1], trap_pos[0], 'T', 
                        ha='center', va='center', fontsize=16, fontweight='bold')
        
        # Draw agent
        agent_circle = patches.Circle(
            (self.agent_pos[1], self.agent_pos[0]), 0.3,
            linewidth=2, edgecolor='blue', facecolor='lightblue'
        )
        self.ax.add_patch(agent_circle)
        
        self.ax.set_title(f"GridWorld - Step {self.step_count}")
        self.ax.set_xlabel("Column")
        self.ax.set_ylabel("Row")
        
        plt.pause(0.1)
    
    def close(self) -> None:
        """Close the environment and clean up resources."""
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None
    
    def get_q_table_shape(self) -> Tuple[int, int, int]:
        """Get the shape of Q-table for this environment."""
        return (self.grid_size, self.grid_size, 4)
    
    def get_state_info(self) -> Dict[str, Any]:
        """Get information about the current state."""
        return {
            "agent_pos": self.agent_pos,
            "step_count": self.step_count,
            "is_goal": self.agent_pos == self.goal_pos,
            "is_trap": self.agent_pos in self.trap_positions,
            "grid_size": self.grid_size
        }


# Factory function for easy environment creation
def make_gridworld_env(config: Optional[GridWorldConfig] = None, 
                      render_mode: Optional[str] = None) -> GridWorldEnv:
    """
    Create a GridWorld environment with the given configuration.
    
    Args:
        config: Configuration for the environment
        render_mode: Rendering mode ('human', 'rgb_array', or None)
        
    Returns:
        Configured GridWorld environment
    """
    if config is None:
        config = GridWorldConfig()
    
    if render_mode is not None:
        config.render_mode = render_mode
    
    return GridWorldEnv(config)
