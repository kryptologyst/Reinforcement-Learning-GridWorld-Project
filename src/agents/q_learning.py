"""
Modern Q-Learning Agent implementation with comprehensive features.

This module implements a Q-learning agent with epsilon-greedy exploration,
experience replay, target networks, and various optimization techniques.
"""

from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
from dataclasses import dataclass
import logging


@dataclass
class QLearningConfig:
    """Configuration class for Q-Learning agent."""
    learning_rate: float = 0.1
    discount_factor: float = 0.9
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.995
    replay_buffer_size: int = 10000
    batch_size: int = 32
    target_update_frequency: int = 100
    use_target_network: bool = False
    use_double_dqn: bool = False
    use_dueling: bool = False
    hidden_sizes: List[int] = None
    
    def __post_init__(self):
        if self.hidden_sizes is None:
            self.hidden_sizes = [64, 64]


class ReplayBuffer:
    """Experience replay buffer for storing and sampling transitions."""
    
    def __init__(self, capacity: int):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
    
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool) -> None:
        """
        Add a transition to the buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """
        Sample a batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
        """
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))
    
    def __len__(self) -> int:
        """Return current buffer size."""
        return len(self.buffer)


class QNetwork(nn.Module):
    """Neural network for Q-value approximation."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_sizes: List[int],
                 use_dueling: bool = False):
        """
        Initialize Q-network.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            hidden_sizes: List of hidden layer sizes
            use_dueling: Whether to use dueling architecture
        """
        super().__init__()
        
        self.use_dueling = use_dueling
        self.action_dim = action_dim
        
        # Build network layers
        layers = []
        input_dim = state_dim
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(input_dim, hidden_size),
                nn.ReLU()
            ])
            input_dim = hidden_size
        
        self.feature_layers = nn.Sequential(*layers)
        
        if use_dueling:
            # Dueling DQN architecture
            self.value_stream = nn.Linear(input_dim, 1)
            self.advantage_stream = nn.Linear(input_dim, action_dim)
        else:
            # Standard DQN architecture
            self.q_values = nn.Linear(input_dim, action_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input state tensor
            
        Returns:
            Q-values for each action
        """
        features = self.feature_layers(x)
        
        if self.use_dueling:
            value = self.value_stream(features)
            advantage = self.advantage_stream(features)
            
            # Combine value and advantage streams
            q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        else:
            q_values = self.q_values(features)
        
        return q_values


class QLearningAgent:
    """
    Modern Q-Learning agent with neural network approximation and experience replay.
    
    Supports both tabular Q-learning and deep Q-learning with various enhancements.
    """
    
    def __init__(self, state_dim: int, action_dim: int, config: Optional[QLearningConfig] = None,
                 use_neural_network: bool = False, device: str = "cpu"):
        """
        Initialize Q-learning agent.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            config: Configuration for the agent
            use_neural_network: Whether to use neural network approximation
            device: Device to run computations on ('cpu' or 'cuda')
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config or QLearningConfig()
        self.use_neural_network = use_neural_network
        self.device = torch.device(device)
        
        # Training parameters
        self.learning_rate = self.config.learning_rate
        self.discount_factor = self.config.discount_factor
        self.epsilon = self.config.epsilon_start
        self.epsilon_end = self.config.epsilon_end
        self.epsilon_decay = self.config.epsilon_decay
        
        # Training statistics
        self.episode_count = 0
        self.step_count = 0
        self.loss_history = []
        
        if use_neural_network:
            self._init_neural_networks()
        else:
            self._init_tabular_q_table()
        
        # Experience replay buffer
        self.replay_buffer = ReplayBuffer(self.config.replay_buffer_size)
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
    
    def _init_neural_networks(self) -> None:
        """Initialize neural networks for deep Q-learning."""
        self.q_network = QNetwork(
            self.state_dim, self.action_dim, 
            self.config.hidden_sizes, self.config.use_dueling
        ).to(self.device)
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)
        
        if self.config.use_target_network:
            self.target_network = QNetwork(
                self.state_dim, self.action_dim,
                self.config.hidden_sizes, self.config.use_dueling
            ).to(self.device)
            self.target_network.load_state_dict(self.q_network.state_dict())
        else:
            self.target_network = None
    
    def _init_tabular_q_table(self) -> None:
        """Initialize tabular Q-table for traditional Q-learning."""
        # For grid world, we need to determine the actual state space size
        if hasattr(self, 'grid_size'):
            self.q_table = np.zeros((self.grid_size, self.grid_size, self.action_dim))
        else:
            # Fallback for unknown state space
            self.q_table = np.zeros((self.state_dim, self.action_dim))
    
    def set_grid_size(self, grid_size: int) -> None:
        """Set grid size for tabular Q-learning."""
        self.grid_size = grid_size
        if not self.use_neural_network:
            self.q_table = np.zeros((grid_size, grid_size, self.action_dim))
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state
            training: Whether agent is in training mode
            
        Returns:
            Selected action
        """
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)
        
        if self.use_neural_network:
            return self._select_action_neural(state)
        else:
            return self._select_action_tabular(state)
    
    def _select_action_neural(self, state: np.ndarray) -> int:
        """Select action using neural network."""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax().item()
    
    def _select_action_tabular(self, state: np.ndarray) -> int:
        """Select action using tabular Q-table."""
        if len(state) == 2:  # Grid world coordinates
            row, col = int(state[0]), int(state[1])
            return np.argmax(self.q_table[row, col])
        else:
            return np.argmax(self.q_table[state])
    
    def store_transition(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool) -> None:
        """
        Store transition in replay buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def learn(self) -> Optional[float]:
        """
        Learn from stored transitions.
        
        Returns:
            Loss value if using neural network, None otherwise
        """
        if len(self.replay_buffer) < self.config.batch_size:
            return None
        
        if self.use_neural_network:
            return self._learn_neural()
        else:
            self._learn_tabular()
            return None
    
    def _learn_neural(self) -> float:
        """Learn using neural network."""
        # Sample batch from replay buffer
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.config.batch_size
        )
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # Current Q-values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Next Q-values
        if self.config.use_double_dqn:
            # Double DQN: use main network to select action, target network to evaluate
            next_actions = self.q_network(next_states).argmax(1)
            next_q_values = self.target_network(next_states).gather(1, next_actions.unsqueeze(1))
        else:
            # Standard DQN
            next_q_values = self.target_network(next_states).max(1)[0] if self.target_network else self.q_network(next_states).max(1)[0]
            next_q_values = next_q_values.unsqueeze(1)
        
        # Target Q-values
        target_q_values = rewards.unsqueeze(1) + (self.discount_factor * next_q_values * ~dones.unsqueeze(1))
        
        # Compute loss
        loss = nn.MSELoss()(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        if self.target_network and self.step_count % self.config.target_update_frequency == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.loss_history.append(loss.item())
        return loss.item()
    
    def _learn_tabular(self) -> None:
        """Learn using tabular Q-learning."""
        # Sample batch from replay buffer
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.config.batch_size
        )
        
        for i in range(len(states)):
            state = states[i]
            action = actions[i]
            reward = rewards[i]
            next_state = next_states[i]
            done = dones[i]
            
            if len(state) == 2:  # Grid world coordinates
                row, col = int(state[0]), int(state[1])
                next_row, next_col = int(next_state[0]), int(next_state[1])
                
                # Q-learning update
                current_q = self.q_table[row, col, action]
                if done:
                    target_q = reward
                else:
                    target_q = reward + self.discount_factor * np.max(self.q_table[next_row, next_col])
                
                self.q_table[row, col, action] += self.learning_rate * (target_q - current_q)
    
    def update_epsilon(self) -> None:
        """Update exploration rate."""
        if self.epsilon > self.epsilon_end:
            self.epsilon *= self.epsilon_decay
    
    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """
        Get Q-values for a given state.
        
        Args:
            state: State to evaluate
            
        Returns:
            Q-values for all actions
        """
        if self.use_neural_network:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_network(state_tensor)
                return q_values.cpu().numpy().flatten()
        else:
            if len(state) == 2:  # Grid world coordinates
                row, col = int(state[0]), int(state[1])
                return self.q_table[row, col]
            else:
                return self.q_table[state]
    
    def save_model(self, filepath: str) -> None:
        """
        Save the model to file.
        
        Args:
            filepath: Path to save the model
        """
        if self.use_neural_network:
            torch.save({
                'q_network_state_dict': self.q_network.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'config': self.config,
                'episode_count': self.episode_count,
                'step_count': self.step_count,
                'epsilon': self.epsilon
            }, filepath)
        else:
            np.savez(filepath, q_table=self.q_table, config=self.config,
                    episode_count=self.episode_count, step_count=self.step_count,
                    epsilon=self.epsilon)
    
    def load_model(self, filepath: str) -> None:
        """
        Load the model from file.
        
        Args:
            filepath: Path to load the model from
        """
        if self.use_neural_network:
            checkpoint = torch.load(filepath, map_location=self.device)
            self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.episode_count = checkpoint['episode_count']
            self.step_count = checkpoint['step_count']
            self.epsilon = checkpoint['epsilon']
        else:
            data = np.load(filepath)
            self.q_table = data['q_table']
            self.episode_count = int(data['episode_count'])
            self.step_count = int(data['step_count'])
            self.epsilon = float(data['epsilon'])
    
    def get_training_stats(self) -> Dict[str, Any]:
        """Get current training statistics."""
        return {
            'episode_count': self.episode_count,
            'step_count': self.step_count,
            'epsilon': self.epsilon,
            'replay_buffer_size': len(self.replay_buffer),
            'recent_loss': np.mean(self.loss_history[-100:]) if self.loss_history else 0.0
        }
