"""
Unit tests for the RL GridWorld project.

This module provides comprehensive tests for all core components
including environment, agents, and utilities.
"""

import unittest
import numpy as np
import sys
from pathlib import Path
import tempfile
import shutil

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from src.envs.gridworld import GridWorldEnv, GridWorldConfig, make_gridworld_env
from src.agents.q_learning import QLearningAgent, QLearningConfig, ReplayBuffer
from src.utils.visualization import RLVisualizer
from src.utils.config import ConfigManager, ExperimentConfig


class TestGridWorldEnv(unittest.TestCase):
    """Test cases for GridWorld environment."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = GridWorldConfig(
            grid_size=5,
            start_pos=(0, 0),
            goal_pos=(4, 4),
            trap_positions=[(1, 3), (2, 2), (3, 1)]
        )
        self.env = GridWorldEnv(self.config)
    
    def test_environment_initialization(self):
        """Test environment initialization."""
        self.assertEqual(self.env.grid_size, 5)
        self.assertEqual(self.env.start_pos, (0, 0))
        self.assertEqual(self.env.goal_pos, (4, 4))
        self.assertEqual(len(self.env.trap_positions), 3)
    
    def test_reset(self):
        """Test environment reset."""
        obs, info = self.env.reset()
        self.assertEqual(self.env.agent_pos, (0, 0))
        self.assertEqual(self.env.step_count, 0)
        self.assertEqual(obs.tolist(), [0, 0])
        self.assertIn('step_count', info)
    
    def test_step(self):
        """Test environment step."""
        obs, _ = self.env.reset()
        
        # Test valid action
        next_obs, reward, terminated, truncated, info = self.env.step(0)  # Up
        self.assertEqual(self.env.agent_pos, (0, 0))  # Should stay at boundary
        self.assertEqual(reward, self.config.step_reward)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        
        # Test invalid action
        with self.assertRaises(ValueError):
            self.env.step(5)  # Invalid action
    
    def test_goal_reward(self):
        """Test goal reward."""
        obs, _ = self.env.reset()
        
        # Move to goal position
        self.env.agent_pos = self.env.goal_pos
        reward = self.env._calculate_reward()
        self.assertEqual(reward, self.config.goal_reward)
    
    def test_trap_reward(self):
        """Test trap reward."""
        obs, _ = self.env.reset()
        
        # Move to trap position
        self.env.agent_pos = (1, 3)
        reward = self.env._calculate_reward()
        self.assertEqual(reward, self.config.trap_reward)
    
    def test_termination(self):
        """Test episode termination."""
        obs, _ = self.env.reset()
        
        # Test goal termination
        self.env.agent_pos = self.env.goal_pos
        self.assertTrue(self.env._is_terminated())
        
        # Test trap termination
        self.env.agent_pos = (1, 3)
        self.assertTrue(self.env._is_terminated())
        
        # Test normal state
        self.env.agent_pos = (2, 2)
        self.assertFalse(self.env._is_terminated())
    
    def test_q_table_shape(self):
        """Test Q-table shape."""
        shape = self.env.get_q_table_shape()
        self.assertEqual(shape, (5, 5, 4))


class TestQLearningAgent(unittest.TestCase):
    """Test cases for Q-learning agent."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = QLearningConfig(
            learning_rate=0.1,
            discount_factor=0.9,
            epsilon_start=1.0,
            epsilon_end=0.01
        )
        self.agent = QLearningAgent(
            state_dim=2,
            action_dim=4,
            config=self.config,
            use_neural_network=False
        )
        self.agent.set_grid_size(5)
    
    def test_agent_initialization(self):
        """Test agent initialization."""
        self.assertEqual(self.agent.state_dim, 2)
        self.assertEqual(self.agent.action_dim, 4)
        self.assertEqual(self.agent.learning_rate, 0.1)
        self.assertEqual(self.agent.discount_factor, 0.9)
        self.assertEqual(self.agent.epsilon, 1.0)
    
    def test_action_selection(self):
        """Test action selection."""
        state = np.array([0, 0])
        
        # Test random action (high epsilon)
        actions = []
        for _ in range(100):
            action = self.agent.select_action(state, training=True)
            actions.append(action)
        
        # Should have some variety due to exploration
        unique_actions = set(actions)
        self.assertGreater(len(unique_actions), 1)
        
        # Test greedy action (low epsilon)
        self.agent.epsilon = 0.0
        action = self.agent.select_action(state, training=True)
        self.assertIn(action, range(4))
    
    def test_replay_buffer(self):
        """Test replay buffer functionality."""
        buffer = ReplayBuffer(capacity=100)
        
        # Test adding transitions
        for i in range(50):
            buffer.push(
                np.array([i, i]), i % 4, float(i), 
                np.array([i+1, i+1]), i % 2 == 0
            )
        
        self.assertEqual(len(buffer), 50)
        
        # Test sampling
        batch = buffer.sample(10)
        self.assertEqual(len(batch), 5)  # states, actions, rewards, next_states, dones
        self.assertEqual(len(batch[0]), 10)  # batch size
    
    def test_q_table_update(self):
        """Test Q-table update."""
        state = np.array([0, 0])
        action = 0
        reward = 1.0
        next_state = np.array([0, 1])
        done = False
        
        # Store transition
        self.agent.store_transition(state, action, reward, next_state, done)
        
        # Learn from experience
        self.agent._learn_tabular()
        
        # Check that Q-value was updated
        q_value = self.agent.q_table[0, 0, 0]
        self.assertNotEqual(q_value, 0.0)
    
    def test_epsilon_decay(self):
        """Test epsilon decay."""
        initial_epsilon = self.agent.epsilon
        self.agent.update_epsilon()
        self.assertLess(self.agent.epsilon, initial_epsilon)
    
    def test_get_q_values(self):
        """Test getting Q-values."""
        state = np.array([0, 0])
        q_values = self.agent.get_q_values(state)
        self.assertEqual(len(q_values), 4)
        self.assertTrue(np.allclose(q_values, 0.0))  # Initial Q-values should be zero


class TestReplayBuffer(unittest.TestCase):
    """Test cases for replay buffer."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.buffer = ReplayBuffer(capacity=100)
    
    def test_buffer_capacity(self):
        """Test buffer capacity."""
        # Fill buffer beyond capacity
        for i in range(150):
            self.buffer.push(
                np.array([i]), i % 4, float(i),
                np.array([i+1]), i % 2 == 0
            )
        
        # Should not exceed capacity
        self.assertEqual(len(self.buffer), 100)
    
    def test_buffer_sampling(self):
        """Test buffer sampling."""
        # Add some transitions
        for i in range(20):
            self.buffer.push(
                np.array([i]), i % 4, float(i),
                np.array([i+1]), i % 2 == 0
            )
        
        # Sample batch
        batch = self.buffer.sample(10)
        states, actions, rewards, next_states, dones = batch
        
        self.assertEqual(len(states), 10)
        self.assertEqual(len(actions), 10)
        self.assertEqual(len(rewards), 10)
        self.assertEqual(len(next_states), 10)
        self.assertEqual(len(dones), 10)


class TestRLVisualizer(unittest.TestCase):
    """Test cases for RL visualizer."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.visualizer = RLVisualizer()
    
    def test_visualizer_initialization(self):
        """Test visualizer initialization."""
        self.assertIsNotNone(self.visualizer.config)
        self.assertIsInstance(self.visualizer.experiments, dict)
    
    def test_experiment_storage(self):
        """Test experiment data storage."""
        test_data = {
            'episode_rewards': [1, 2, 3, 4, 5],
            'episode_lengths': [10, 20, 30, 40, 50]
        }
        
        self.visualizer.save_experiment('test_exp', test_data)
        loaded_data = self.visualizer.load_experiment('test_exp')
        
        self.assertEqual(loaded_data, test_data)
    
    def test_plot_learning_curve(self):
        """Test learning curve plotting."""
        rewards = [1, 2, 3, 4, 5] * 20  # 100 episodes
        
        # Should not raise an exception
        try:
            self.visualizer.plot_learning_curve(rewards, title="Test Curve")
        except Exception as e:
            self.fail(f"plot_learning_curve raised {type(e).__name__}: {e}")
    
    def test_plot_policy_heatmap(self):
        """Test policy heatmap plotting."""
        q_table = np.random.rand(5, 5, 4)
        
        # Should not raise an exception
        try:
            self.visualizer.plot_policy_heatmap(q_table, 5, title="Test Policy")
        except Exception as e:
            self.fail(f"plot_policy_heatmap raised {type(e).__name__}: {e}")


class TestConfigManager(unittest.TestCase):
    """Test cases for configuration manager."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.config_manager = ConfigManager(self.temp_dir)
    
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_config_creation(self):
        """Test configuration creation."""
        config = self.config_manager.create_config(
            experiment_name="test_exp",
            agent_type="q_learning"
        )
        
        self.assertEqual(config.experiment_name, "test_exp")
        self.assertEqual(config.agent_type, "q_learning")
        self.assertIsNotNone(config.env_config)
        self.assertIsNotNone(config.agent_config)
    
    def test_config_save_load(self):
        """Test configuration save and load."""
        config = self.config_manager.create_config(
            experiment_name="test_exp",
            agent_type="q_learning"
        )
        
        # Save configuration
        filepath = self.config_manager.save_config(config)
        self.assertTrue(Path(filepath).exists())
        
        # Load configuration
        loaded_config = self.config_manager.load_config(filepath)
        self.assertEqual(loaded_config.experiment_name, config.experiment_name)
        self.assertEqual(loaded_config.agent_type, config.agent_type)
    
    def test_list_configs(self):
        """Test listing configurations."""
        # Create and save a config
        config = self.config_manager.create_config("test_exp", "q_learning")
        self.config_manager.save_config(config)
        
        # List configs
        configs = self.config_manager.list_configs()
        self.assertGreater(len(configs), 0)


class TestIntegration(unittest.TestCase):
    """Integration tests."""
    
    def test_full_training_loop(self):
        """Test complete training loop."""
        # Create environment
        config = GridWorldConfig(grid_size=3)
        env = GridWorldEnv(config)
        
        # Create agent
        agent_config = QLearningConfig(episodes=10)
        agent = QLearningAgent(2, 4, agent_config, use_neural_network=False)
        agent.set_grid_size(3)
        
        # Training loop
        episode_rewards = []
        for episode in range(10):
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
        
        # Check that training completed
        self.assertEqual(len(episode_rewards), 10)
        self.assertTrue(all(isinstance(r, (int, float)) for r in episode_rewards))
        
        env.close()


def run_tests():
    """Run all tests."""
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_classes = [
        TestGridWorldEnv,
        TestQLearningAgent,
        TestReplayBuffer,
        TestRLVisualizer,
        TestConfigManager,
        TestIntegration
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
