"""
Reinforcement Learning Agent for Tic-Tac-Toe
Uses Q-Learning to learn optimal strategies
"""

import numpy as np
import pickle
import random
from collections import defaultdict


class QLearningAgent:
    def __init__(self, player_symbol, epsilon=0.1, alpha=0.5, gamma=0.9):
        """
        Initialize Q-Learning Agent
        
        Args:
            player_symbol: 'X' or 'O'
            epsilon: Exploration rate (probability of random action)
            alpha: Learning rate
            gamma: Discount factor for future rewards
        """
        self.player_symbol = player_symbol
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        self.q_table = defaultdict(float)  # Q(state, action) values
        self.state_history = []  # Track states visited in current episode
        
    def get_state_key(self, board):
        """Convert board to hashable state representation"""
        return tuple(board)
    
    def get_available_actions(self, board):
        """Get list of valid moves (empty positions)"""
        return [i for i, cell in enumerate(board) if cell == ' ']
    
    def choose_action(self, board, training=True):
        """
        Choose action using epsilon-greedy policy
        
        Args:
            board: Current board state
            training: If True, use epsilon-greedy; if False, always choose best action
        """
        available_actions = self.get_available_actions(board)
        
        if not available_actions:
            return None
        
        state_key = self.get_state_key(board)
        
        # Exploration: random action
        if training and random.random() < self.epsilon:
            return random.choice(available_actions)
        
        # Exploitation: choose best action based on Q-values
        q_values = [self.q_table[(state_key, action)] for action in available_actions]
        max_q = max(q_values)
        
        # If multiple actions have same Q-value, choose randomly among them
        best_actions = [action for action, q in zip(available_actions, q_values) if q == max_q]
        return random.choice(best_actions)
    
    def learn(self, reward):
        """
        Update Q-values based on the episode outcome
        Uses backwards update through state history
        """
        # Update Q-values for all states visited in reverse order
        for i in range(len(self.state_history) - 1, -1, -1):
            state, action = self.state_history[i]
            state_key = self.get_state_key(state)
            
            # Get max Q-value for next state
            if i < len(self.state_history) - 1:
                next_state, _ = self.state_history[i + 1]
                next_state_key = self.get_state_key(next_state)
                available_next_actions = self.get_available_actions(list(next_state))
                
                if available_next_actions:
                    max_next_q = max([self.q_table[(next_state_key, a)] 
                                     for a in available_next_actions])
                else:
                    max_next_q = 0
            else:
                # Terminal state
                max_next_q = 0
            
            # Q-learning update rule
            old_q = self.q_table[(state_key, action)]
            self.q_table[(state_key, action)] = old_q + self.alpha * (
                reward + self.gamma * max_next_q - old_q
            )
            
            # Decay reward for earlier states
            reward = reward * self.gamma
    
    def record_state(self, board, action):
        """Record state-action pair for later learning"""
        self.state_history.append((tuple(board), action))
    
    def reset_episode(self):
        """Clear state history for new episode"""
        self.state_history = []
    
    def save_policy(self, filename):
        """Save Q-table to file"""
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
        print(f"Policy saved to {filename}")
    
    def load_policy(self, filename):
        """Load Q-table from file"""
        try:
            with open(filename, 'rb') as f:
                self.q_table = defaultdict(float, pickle.load(f))
            print(f"Policy loaded from {filename}")
        except FileNotFoundError:
            print(f"No saved policy found at {filename}")
    
    def get_policy_size(self):
        """Return number of state-action pairs learned"""
        return len(self.q_table)


class RandomAgent:
    """Simple random agent for baseline comparison"""
    
    def __init__(self, player_symbol):
        self.player_symbol = player_symbol
    
    def choose_action(self, board, training=True):
        """Choose random valid action"""
        available_actions = [i for i, cell in enumerate(board) if cell == ' ']
        return random.choice(available_actions) if available_actions else None
    
    def record_state(self, board, action):
        """No-op for random agent"""
        pass
    
    def learn(self, reward):
        """No-op for random agent"""
        pass
    
    def reset_episode(self):
        """No-op for random agent"""
        pass
