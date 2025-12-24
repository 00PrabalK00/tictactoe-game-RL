# Tic-Tac-Toe Reinforcement Learning

Train AI agents to play Tic-Tac-Toe using Q-Learning reinforcement learning.

## Features

- **Q-Learning Agents**: Implements Q-learning algorithm for optimal strategy learning
- **Self-Play Training**: Two agents train against each other
- **Win Path Optimization**: Agents discover optimal moves through exploration and exploitation
- **Training Visualization**: Plots showing win rates and learning progress
- **Policy Persistence**: Save and load trained agent policies
- **Human vs Agent**: Play against trained agents

## Files

- `environment.py` - Tic-Tac-Toe game environment
- `rl_agent.py` - Q-Learning agent implementation
- `train.py` - Training loop and evaluation
- `tictactoe.py` - Original human vs human game

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Train Agents

Run the training script to train two agents against each other:

```bash
python train.py
```

This will:
1. Train two Q-learning agents for 50,000 episodes
2. Display training statistics every 5,000 episodes
3. Generate a training progress plot (`training_progress.png`)
4. Evaluate the trained agents over 1,000 games
5. Save the learned policies to `agent1_policy.pkl` and `agent2_policy.pkl`
6. Optionally allow you to play against the trained agent

### Customize Training

Edit `train.py` to adjust hyperparameters:

```python
agent = QLearningAgent(
    player_symbol='X',
    epsilon=0.1,    # Exploration rate (0-1)
    alpha=0.5,      # Learning rate (0-1)
    gamma=0.9       # Discount factor (0-1)
)

# Train for more/fewer episodes
stats = train_agents(agent1, agent2, env, num_episodes=100000)
```

## How It Works

### Q-Learning Algorithm

The agents use Q-learning, a model-free reinforcement learning algorithm:

1. **State**: Current board configuration
2. **Action**: Choosing a position (0-8) to place their mark
3. **Reward**: 
   - +1 for winning
   - -1 for losing
   - +0.5 for tie
   - 0 for ongoing game

4. **Q-Value Update**:
   ```
   Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]
   ```

### Training Process

- Agents use **epsilon-greedy exploration**: 
  - 90% of the time: choose best known move (exploitation)
  - 10% of the time: choose random move (exploration)
  
- Through thousands of games, agents learn which moves lead to wins in different board states

- The Q-table grows to map state-action pairs to expected rewards

## Results

After training, you'll see:
- **Win rates** for each agent over time
- **Q-table size** (number of state-action pairs learned)
- **Training speed** (episodes per second)
- **Final evaluation** with pure exploitation (no exploration)

Typically, well-trained agents will converge to mostly ties when playing optimally against each other.

## Play Original Game

To play the original human vs human version:

```bash
python tictactoe.py
```
