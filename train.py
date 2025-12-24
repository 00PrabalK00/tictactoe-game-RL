"""
Training script for RL agents playing Tic-Tac-Toe
Agents learn through self-play
"""

import numpy as np
import matplotlib.pyplot as plt
from environment import TicTacToeEnv
from rl_agent import QLearningAgent, RandomAgent
import time


def train_agents(agent1, agent2, env, num_episodes=10000, verbose_every=1000):
    """
    Train two agents by having them play against each other
    
    Args:
        agent1: First agent (plays X)
        agent2: Second agent (plays O)
        env: TicTacToe environment
        num_episodes: Number of training episodes
        verbose_every: Print statistics every N episodes
    
    Returns:
        stats: Dictionary with training statistics
    """
    stats = {
        'agent1_wins': 0,
        'agent2_wins': 0,
        'ties': 0,
        'agent1_win_rate': [],
        'agent2_win_rate': [],
        'tie_rate': [],
        'episodes': []
    }
    
    print(f"Starting training for {num_episodes} episodes...")
    print(f"Agent 1 ({agent1.player_symbol}): {type(agent1).__name__}")
    print(f"Agent 2 ({agent2.player_symbol}): {type(agent2).__name__}")
    print("=" * 60)
    
    start_time = time.time()
    
    for episode in range(num_episodes):
        # Reset environment and agents
        state = env.reset()
        agent1.reset_episode()
        agent2.reset_episode()
        
        done = False
        current_agent = agent1
        
        # Play one episode
        while not done:
            # Agent chooses action
            action = current_agent.choose_action(state, training=True)
            
            if action is None:
                break
            
            # Record state-action for learning
            current_agent.record_state(state, action)
            
            # Execute action
            next_state, reward, done, info = env.make_move(action)
            
            if done:
                # Game over - update Q-values
                if info['winner'] == agent1.player_symbol:
                    stats['agent1_wins'] += 1
                    agent1.learn(1)    # Agent 1 wins
                    agent2.learn(-1)   # Agent 2 loses
                elif info['winner'] == agent2.player_symbol:
                    stats['agent2_wins'] += 1
                    agent1.learn(-1)   # Agent 1 loses
                    agent2.learn(1)    # Agent 2 wins
                else:
                    stats['ties'] += 1
                    agent1.learn(0.5)  # Tie - small positive reward
                    agent2.learn(0.5)
                break
            
            # Switch agent
            state = next_state
            current_agent = agent2 if current_agent == agent1 else agent1
        
        # Track statistics
        if (episode + 1) % verbose_every == 0:
            elapsed_time = time.time() - start_time
            episodes_per_sec = (episode + 1) / elapsed_time
            
            win_rate_1 = stats['agent1_wins'] / (episode + 1) * 100
            win_rate_2 = stats['agent2_wins'] / (episode + 1) * 100
            tie_rate = stats['ties'] / (episode + 1) * 100
            
            stats['agent1_win_rate'].append(win_rate_1)
            stats['agent2_win_rate'].append(win_rate_2)
            stats['tie_rate'].append(tie_rate)
            stats['episodes'].append(episode + 1)
            
            print(f"Episode {episode + 1}/{num_episodes}")
            print(f"  Agent 1 wins: {stats['agent1_wins']} ({win_rate_1:.1f}%)")
            print(f"  Agent 2 wins: {stats['agent2_wins']} ({win_rate_2:.1f}%)")
            print(f"  Ties: {stats['ties']} ({tie_rate:.1f}%)")
            print(f"  Speed: {episodes_per_sec:.1f} episodes/sec")
            
            if hasattr(agent1, 'get_policy_size'):
                print(f"  Agent 1 Q-table size: {agent1.get_policy_size()}")
            if hasattr(agent2, 'get_policy_size'):
                print(f"  Agent 2 Q-table size: {agent2.get_policy_size()}")
            print("-" * 60)
    
    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.2f} seconds")
    print(f"Average: {num_episodes/total_time:.1f} episodes/second")
    print("=" * 60)
    
    return stats


def evaluate_agents(agent1, agent2, env, num_games=1000):
    """
    Evaluate trained agents (no learning, greedy policy only)
    
    Returns:
        results: Dictionary with evaluation results
    """
    results = {
        'agent1_wins': 0,
        'agent2_wins': 0,
        'ties': 0
    }
    
    print(f"\nEvaluating agents over {num_games} games...")
    
    for game in range(num_games):
        state = env.reset()
        agent1.reset_episode()
        agent2.reset_episode()
        
        done = False
        current_agent = agent1
        
        while not done:
            # Choose best action (no exploration)
            action = current_agent.choose_action(state, training=False)
            
            if action is None:
                break
            
            next_state, reward, done, info = env.make_move(action)
            
            if done:
                if info['winner'] == agent1.player_symbol:
                    results['agent1_wins'] += 1
                elif info['winner'] == agent2.player_symbol:
                    results['agent2_wins'] += 1
                else:
                    results['ties'] += 1
                break
            
            state = next_state
            current_agent = agent2 if current_agent == agent1 else agent1
    
    print(f"Evaluation Results:")
    print(f"  Agent 1 wins: {results['agent1_wins']} ({results['agent1_wins']/num_games*100:.1f}%)")
    print(f"  Agent 2 wins: {results['agent2_wins']} ({results['agent2_wins']/num_games*100:.1f}%)")
    print(f"  Ties: {results['ties']} ({results['ties']/num_games*100:.1f}%)")
    print("=" * 60)
    
    return results


def plot_training_progress(stats, filename='training_progress.png'):
    """Plot and save training statistics"""
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(stats['episodes'], stats['agent1_win_rate'], label='Agent 1 (X)', linewidth=2)
    plt.plot(stats['episodes'], stats['agent2_win_rate'], label='Agent 2 (O)', linewidth=2)
    plt.plot(stats['episodes'], stats['tie_rate'], label='Ties', linewidth=2)
    plt.xlabel('Episodes')
    plt.ylabel('Win Rate (%)')
    plt.title('Training Progress: Win Rates Over Time')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    total_episodes = stats['episodes'][-1]
    labels = ['Agent 1 Wins', 'Agent 2 Wins', 'Ties']
    sizes = [stats['agent1_wins'], stats['agent2_wins'], stats['ties']]
    colors = ['#ff9999', '#66b3ff', '#99ff99']
    plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    plt.title(f'Final Results ({total_episodes} episodes)')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"\nTraining plot saved to {filename}")
    plt.close()


def play_vs_agent(agent, env):
    """
    Allow human to play against trained agent
    
    Args:
        agent: Trained RL agent
        env: TicTacToe environment
    """
    print("\n" + "=" * 60)
    print("Play against the trained agent!")
    print("=" * 60)
    
    human_symbol = input("Choose your symbol (X or O): ").upper()
    while human_symbol not in ['X', 'O']:
        human_symbol = input("Invalid choice. Choose X or O: ").upper()
    
    agent_symbol = 'O' if human_symbol == 'X' else 'X'
    agent.player_symbol = agent_symbol
    
    state = env.reset()
    env.display_board()
    
    print(f"You are {human_symbol}, Agent is {agent_symbol}")
    if human_symbol == 'O':
        print("Agent goes first!")
    
    done = False
    
    while not done:
        current_player = env.get_current_player()
        
        if current_player == human_symbol:
            # Human's turn
            print("Your turn!")
            try:
                position = int(input("Enter position (1-9): ")) - 1
                if not env.is_valid_move(position):
                    print("Invalid move! Try again.")
                    continue
            except (ValueError, IndexError):
                print("Invalid input! Enter a number 1-9.")
                continue
        else:
            # Agent's turn
            print("Agent is thinking...")
            position = agent.choose_action(state, training=False)
            print(f"Agent chooses position {position + 1}")
        
        state, reward, done, info = env.make_move(position)
        env.display_board()
        
        if done:
            if info['winner'] == human_symbol:
                print("🎉 You win! 🎉")
            elif info['winner'] == agent_symbol:
                print("Agent wins! Better luck next time!")
            else:
                print("It's a tie!")
            break


def main():
    """Main training and evaluation loop"""
    env = TicTacToeEnv()
    
    # Create two Q-learning agents
    agent1 = QLearningAgent(
        player_symbol='X',
        epsilon=0.1,      # 10% exploration
        alpha=0.5,        # Learning rate
        gamma=0.9         # Discount factor
    )
    
    agent2 = QLearningAgent(
        player_symbol='O',
        epsilon=0.1,
        alpha=0.5,
        gamma=0.9
    )
    
    # Train agents
    print("Training two Q-learning agents against each other...")
    stats = train_agents(agent1, agent2, env, num_episodes=50000, verbose_every=5000)
    
    # Plot results
    plot_training_progress(stats)
    
    # Evaluate trained agents
    evaluate_agents(agent1, agent2, env, num_games=1000)
    
    # Save policies
    agent1.save_policy('agent1_policy.pkl')
    agent2.save_policy('agent2_policy.pkl')
    
    # Optional: Play against the agent
    play_choice = input("\nWould you like to play against Agent 1? (y/n): ").lower()
    if play_choice == 'y':
        play_vs_agent(agent1, env)


if __name__ == "__main__":
    main()
