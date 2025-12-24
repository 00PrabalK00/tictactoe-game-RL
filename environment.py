"""
Tic-Tac-Toe Environment for RL Training
Manages game state and agent interactions
"""

class TicTacToeEnv:
    def __init__(self):
        self.board = [' ' for _ in range(9)]
        self.current_player = 'X'
        self.game_over = False
        self.winner = None
        
    def reset(self):
        """Reset environment to initial state"""
        self.board = [' ' for _ in range(9)]
        self.current_player = 'X'
        self.game_over = False
        self.winner = None
        return self.board.copy()
    
    def get_state(self):
        """Get current board state"""
        return self.board.copy()
    
    def is_valid_move(self, position):
        """Check if move is valid"""
        return 0 <= position < 9 and self.board[position] == ' '
    
    def make_move(self, position):
        """
        Execute move and return (next_state, reward, done, info)
        
        Returns:
            next_state: Updated board state
            reward: Reward for the move
            done: Whether game is over
            info: Additional information (winner, valid_move)
        """
        if not self.is_valid_move(position):
            # Invalid move - penalize and end game
            return self.board.copy(), -10, True, {'winner': None, 'valid_move': False}
        
        # Make the move
        self.board[position] = self.current_player
        
        # Check for winner
        winner = self.check_winner()
        
        if winner:
            self.game_over = True
            self.winner = winner
            # Reward: +1 for win, -1 for loss
            reward = 1 if winner == self.current_player else -1
            return self.board.copy(), reward, True, {'winner': winner, 'valid_move': True}
        
        # Check for tie
        if ' ' not in self.board:
            self.game_over = True
            return self.board.copy(), 0, True, {'winner': None, 'valid_move': True}
        
        # Game continues
        self.switch_player()
        return self.board.copy(), 0, False, {'winner': None, 'valid_move': True}
    
    def check_winner(self):
        """Check if there's a winner, return winner symbol or None"""
        winning_combos = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8],  # Rows
            [0, 3, 6], [1, 4, 7], [2, 5, 8],  # Columns
            [0, 4, 8], [2, 4, 6]              # Diagonals
        ]
        
        for combo in winning_combos:
            if (self.board[combo[0]] == self.board[combo[1]] == self.board[combo[2]] 
                and self.board[combo[0]] != ' '):
                return self.board[combo[0]]
        
        return None
    
    def switch_player(self):
        """Switch to the other player"""
        self.current_player = 'O' if self.current_player == 'X' else 'X'
    
    def get_current_player(self):
        """Get current player symbol"""
        return self.current_player
    
    def display_board(self):
        """Display the current board state"""
        print("\n")
        print(f" {self.board[0]} | {self.board[1]} | {self.board[2]} ")
        print("---+---+---")
        print(f" {self.board[3]} | {self.board[4]} | {self.board[5]} ")
        print("---+---+---")
        print(f" {self.board[6]} | {self.board[7]} | {self.board[8]} ")
        print("\n")
