"""
Simple Tic-Tac-Toe Game
Players alternate turns placing X and O on a 3x3 grid
First to get 3 in a row (horizontal, vertical, or diagonal) wins
"""

class TicTacToe:
    def __init__(self):
        self.board = [' ' for _ in range(9)]  # 3x3 board represented as list
        self.current_player = 'X'
        self.game_over = False
        self.winner = None
        
    def display_board(self):
        """Display the current board state"""
        print("\n")
        print(f" {self.board[0]} | {self.board[1]} | {self.board[2]} ")
        print("---+---+---")
        print(f" {self.board[3]} | {self.board[4]} | {self.board[5]} ")
        print("---+---+---")
        print(f" {self.board[6]} | {self.board[7]} | {self.board[8]} ")
        print("\n")
        
    def display_positions(self):
        """Show position numbers for reference"""
        print("\nPosition numbers:")
        print(" 1 | 2 | 3 ")
        print("---+---+---")
        print(" 4 | 5 | 6 ")
        print("---+---+---")
        print(" 7 | 8 | 9 ")
        print("\n")
        
    def is_valid_move(self, position):
        """Check if the move is valid"""
        return 0 <= position < 9 and self.board[position] == ' '
    
    def make_move(self, position):
        """Place the current player's mark on the board"""
        if self.is_valid_move(position):
            self.board[position] = self.current_player
            return True
        return False
    
    def check_winner(self):
        """Check if there's a winner"""
        # Define winning combinations (indices)
        winning_combos = [
            [0, 1, 2],  # Top row
            [3, 4, 5],  # Middle row
            [6, 7, 8],  # Bottom row
            [0, 3, 6],  # Left column
            [1, 4, 7],  # Middle column
            [2, 5, 8],  # Right column
            [0, 4, 8],  # Diagonal top-left to bottom-right
            [2, 4, 6]   # Diagonal top-right to bottom-left
        ]
        
        for combo in winning_combos:
            if (self.board[combo[0]] == self.board[combo[1]] == self.board[combo[2]] 
                and self.board[combo[0]] != ' '):
                self.winner = self.board[combo[0]]
                self.game_over = True
                return True
        
        # Check for tie (board full)
        if ' ' not in self.board:
            self.game_over = True
            return False
        
        return False
    
    def switch_player(self):
        """Switch to the other player"""
        self.current_player = 'O' if self.current_player == 'X' else 'X'
    
    def play(self):
        """Main game loop"""
        print("=" * 40)
        print("Welcome to Tic-Tac-Toe!")
        print("=" * 40)
        self.display_positions()
        
        while not self.game_over:
            self.display_board()
            print(f"Player {self.current_player}'s turn")
            
            try:
                # Get player input (1-9, convert to 0-8 index)
                position = int(input("Enter position (1-9): ")) - 1
                
                if self.make_move(position):
                    # Check if this move resulted in a win
                    if self.check_winner():
                        break
                    # Switch to other player
                    self.switch_player()
                else:
                    print("Invalid move! That position is already taken or out of range.")
                    
            except (ValueError, IndexError):
                print("Invalid input! Please enter a number between 1 and 9.")
        
        # Game over - display final board and result
        self.display_board()
        
        if self.winner:
            print(f"{'=' * 40}")
            print(f"🎉 Player {self.winner} wins! 🎉")
            print(f"{'=' * 40}")
        else:
            print(f"{'=' * 40}")
            print(f"It's a tie! Well played both players!")
            print(f"{'=' * 40}")
    
    def reset(self):
        """Reset the game for a new round"""
        self.board = [' ' for _ in range(9)]
        self.current_player = 'X'
        self.game_over = False
        self.winner = None


def main():
    """Main function to run the game with replay option"""
    while True:
        game = TicTacToe()
        game.play()
        
        # Ask if players want to play again
        play_again = input("\nPlay again? (y/n): ").lower()
        if play_again != 'y':
            print("\nThanks for playing! Goodbye!")
            break


if __name__ == "__main__":
    main()
