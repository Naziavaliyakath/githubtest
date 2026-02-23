"""
Implement your AI here
Do not change the API signatures for __init__ or __call__
__call__ must return a valid action
"""
class Submission:
    def __init__(self, board_size, win_size):
        ### Add any additional initiation code here
        pass

    def __call__(self, state):

        ### Replace with your implementation
        actions = state.valid_actions()
        return actions[-1]
    
# submission.py

import numpy as np
import random
import gomoku as gm

# Helper Functions

def turn_bound(state):
    is_max = state.is_max_turn()
    fewest_moves = state.board[gm.EMPTY].sum() # start with total empty cells
    
    # check possible win routes for each player
    corr = state.corr
    min_routes = (corr[:, gm.EMPTY] + corr[:, gm.MIN] == state.win_size)
    max_routes = (corr[:, gm.EMPTY] + corr[:, gm.MAX] == state.win_size)
    
    # calculate estimated turns to win for each player
    min_turns = 2 * corr[:, gm.EMPTY] - (0 if is_max else 1)
    max_turns = 2 * corr[:, gm.EMPTY] - (1 if is_max else 0)
    
    # update fewest_moves if faster win paths are found
    if min_routes.any():
        moves_to_win = min_turns.flatten()[min_routes.flatten()].min()
        fewest_moves = min(fewest_moves, moves_to_win)
    if max_routes.any():
        moves_to_win = max_turns.flatten()[max_routes.flatten()].min()
        fewest_moves = min(fewest_moves, moves_to_win)

    return fewest_moves
    
# given a winning pattern, find the one empty cell to play in
def find_empty(state, p, r, c):
    if p == 0: # horizontal
        return r, c + state.board[gm.EMPTY, r, c:c + state.win_size].argmax()
    if p == 1: # vertical
        return r + state.board[gm.EMPTY, r:r + state.win_size, c].argmax(), c
    if p == 2:  # diagonal
        rng = np.arange(state.win_size)
        offset = state.board[gm.EMPTY, r + rng, c + rng].argmax()
        return r + offset, c + offset
    if p == 3: # antidiagonal
        rng = np.arange(state.win_size)
        offset = state.board[gm.EMPTY, r - rng, c + rng].argmax()
        return r - offset, c + offset
            # None indicates no empty found
    return None

# fast look-aheads to short-circuit the minimax search when possible
def look_ahead(state):
    player = state.current_player()
    sign = +1 if player == gm.MAX else -1
    magnitude = state.board[gm.EMPTY].sum()

    # win immediately if only one move away
    corr = state.corr
    idx = np.argwhere((corr[:, gm.EMPTY] == 1) & (corr[:, player] == state.win_size - 1))
    if idx.shape[0] > 0:
        p, r, c = idx[0]
        action = find_empty(state, p, r, c)
        return sign * magnitude, action
    
    # otherwise, block opponent if they have more than 2 ways to win next turn
    opponent = gm.MIN if state.is_max_turn() else gm.MAX
    loss_empties = set()
    idx = np.argwhere((corr[:, gm.EMPTY] == 1) & (corr[:, opponent] == state.win_size - 1))
    for p, r, c in idx:
        pos = find_empty(state, p, r, c)
        loss_empties.add(pos)
        if len(loss_empties) > 1:
            score = -sign * (magnitude - 1)
            return score, pos

    return 0, None

# minimax algorithm with alpha-beta pruning and evaluation
def minimax(state, max_depth, alpha=-np.inf, beta=np.inf):
    score, action = look_ahead(state)
    if score != 0: return score, action

    if state.is_game_over():
        return state.current_score(), None

    actions = state.valid_actions()
    
    # heuristic ordering: prioritize crowded areas + random tie break
    rank = -state.corr[:, 1:].sum(axis=(0, 1)) - np.random.rand(*state.board.shape[1:])
    rank = rank[state.board[gm.EMPTY] > 0]
    scrambler = np.argsort(rank)

    # custom evaluation function for non-terminal leaf nodes
    def pattern_eval(state):
        score = 0
        corr = state.corr  # shape: (4 directions, 3 states, H, W)

        # weights for patterns of increasing lengths. Weight is 1 if min/max has only one o/x, weight is 10 if there are two, etc.
        weights = {1: 1, 2: 10, 3: 50, 4: 500}

        for length, weight in weights.items():
            # favor MIN for having open lines of length with remaining empty spots
            min_pattern = (corr[:, gm.MIN] == length) & (corr[:, gm.EMPTY] >= state.win_size - length)
            score += weight * np.sum(min_pattern)

            # penalize MAX for same patterns (MIN should block)
            max_pattern = (corr[:, gm.MAX] == length) & (corr[:, gm.EMPTY] >= state.win_size - length)
            score -= weight * np.sum(max_pattern)

        return score

  # stop search if too deep or game won't end soon
    if turn_bound(state) > max_depth:
        return 0, actions[scrambler[0]]
        
# recursive minimax with alpha-beta pruning
    best_action = None
    if state.is_max_turn():
        bound = -np.inf
        for a in scrambler:
            action = actions[a]
            child = state.perform(action)
            utility, _ = minimax(child, max_depth - 1, alpha, beta)
            if utility > bound:
                bound, best_action = utility, action
            if bound >= beta: break #beta cut-off
            alpha = max(alpha, bound)
    else:
        bound = +np.inf
        for a in scrambler:
            action = actions[a]
            child = state.perform(action)
            utility, _ = minimax(child, max_depth - 1, alpha, beta)
            if utility < bound:
                bound, best_action = utility, action
            if bound <= alpha: break #alpha cut-off
            beta = min(beta, bound)

    return bound, best_action

# Policy wrapper
class Submission:
    def __init__(self, board_size, win_size):
            ### Add any additional initiation code here
        self.max_depth = 4  # can tune this for balance between performance and strength

    def __call__(self, state):
            ### Replace with your implementation
        _, action = minimax(state, self.max_depth)
        return action
