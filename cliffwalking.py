import random

# Keep both values between 0 and 47.
START, GOAL = 36, 47  # Bottom-left and bottom-right
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # Up, right, down, left
ALPHA, GAMMA, EPSILON = 0.1, 0.9, 0.1
EPISODES = 5000


def grid(path=()):
    lines = []
    for row in range(4):
        line = []
        for col in range(12):
            state = row * 12 + col
            symbol = '*' if state in path else '.'
            if 37 <= state <= 46:
                symbol = 'X'
            if state == START:
                symbol = 'S'
            if state == GOAL:
                symbol = 'G'
            line.append(symbol)
        lines.append(' '.join(line))
    return lines


def move(state, action):
    row, col = divmod(state, 12)
    dr, dc = MOVES[action]
    row = max(0, min(3, row + dr))
    col = max(0, min(11, col + dc))
    state = row * 12 + col
    if 37 <= state <= 46 and state != GOAL:
        return START, -100           # Falling resets; episode continues
    return state, -1


def best_action(q, state):
    return q[state].index(max(q[state]))


def choose_action(q, state):
    if random.random() < EPSILON:
        return random.randrange(4)  # Explore
    return best_action(q, state)    # Use the best score


def train(algorithm):
    random.seed(7)
    q = [[0.0] * 4 for _ in range(48)]
    falls, rewards = 0, []
    for episode in range(EPISODES):
        state, total = START, 0
        action = choose_action(q, state)
        for step in range(1000):
            next_state, reward = move(state, action)
            total += reward
            falls += (reward == -100)
            next_action = choose_action(q, next_state)

            if algorithm == 'Q-learning': # Q learning
                future = max(q[next_state])
            else:
                future = q[next_state][next_action] # SARSA
            if next_state == GOAL:
                future = 0
            q[state][action] += ALPHA * (reward + GAMMA * future - q[state][action])

            state, action = next_state, next_action
            if state == GOAL:
                break
        rewards.append(total)
    return q, falls, rewards


def final_path(q):
    state, path, total = START, [START], 0
    for step in range(100): 
        state, reward = move(state, best_action(q, state))
        path.append(state)
        total += reward
        if state == GOAL:
            break
    return path, total


def main():
    print('\nCLIFF WALKING: Q-LEARNING vs SARSA\n')
    print('\n'.join(grid()))
    print('\nS = start   G = goal   X = cliff   * = learned path')
    print(f'\nTraining each algorithm for {EPISODES} episodes.')

    results = []
    for algorithm in ['Q-learning', 'SARSA']:
        q, falls, rewards = train(algorithm)
        path, total = final_path(q)
        results.append((path, total, falls, rewards))

    print("\nQ-learning                    SARSA")

    for left, right in zip(grid(results[0][0]), grid(results[1][0])):
        print(left + "       " + right)
    print()

    for name, (path, total, falls, rewards) in zip(['Q-learning', 'SARSA'], results):
        print(f'\n{name}:')
        print(f'  Reached goal: {path[-1] == GOAL}')
        print(f'  Final path: {len(path) - 1} steps, reward {total}')
        print(f'  Cliff falls during training: {falls}')
        print(f'  Average reward in last 100 training episodes: {sum(rewards[-100:])/100:.2f}')

    print('\nCompleted')


if __name__ == '__main__':
    main()
