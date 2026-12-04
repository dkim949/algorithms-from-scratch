"""Tabular Q-learning from scratch.

Idea
----
A grid world pays -1 per step until the agent reaches the opposite corner.
The agent stores one value per state and action. After each step it moves
that value toward the observed reward plus the discounted best next value.

Math
----
    Q(s, a) := Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))

On a terminal step the future term is omitted. Exploration is epsilon-greedy
and epsilon decays during ``train``. ``predict`` is greedy and breaks ties
toward the smaller action index.
"""

import numpy as np


# 1. Environment -------------------------------------------------------------
class GridWorld:
    """Empty square grid. State 0 is the start. The last state is the goal."""

    def __init__(self, size=4):
        self.size = size
        self.n_states = size * size
        self.n_actions = 4
        self.goal = self.n_states - 1
        self.state = 0

    def reset(self):
        self.state = 0
        return self.state

    def step(self, action):
        row, col = divmod(self.state, self.size)
        if action == 0:
            row = max(0, row - 1)
        elif action == 1:
            col = min(self.size - 1, col + 1)
        elif action == 2:
            row = min(self.size - 1, row + 1)
        elif action == 3:
            col = max(0, col - 1)
        self.state = row * self.size + col
        done = self.state == self.goal
        reward = 0.0 if done else -1.0
        return self.state, reward, done


# 2. Learner -----------------------------------------------------------------
class QLearning:
    """Tabular Q-learning with epsilon-greedy exploration."""

    def __init__(
        self,
        n_states,
        n_actions,
        learning_rate=0.5,
        discount=0.95,
        epsilon=1.0,
        seed=0,
    ):
        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        self.seed = seed
        self.n_actions = n_actions
        self.q_table = np.zeros((n_states, n_actions))
        self.rng = np.random.default_rng(seed)

    def predict(self, state):
        """Greedy action. Ties keep the smaller action index."""
        return int(np.argmax(self.q_table[state]))

    def update(self, state, action, reward, next_state, done):
        future = 0.0 if done else self.discount * np.max(self.q_table[next_state])
        target = reward + future
        current = self.q_table[state, action]
        self.q_table[state, action] = current + self.learning_rate * (target - current)

    def train(self, env, n_episodes=400, max_steps=None):
        """Run episodes. Epsilon decays by 0.99 after each episode, floored at 0.05."""
        if max_steps is None:
            max_steps = env.n_states * 4
        epsilon = self.epsilon
        for _ in range(n_episodes):
            state = env.reset()
            for _step in range(max_steps):
                if self.rng.random() < epsilon:
                    action = int(self.rng.integers(0, env.n_actions))
                else:
                    action = self.predict(state)
                next_state, reward, done = env.step(action)
                self.update(state, action, reward, next_state, done)
                state = next_state
                if done:
                    break
            epsilon = max(0.05, epsilon * 0.99)
        self.epsilon = epsilon
        return self

    def rollout_length(self, env, max_steps=None):
        """Steps for the greedy policy to reach the goal, or None if it does not."""
        if max_steps is None:
            max_steps = env.n_states * 2
        state = env.reset()
        for step in range(1, max_steps + 1):
            _next, _reward, done = env.step(self.predict(state))
            state = env.state
            if done:
                return step
        return None


# 3. Demo --------------------------------------------------------------------
def _demo():
    env = GridWorld(size=4)
    agent = QLearning(env.n_states, env.n_actions, seed=0)
    agent.train(env, n_episodes=300)
    print("greedy steps", agent.rollout_length(env))


if __name__ == "__main__":
    _demo()
