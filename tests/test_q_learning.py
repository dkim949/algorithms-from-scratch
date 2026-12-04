"""Tabular Q-learning should solve an empty 4 by 4 grid."""

import numpy as np

from reinforcement.q_learning import GridWorld, QLearning


def test_one_backup_matches_the_update_rule():
    agent = QLearning(n_states=2, n_actions=2, learning_rate=0.5, discount=0.5, seed=0)
    agent.update(state=0, action=1, reward=1.0, next_state=1, done=True)
    assert agent.q_table[0, 1] == 0.5
    assert np.all(agent.q_table[0, 0] == 0.0)


def test_greedy_policy_reaches_the_corner_in_six_steps():
    env = GridWorld(size=4)
    agent = QLearning(
        env.n_states,
        env.n_actions,
        learning_rate=0.8,
        discount=0.99,
        epsilon=1.0,
        seed=0,
    )
    agent.train(env, n_episodes=400)
    assert agent.rollout_length(env) == 6


def test_seed_reproduces_the_table():
    def trained(seed):
        env = GridWorld(size=3)
        agent = QLearning(env.n_states, env.n_actions, seed=seed)
        agent.train(env, n_episodes=30)
        return agent.q_table.copy()

    assert np.allclose(trained(1), trained(1))
    assert not np.allclose(trained(1), trained(2))
