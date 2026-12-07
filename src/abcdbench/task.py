# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

One ABCD session: reward +1 on arriving at the current goal (not for staying on it), which then
advances A -> B -> C -> D -> A. Rewards depend only on the goals and the path, so they can always
be recomputed from a logged path (`reward_steps`), and the scorer never trusts logged rewards.
"""
# %%
from abcdbench.maze import move


class Session:
    def __init__(self, goals, start):
        assert start not in goals, 'sessions start on a non-goal node'
        self.goals, self.node, self.goal_idx = tuple(goals), start, 0

    @property
    def goal(self):
        return self.goals[self.goal_idx]

    def step(self, action):
        """Move; returns (node, reward)."""
        previous, self.node = self.node, move(self.node, action)
        reward = int(self.node != previous and self.node == self.goal)
        if reward:
            self.goal_idx = (self.goal_idx + 1) % len(self.goals)
        return self.node, reward


def reward_steps(goals, path):
    """
    path: nodes visited, path[0] = start, path[t] = node after step t.
    Returns [(t, goal_idx)] for every reward, in order.
    """
    events, goal_idx = [], 0
    for t in range(1, len(path)):
        if path[t] != path[t - 1] and path[t] == goals[goal_idx]:
            events.append((t, goal_idx))
            goal_idx = (goal_idx + 1) % len(goals)
    return events


def play(agent, goals, start, n_steps):
    """Run a synthetic agent for one session. Returns {'goals', 'start', 'path', 'actions'}."""
    session = Session(goals, start)
    agent.begin(start, goals)
    path, actions, reward = [start], [], 0
    for _ in range(n_steps):
        action = agent.act(session.node, reward)
        node, reward = session.step(action)
        path.append(node)
        actions.append(action)
    return {'goals': tuple(goals), 'start': start, 'path': path, 'actions': actions}
