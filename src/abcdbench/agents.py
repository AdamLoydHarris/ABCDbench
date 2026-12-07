# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Synthetic agents with known signatures, for the scorer's acceptance tests. Each sees only its
node and the last reward (the oracle also gets the goals). They search the same way: walk to the
nearest node not stepped on since the last reward (a node stepped on since then cannot be the
current goal) and not already a known goal.

- RandomWalk         : uniform actions; no structure
- RuleKnower         : knows the loop of four, not the locations; after D it returns to A
- ReturnToA          : habit - after every reward, walk back to the first goal found, then search
- NearestKnownGoal   : habit - after every reward, walk to the nearest other known goal, then search
- Oracle             : knows the goals from the start; nothing to infer
"""
# %%
from abcdbench.maze import ACTIONS, NODES, dist, toward


class Agent:
    def __init__(self, rng):
        self.rng = rng

    def begin(self, start, goals):
        self.found, self.checked, self.n_rewards, self.target = [], {start}, 0, None

    def act(self, node, reward):
        if reward:
            self.n_rewards += 1
            if node not in self.found:
                self.found.append(node)
            self.checked = {node}
            self.on_reward(node)
        self.checked.add(node)
        if self.target == node:
            self.target = None
        target = self.target if self.target is not None else self.choose(node)
        return self.step_to(node, target)

    def on_reward(self, node):
        self.target = None

    def choose(self, node):
        return self.search(node)

    def search(self, node):
        """Nearest node not stepped on since the last reward and not a known goal."""
        options = [n for n in NODES if n not in self.checked and n not in self.found]
        if not options:
            return None
        d = min(dist(node, n) for n in options)
        return self.pick([n for n in options if dist(node, n) == d])

    def step_to(self, node, target):
        if target is None or target == node:
            return self.pick(ACTIONS)
        return self.pick(toward(node, target))

    def pick(self, options):
        return options[self.rng.integers(len(options))]


class RandomWalk(Agent):
    def act(self, node, reward):
        return self.pick(ACTIONS)


class RuleKnower(Agent):
    """Searches until all four goals are known, then visits them in loop order."""
    def choose(self, node):
        if len(self.found) == 4:
            return self.found[self.n_rewards % 4]
        return self.search(node)


class ReturnToA(Agent):
    def on_reward(self, node):
        self.target = self.found[0] if node != self.found[0] else None


class NearestKnownGoal(Agent):
    def on_reward(self, node):
        others = [g for g in self.found if g != node]
        self.target = None
        if others:
            d = min(dist(node, g) for g in others)
            self.target = self.pick([g for g in others if dist(node, g) == d])


class Oracle(Agent):
    def begin(self, start, goals):
        super().begin(start, goals)
        self.goals = goals

    def choose(self, node):
        return self.goals[self.n_rewards % len(self.goals)]


AGENTS = {'random_walk': RandomWalk, 'rule_knower': RuleKnower, 'return_to_a': ReturnToA,
          'nearest_known_goal': NearestKnownGoal, 'oracle': Oracle}
