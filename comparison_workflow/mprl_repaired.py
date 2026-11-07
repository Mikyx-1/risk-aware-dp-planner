"""Principled repairs of the released MPRL candidate generator.

The pinned release and its literal acceleration remain separate references.
This implementation retains Q-greedy rollouts, tied-greedy anchors followed by
suboptimal anchors, SIM, and the released risk objective. It never supplies a
route from a second planner. The initial failed rollout can seed anchor work,
but subsequent failed rollouts are discarded and never recursively expanded.

Training remains the released, until-goal episodic learner. Its nominal
100-step counter never advances; imposing that number as a new cutoff would
prevent learning routes longer than 100 moves. A connectivity check instead
rejects unreachable tasks before that learner can run forever. The check
returns no route and does not initialize Q or consume random numbers.
"""
from __future__ import annotations

from collections import deque
import random

from ._support.sim_fast import geometric_filter


_OPPOSITE = {0: 1, 1: 0, 2: 3, 3: 2}
_TOLERANCE = 1e-3


def _check_reachable(agent, start, goal):
    """Validate the terminal episode without constructing a planning route."""
    legal = agent.env.able_state
    if start not in legal or goal not in legal:
        raise ValueError('MPRL training start and goal must be traversable')
    pending, reached = deque([start]), {start}
    while pending:
        state = pending.popleft()
        if state == goal:
            return
        for action in agent.legal_actions_cache[state]:
            successor = agent.env.get_state_action_space(state, action)
            if successor in legal and successor not in reached:
                reached.add(successor)
                pending.append(successor)
    raise ValueError('MPRL until-goal training requires a reachable goal')


class RepairedMultiPathGenerator:
    """Released MPRL anchor enumeration with legal, aligned, finite work."""

    def __init__(self, env, Q, s0, sg, N=2000, T=20):
        if not isinstance(N, int) or isinstance(N, bool) or N < 1:
            raise ValueError('MPRL candidate count must be a positive integer')
        if not isinstance(T, int) or isinstance(T, bool) or T < 0:
            raise ValueError('MPRL horizon must be a nonnegative integer')
        self.env, self.Q, self.s0, self.sg = env, Q, s0, sg
        self.N, self.T = N, T
        self.X_bar, self.B_list, self.P_list = {}, {}, {}
        self._legal_cache = {}
        self.diagnostics = {}
        self._reset_diagnostics()

    def _reset_diagnostics(self):
        self.diagnostics = dict(candidate_count=0, attempted_rollouts=0,
            incomplete_rollouts=0, initialized_q_states=0,
            initialized_q_actions=0, legality_rejections=0)

    def _row(self, state):
        """Initialize unseen legal rows exactly as zero-initialized Q learning."""
        if state not in self.env.able_state:
            return {}
        if state not in self._legal_cache:
            self._legal_cache[state] = tuple(action
                for action in range(self.env.n_actions)
                if self.env.get_state_action_space(state, action) in self.env.able_state)
        if state not in self.Q:
            self.Q[state] = {}
            self.diagnostics['initialized_q_states'] += 1
        row = self.Q[state]
        for action in self._legal_cache[state]:
            if action not in row:
                row[action] = 0.0
                self.diagnostics['initialized_q_actions'] += 1
        # Keep trained values and their insertion order, excluding illegal
        # actions even if a caller supplied an inconsistent Q row.
        return {action: value for action, value in row.items()
                if action in self._legal_cache[state]}

    def _apply_action(self, state, action):
        if action not in self._row(state):
            self.diagnostics['legality_rejections'] += 1
            return None
        successor = self.env.get_state_action_space(state, action)
        if successor not in self.env.able_state:
            self.diagnostics['legality_rejections'] += 1
            return None
        return successor

    @staticmethod
    def limit_action(previous_action):
        return _OPPOSITE.get(previous_action)

    @staticmethod
    def manhattan_distance(state1, state2):
        return abs(state1[0] - state2[0]) + abs(state1[1] - state2[1])

    def _rollout(self, current_state, Action, Actions, Previous_path, suboptimal):
        self.diagnostics['attempted_rollouts'] += 1
        if Previous_path:
            cutoff = Previous_path.index(current_state)
            path = list(Previous_path[:cutoff + 1])
            actions = list(Actions[:cutoff])
        else:
            cutoff, path, actions = -1, [current_state], []
        visited = set(path)
        forced = Action is not None
        while current_state != self.sg and len(actions) < self.T:
            if self.manhattan_distance(current_state, self.sg) > self.T - len(actions):
                break
            row = self._row(current_state)
            if not row:
                break
            if forced:
                action, forced = Action, False
            elif suboptimal:
                maximum = max(row.values())
                best = [a for a, value in row.items()
                        if abs(value - maximum) < _TOLERANCE]
                reverse = self.limit_action(actions[-1]) if actions else None
                if reverse in best:
                    best.remove(reverse)
                if not best:
                    # Retain the released random fallback while excluding the
                    # reverse action from the fallback as well as the maxima.
                    best = [a for a in row if a != reverse]
                if not best:
                    break
                action = random.choice(best)
            else:
                action = max(row, key=row.__getitem__)
            successor = self._apply_action(current_state, action)
            if successor is None or successor in visited:
                break
            # Append the action only when its successor is appended, so every
            # failed prefix also has exactly one action per actual edge.
            actions.append(action)
            path.append(successor)
            visited.add(successor)
            current_state = successor
        if current_state != self.sg:
            self.diagnostics['incomplete_rollouts'] += 1
        return tuple(path), tuple(actions), cutoff

    def greedy_policy(self, current_state, Action=None, Actions=None,
                      Previous_path=None, visited=None):
        return self._rollout(current_state, Action, Actions, Previous_path, False)

    def sub_greedy_policy(self, current_state, Action=None, Actions=None,
                          Previous_path=None, visited=None):
        return self._rollout(current_state, Action, Actions, Previous_path, True)

    def find_potential_anchors(self, Path):
        states = Path[:-1] if Path and Path[-1] == self.sg else Path
        return [state for state in states
                if len(self._row(state)) >= (2 if state == self.s0 else 3)]

    def _update_lists(self, Path, Actions, limit_t, suboptimal):
        target = self.P_list if suboptimal else self.B_list
        target.clear()
        anchors = set(self.find_potential_anchors(Path))
        for i, anchor in enumerate(Path):
            if i <= limit_t or anchor not in anchors:
                continue
            row = self._row(anchor)
            maximum = max(row.values())
            chosen = Actions[i] if i < len(Actions) else None
            reverse = self.limit_action(Actions[i - 1]) if i else None
            alternatives = [a for a in row if a != chosen and a != reverse]
            if suboptimal:
                alternatives = [a for a in alternatives
                                if maximum - row[a] >= _TOLERANCE]
                if i:
                    alternatives.sort(key=row.__getitem__, reverse=True)
            elif i:
                alternatives = [a for a in alternatives
                                if maximum - row[a] < _TOLERANCE]
                random.shuffle(alternatives)
            if alternatives:
                target[anchor] = alternatives

    def update_lists(self, Path, Actions, limit_t):
        self._update_lists(Path, Actions, limit_t, False)

    def update_lists_suboptimal(self, Path, Actions, limit_t):
        self._update_lists(Path, Actions, limit_t, True)

    def _complete(self, path, actions):
        return (bool(path) and path[0] == self.s0 and path[-1] == self.sg
                and len(actions) == len(path) - 1 <= self.T)

    @staticmethod
    def _remember(work, path, actions, cutoff):
        old = work.get(path)
        if old is None or cutoff < old['limit_t']:
            work[path] = dict(actions=actions, limit_t=cutoff)

    def generate_paths(self):
        self.X_bar.clear()
        self.B_list.clear()
        self.P_list.clear()
        self._reset_diagnostics()
        if self.s0 not in self.env.able_state or self.sg not in self.env.able_state:
            raise ValueError('MPRL candidate start and goal must be traversable')
        base, actions, cutoff = self.greedy_policy(self.s0)
        frontier, all_work = {}, {}
        self._remember(frontier, base, actions, cutoff)
        self._remember(all_work, base, actions, cutoff)
        if self._complete(base, actions):
            self.X_bar[base] = dict(actions=actions, limit_t=cutoff)
        expanded = {}

        def expand(seeds, suboptimal):
            produced = {}
            for path, record in seeds.items():
                key = (suboptimal, path)
                cutoff = record['limit_t']
                if key in expanded and expanded[key] <= cutoff:
                    continue
                expanded[key] = cutoff
                update = self.update_lists_suboptimal if suboptimal else self.update_lists
                rollout = self.sub_greedy_policy if suboptimal else self.greedy_policy
                update(path, record['actions'], cutoff)
                target = self.P_list if suboptimal else self.B_list
                # Rollouts never consume/mutate the anchor lists they iterate.
                for anchor, choices in tuple(target.items()):
                    for action in tuple(choices):
                        new_path, new_actions, new_cutoff = rollout(anchor, action,
                            Actions=record['actions'], Previous_path=path)
                        if self._complete(new_path, new_actions):
                            self._remember(produced, new_path, new_actions, new_cutoff)
                            self._remember(all_work, new_path, new_actions, new_cutoff)
                            self._remember(self.X_bar, new_path, new_actions, new_cutoff)
                            if len(self.X_bar) >= self.N:
                                return produced
            return produced

        # Retain the initial legal prefix as work if its greedy rollout failed.
        # Every subsequent frontier contains complete candidates only.
        while frontier and len(self.X_bar) < self.N:
            frontier = expand(frontier, False)
        # Then alternate a suboptimal deviation with tied-greedy deviations.
        # Keep suboptimal results even when they have no tied-greedy successors.
        frontier = dict(all_work)
        while frontier and len(self.X_bar) < self.N:
            suboptimal = expand(frontier, True)
            if not suboptimal or len(self.X_bar) >= self.N:
                break
            frontier = expand(suboptimal, False)
            for path, record in suboptimal.items():
                self._remember(frontier, path, record['actions'], record['limit_t'])
        self.diagnostics['candidate_count'] = len(self.X_bar)
        return self.X_bar


def install(namespace, problem, context):
    """Install repairs after source acceleration, preserving other stages."""
    select = namespace['safer_path']
    learn = namespace['MPRLQLearningAgent'].q_learning

    class TrialGenerator(RepairedMultiPathGenerator):
        def generate_paths(self):
            paths = super().generate_paths()
            context['mprl_repair_diagnostics'] = dict(self.diagnostics)
            context['mprl_no_complete_candidate'] = not bool(paths)
            return paths

    def checked_learning(agent, alpha=.1, gamma=.9, epsilon=.4, start=None, goal=None):
        _check_reachable(agent, start, goal)
        return learn(agent, alpha, gamma, epsilon, start, goal)

    def select_or_no_path(path_set, risk_map):
        if not path_set:
            context['mprl_no_complete_candidate'] = True
            # Transport only: the engine records explicit no_path and still
            # generates the same common human forecast and execution tape.
            return [problem.start]
        return select(path_set, risk_map)

    namespace['MultiPathGenerator'] = TrialGenerator
    namespace['MPRLQLearningAgent'].q_learning = checked_learning
    namespace['safer_path'] = select_or_no_path
    namespace['SIM'] = lambda env, paths, beta=.5: geometric_filter(
        env, paths, beta, repaired=True)
    return TrialGenerator
