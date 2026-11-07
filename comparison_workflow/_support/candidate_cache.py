"""Cache immutable policy decisions while retaining the source generation loop."""
from __future__ import annotations
import ast
from functools import lru_cache
from pathlib import Path

_OPPOSITE={0:1,1:0,2:3,3:2}


@lru_cache(maxsize=16)
def _cached_greedy_code(filename, contents):
    tree=ast.parse(contents,filename=filename)
    cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='MultiPathGenerator')
    method=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='greedy_policy')
    replaced=0
    class CacheMaximum(ast.NodeTransformer):
        def visit_Call(self,node):
            nonlocal replaced
            if isinstance(node.func,ast.Name) and node.func.id=='max':
                replaced+=1
                return ast.copy_location(ast.parse('self._policy_greedy[current_state]',mode='eval').body,node)
            return self.generic_visit(node)
    method=CacheMaximum().visit(method)
    if replaced!=1:
        raise ValueError('Unexpected source greedy-policy maximum structure')
    module=ast.Module(body=[method],type_ignores=[])
    ast.fix_missing_locations(module)
    return compile(module,filename,'exec')


def _limit_action(self,previous_action):
    return _OPPOSITE.get(previous_action)


def _update_lists(self,Path,Actions,limit_t):
    self.B_list.clear()
    for i,anchor in enumerate(Path[:-1]):
        if anchor not in self._policy_anchors or i<=limit_t:
            continue
        all_a=list(self._policy_actions[anchor])
        if Actions[i] in all_a:
            all_a.remove(Actions[i])
        if i>0:
            reverse=_OPPOSITE.get(Actions[i-1])
            if reverse in all_a:
                all_a.remove(reverse)
            best=self._policy_best[anchor]
            a_list=[a for a in all_a if a in best]
            self._policy_random.shuffle(a_list)
            if a_list:
                self.B_list[anchor]=a_list
        elif all_a:
            self.B_list[anchor]=all_a


def _update_lists_suboptimal(self,Path,Actions,limit_t):
    self.P_list.clear()
    for i,anchor in enumerate(Path[:-1]):
        if anchor not in self._policy_anchors or i<=limit_t:
            continue
        all_a=list(self._policy_actions[anchor])
        if Actions[i] in all_a:
            all_a.remove(Actions[i])
        if i>0:
            reverse=_OPPOSITE.get(Actions[i-1])
            if reverse in all_a:
                all_a.remove(reverse)
        worse=self._policy_worse[anchor]
        a_list=[a for a in all_a if a in worse]
        if i>0:
            a_list.sort(key=self.Q[anchor].__getitem__,reverse=True)
        if a_list:
            self.P_list[anchor]=a_list


def install_candidate_cache(generator):
    """Cache only decisions depending on the fixed, source-trained Q table.

    The original generation driver and greedy control flow remain intact.
    Source-generated paths contain no repeated cells: the visited check stops
    before appending a duplicate, so enumerate reproduces Path.index anchors.
    All threshold comparisons, action ordering, and random calls are retained.
    Caches are local to each generator; no trained values cross trial boundaries.
    """
    original_init=generator.__init__
    def initialize(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        self._policy_random=generator.greedy_policy.__globals__['random']
        self._policy_actions={state:tuple(row) for state,row in self.Q.items()}
        self._policy_greedy={state:max(row,key=row.__getitem__) for state,row in self.Q.items() if row}
        self._policy_best={}
        self._policy_worse={}
        for state,row in self.Q.items():
            if not row:
                continue
            maximum=max(row.values())
            self._policy_best[state]=frozenset(a for a,value in row.items() if abs(maximum-value)<1e-3)
            self._policy_worse[state]=frozenset(a for a,value in row.items() if abs(maximum-value)>1e-3)
        self._policy_anchors=frozenset(state for state,row in self.Q.items()
            if len(row)>=3 or (state==self.s0 and len(row)>=2))
        # The released greedy rule may reuse its forced action at another
        # anchor. Cache all four transitions, including moves absent from that
        # state's legal Q row, to retain even those source branches.
        self._policy_transitions={state:{a:self.env.get_state_action_space(state,a) for a in range(4)}
                                  for state in self.Q}
    generator.__init__=initialize
    original=generator.greedy_policy
    namespace=dict(original.__globals__)
    filename=original.__code__.co_filename
    exec(_cached_greedy_code(filename,Path(filename).read_bytes()),namespace)
    generator.greedy_policy=namespace['greedy_policy']
    original_apply=generator._apply_action
    def apply_action(self,state,action):
        try:
            return self._policy_transitions[state][action]
        except KeyError:
            return original_apply(self,state,action)
    generator._apply_action=apply_action
    generator.limit_action=_limit_action
    generator.update_lists=_update_lists
    generator.update_lists_suboptimal=_update_lists_suboptimal
