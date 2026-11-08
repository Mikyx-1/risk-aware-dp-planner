"""Opt-in reporting of a documented released-MPRL generation failure.

The author generator may reuse an action at another anchor and enter a state
absent from its sparse Q table. We record that failed attempt without adding
Q values, repairing a route, changing training, or swallowing unrelated errors.
"""
import numbers
import time


def install_missing_q_guard(namespace, problem, context):
    generator = namespace['MultiPathGenerator']
    generate = generator.generate_paths
    select = namespace['safer_path']
    codes = {getattr(generator, name).__code__
             for name in ('greedy_policy', 'sub_greedy_policy')}

    def guarded_generate(self, *args, **kwargs):
        try:
            return generate(self, *args, **kwargs)
        except KeyError as error:
            state = error.args[0] if len(error.args) == 1 else None
            trace = error.__traceback__
            while trace.tb_next is not None:
                trace = trace.tb_next
            frame = trace.tb_frame
            documented = (isinstance(state, tuple) and len(state) == 2
                and all(isinstance(v, numbers.Integral) and not isinstance(v, bool) for v in state)
                and state not in self.Q and frame.f_code in codes
                and frame.f_locals.get('self') is self
                and frame.f_locals.get('current_state') == state)
            if not documented:
                raise
            x, y = state
            height, width = problem.shape
            kind = ('out_of_bounds' if not (0 <= x < width and 0 <= y < height)
                    else 'obstacle' if state in problem.obstacles else 'unvisited_traversable')
            context['mprl_planning_failure'] = {
                'stage': 'candidate_generation', 'exception': 'KeyError',
                'reason': 'missing_q_state', 'state': [int(x), int(y)],
                'state_kind': kind, 'message': str(error)}
            context['mprl_failure_clock'] = (time.time(), time.process_time())
            return {}

    def select_or_failure(path_set, risk_map):
        if context.get('mprl_planning_failure') and not path_set:
            # The driver must still generate the common human forecast/future.
            # A stationary placeholder lets its literal evaluator run; the
            # engine explicitly records the method outcome as no_path.
            return [problem.start]
        return select(path_set, risk_map)

    generator.generate_paths = guarded_generate
    namespace['safer_path'] = select_or_failure
