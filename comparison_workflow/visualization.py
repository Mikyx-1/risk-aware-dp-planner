"""Matplotlib overview of the comparison CSV; no experiment is rerun."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
import re
import textwrap


REQUIRED = {
    'configuration_id', 'K', 'map_rows', 'map_cols', 'horizon', 'method',
    'mean_physical_events', 'physical_success_pct', 'goal_completion_pct',
    'mean_planning_time_s',
}
NUMERIC = {
    'K', 'map_rows', 'map_cols', 'horizon', 'paper_table', 'requested_trials',
    'completed_trials', 'mean_physical_events', 'mean_source_events',
    'physical_success_pct', 'source_success_pct', 'goal_completion_pct',
    'mean_planning_time_s', 'mean_path_steps', 'layout_seed',
}
METHOD_ORDER = ('DP', 'MPRL', 'MDP', 'A*', 'RRT*', 'DQN')
COLORS = {
    'DP': '#008577', 'MPRL': '#D78908', 'MDP': '#8661B0',
    'A*': '#66788A', 'RRT*': '#C65154', 'DQN': '#287BBC',
}
MARKERS = ('o', 's', '^', 'D', 'v', 'P', 'X')


def _number(row, column):
    value = row.get(column, '')
    return float(value) if value else None


def _is_grid(row):
    return row.get('benchmark_suite') == 'grid' or row['configuration_id'].startswith('grid_')


def _layout_seed(row):
    """Keep each generated human layout separate, including older ID-only CSVs."""
    match = re.search(r'_l(\d+)$', row['configuration_id'])
    value = row.get('layout_seed') or (match[1] if match else '')
    if not value:
        raise ValueError('Grid results need layout_seed metadata or an _l<seed> configuration suffix')
    try:
        seed = float(value)
    except ValueError as error:
        raise ValueError('Grid layout_seed must be a nonnegative integer') from error
    if not math.isfinite(seed) or seed < 0 or not seed.is_integer():
        raise ValueError('Grid layout_seed must be a nonnegative integer')
    if match and int(match[1]) != int(seed):
        raise ValueError('Grid layout_seed differs from its configuration ID')
    return int(seed)


def load_results(path):
    """Read normal or whitespace-aligned CSV without changing the source file."""
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError('The CSV is empty')
        headers = [value.strip() for value in reader.fieldnames]
        if len(headers) != len(set(headers)):
            raise ValueError('Duplicate CSV column names after removing whitespace')
        missing = REQUIRED-set(headers)
        if missing:
            raise ValueError('Missing required columns: '+', '.join(sorted(missing))+
                             '. Use the configuration-aware CSV produced by compare.py.')
        rows, seen, configurations = [], set(), {}
        for line, source in enumerate(reader, 2):
            if None in source:
                raise ValueError(f'CSV row {line} has more values than its header')
            row = {key.strip(): (value or '').strip() for key, value in source.items()}
            if not any(row.values()):
                continue
            if not row['method'] or not row['configuration_id']:
                raise ValueError(f'CSV row {line} needs a method and configuration_id')
            identity = row['configuration_id'], row['method']
            if identity in seen:
                raise ValueError(f'Duplicate method/configuration: {identity}')
            seen.add(identity)
            for key in NUMERIC:
                if not row.get(key):
                    continue
                try:
                    number = float(row[key])
                except ValueError as error:
                    raise ValueError(f'Invalid number in {key}, CSV row {line}') from error
                if not math.isfinite(number) or number < 0:
                    raise ValueError(f'Invalid nonnegative finite value in {key}, CSV row {line}')
                if key.endswith('_pct') and number > 100:
                    raise ValueError(f'Percentage {key} must be between 0 and 100, CSV row {line}')
            for key in ('K', 'map_rows', 'map_cols', 'horizon'):
                number = _number(row, key)
                if number is None or number < 1 or not number.is_integer():
                    raise ValueError(f'{key} must be a positive integer, CSV row {line}')
            for key in ('requested_trials', 'completed_trials', 'layout_seed'):
                number = _number(row, key)
                if number is not None and not number.is_integer():
                    raise ValueError(f'{key} must be an integer, CSV row {line}')
            requested, completed = _number(row, 'requested_trials'), _number(row, 'completed_trials')
            if requested is not None and completed is not None and completed > requested:
                raise ValueError(f'Completed trials exceed requested trials, CSV row {line}')
            geometry = tuple(int(float(row[key])) for key in ('K', 'map_rows', 'map_cols', 'horizon'))
            geometry += (row.get('benchmark_suite', ''), row.get('human_layout', ''),
                         _layout_seed(row) if _is_grid(row) else None)
            previous = configurations.setdefault(row['configuration_id'], geometry)
            if previous != geometry:
                raise ValueError(f'Inconsistent configuration settings for {row["configuration_id"]}')
            rows.append(row)
    if not rows:
        raise ValueError('The CSV contains no result rows')
    return rows


def group_results(rows):
    """Keep map-size and human-count studies separate, including their layouts."""
    groups = defaultdict(list)
    for row in rows:
        name = row['configuration_id']
        if _is_grid(row):
            key = (2, int(float(row['map_rows'])), int(float(row['map_cols'])),
                   int(float(row['horizon'])), _layout_seed(row))
        elif row.get('paper_table') == '4' or name.startswith('table4_'):
            key = (0, 'maps')
        elif row.get('paper_table') == '5' or name.startswith('table5_'):
            key = (1, int(float(row['map_rows'])), int(float(row['map_cols'])),
                   int(float(row['horizon'])))
        else:
            key = (3, int(float(row['map_rows'])), int(float(row['map_cols'])))
        groups[key].append(row)
    output = []
    for key, values in sorted(groups.items()):
        by_id = {row['configuration_id']: row for row in values}
        if key[0] == 0:
            counts = sorted({int(float(row['K'])) for row in values})
            title = 'Map-size sweep  |  K='+', '.join(map(str, counts))+'  |  crossing human'
            xlabel = 'Map size (rows × columns)'
            names = sorted(by_id, key=lambda name: (
                int(float(by_id[name]['map_rows'])), int(float(by_id[name]['map_cols'])), name))
        elif key[0] == 1:
            title = f'Human-count sweep  |  {key[1]}×{key[2]} map  |  {key[3]}-move deadline'
            xlabel = 'Number of humans (K)'
            names = sorted(by_id, key=lambda name: (int(float(by_id[name]['K'])), name))
        elif key[0] == 2:
            title = (f'Human-count sweep  |  {key[1]}×{key[2]} map  |  '
                     f'{key[3]}-move deadline  |  layout seed {key[4]}')
            xlabel = 'Number of humans (K)'
            names = sorted(by_id, key=lambda name: (int(float(by_id[name]['K'])), name))
        else:
            title = f'Configuration comparison  |  {key[1]}×{key[2]} map'
            xlabel, names = 'Configuration', sorted(by_id)
        output.append((title, xlabel, names, values))
    return output


def _measured(row):
    availability = row.get('availability', '')
    return (availability in ('', 'available') and row.get('status') != 'unavailable'
            and _number(row, 'completed_trials') != 0)


def _notes(rows, scoring, time_scale):
    measured = [row for row in rows if _measured(row)]
    notes = []
    missing = Counter(row['method'] for row in rows if not _measured(row))
    if missing:
        notes.append('Unavailable / unmeasured: '+', '.join(
            f'{method} ({count} configurations)' for method, count in sorted(missing.items()))+'.')
    partial = any(row.get('study_status') == 'incomplete' or row.get('status') == 'incomplete'
                  or (_number(row, 'requested_trials') is not None
                      and _number(row, 'completed_trials') is not None
                      and _number(row, 'completed_trials') < _number(row, 'requested_trials'))
                  for row in measured)
    if partial:
        notes.append('INCOMPLETE RUN: curves include only the completed trials; sample sizes may differ.')
    if any(row.get('synthetic_smoke', '').lower() == 'true' for row in measured):
        notes.append('SYNTHETIC SMOKE: this figure is a wiring check, not paper-performance evidence.')
    if any(row.get('timing_mode') == 'parallel_diagnostic' for row in measured):
        notes.append('PARALLEL TIMING: planning times are diagnostic, with competing workers.')
    if any(row.get('timing_source', 'fresh') not in ('', 'fresh') for row in measured):
        notes.append('CACHED TIMING: some planning or shared-forecast costs are historical measurements.')
    if time_scale == 'log' and any(_number(row, 'mean_planning_time_s') == 0 for row in measured):
        notes.append('Zero planning times cannot appear on a log scale; use --time-scale linear to display them.')
    if any(row.get('timing_scope') == 'shared_forecast_allocation_plus_selection' for row in measured):
        notes.append('DP time includes shared-forecast allocation + route selection; other planners use their recorded planning timers.')
    if scoring == 'physical':
        notes.append('Physical scoring keeps human identity in vertex and head-on events. Contacts include failed-to-complete trials; inspect goal completion.')
    else:
        notes.append('Source scoring uses the original evaluator, including its human-index swap behavior. Goal completion is reported separately.')
    notes.append('Points are aggregate means / rates, without uncertainty intervals. Timings are local implementation measurements.')
    return notes


def build_figure(rows, scoring='physical', time_scale='log'):
    """Create four aligned performance panels per experiment family."""
    if scoring not in ('physical', 'source') or time_scale not in ('log', 'linear'):
        raise ValueError('Use physical/source scoring and log/linear planning time')
    try:
        import matplotlib
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        from matplotlib.ticker import MaxNLocator, PercentFormatter
    except ImportError as error:
        raise RuntimeError('Matplotlib is required. Install it with: python -m pip install matplotlib') from error
    if scoring == 'source' and any(
            'mean_source_events' not in row or 'source_success_pct' not in row for row in rows):
        raise ValueError('Source scoring requires mean_source_events and source_success_pct columns')
    groups = group_results(rows)
    methods = sorted({row['method'] for row in rows if _measured(row)},
                     key=lambda name: (METHOD_ORDER.index(name) if name in METHOD_ORDER else len(METHOD_ORDER), name))
    if not methods:
        raise ValueError('No measured methods to plot')
    colors = {method: COLORS.get(method, f'C{index % 10}') for index, method in enumerate(methods)}
    notes = _notes(rows, scoring, time_scale)
    footer = '\n'.join(textwrap.fill(note, width=180) for note in notes)
    footer_lines = len(footer.splitlines())
    height = 3.4*len(groups)+4.0+max(0, footer_lines-4)*.2
    style = {'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelsize': 10,
             'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.spines.top': False,
             'axes.spines.right': False, 'axes.edgecolor': '#CAD3DF',
             'axes.labelcolor': '#455469', 'xtick.color': '#455469',
             'ytick.color': '#455469', 'text.color': '#18283B'}
    with matplotlib.rc_context(style):
        figure = Figure(figsize=(20, height), facecolor='#F6F8FC')
        axes = figure.subplots(len(groups), 4, squeeze=False)
        bottom = max(.20, (footer_lines*.17+1.2)/height)
        figure.subplots_adjust(left=.055, right=.98, top=1-2.55/height,
                               bottom=bottom, wspace=.30, hspace=.85)
        figure.text(.055, 1-.40/height, 'Planner performance comparison',
                    fontsize=23, fontweight='bold', va='top')
        trials = sorted({int(float(row['completed_trials'])) for row in rows
                         if _measured(row) and row.get('completed_trials')})
        trial_label = (f'{trials[0]} paired trials per configuration' if len(trials) == 1
                       else 'Completed trial counts vary' if trials else 'Aggregate CSV results')
        figure.text(.055, 1-.93/height,
                    f'{scoring.capitalize()} collision scoring  ·  {trial_label}  ·  '+
                    f'{len({row["configuration_id"] for row in rows})} configurations',
                    fontsize=11, color='#617087', va='top')
        metrics = [
            (f'mean_{scoring}_events', 'Collision events', 'Mean events / trial', False),
            (f'{scoring}_success_pct', 'Collision-free goal success', 'Successful trials (%)', True),
            ('goal_completion_pct', 'Goal completion', 'Completed goals (%)', True),
            ('mean_planning_time_s', 'Planning time', 'Seconds (log scale)' if time_scale == 'log' else 'Seconds', False),
        ]
        for row_index, (title, xlabel, names, values) in enumerate(groups):
            samples = {row['configuration_id']: row for row in values}
            if xlabel == 'Number of humans (K)':
                xs = [int(float(samples[name]['K'])) for name in names]
                labels = [str(value) for value in xs]
            else:
                xs = list(range(len(names)))
                labels = ([f'{int(float(samples[name]["map_rows"]))}×{int(float(samples[name]["map_cols"]))}'
                           for name in names] if xlabel.startswith('Map size') else names)
            position = axes[row_index, 0].get_position()
            figure.text(.055, position.y1+.59/height, title,
                        fontsize=12, fontweight='bold', color='#33455F')
            for column, (field, heading, ylabel, percentage) in enumerate(metrics):
                axis = axes[row_index, column]
                axis.set_facecolor('white')
                axis.set_title(heading, loc='left', pad=14)
                axis.set_ylabel(ylabel)
                axis.set_xlabel(xlabel, labelpad=10)
                axis.set_xticks(xs, labels)
                axis.grid(axis='y', color='#E4EAF1', linewidth=.8)
                axis.set_axisbelow(True)
                lookup = {(row['configuration_id'], row['method']): row for row in values}
                for index, method in enumerate(methods):
                    ys = []
                    for name in names:
                        item = lookup.get((name, method))
                        number = _number(item, field) if item is not None and _measured(item) else None
                        if column == 3 and time_scale == 'log' and number == 0:
                            number = None
                        ys.append(number if number is not None else math.nan)
                    if not any(math.isfinite(value) for value in ys):
                        continue
                    highlight = method == 'DP'
                    axis.plot(xs, ys, color=colors[method], label=method,
                              marker=MARKERS[index % len(MARKERS)], markersize=7 if highlight else 5,
                              linewidth=3 if highlight else 1.8, alpha=1 if highlight else .84,
                              zorder=9 if highlight else 10 if method == 'MPRL' else 3,
                              markeredgecolor='white', markeredgewidth=.7)
                if percentage:
                    axis.set_ylim(-3, 104)
                    axis.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
                    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
                elif column == 3 and time_scale == 'log':
                    axis.set_yscale('log')
                    axis.grid(axis='y', which='minor', color='#EFF3F7', linewidth=.4)
                else:
                    axis.set_ylim(bottom=0)
                    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
                axis.margins(x=.13)
        handles = [Line2D([], [], color=colors[method], marker=MARKERS[index % len(MARKERS)],
                          linewidth=3 if method == 'DP' else 1.8,
                          label='DP (ours)' if method == 'DP' else method)
                   for index, method in enumerate(methods)]
        figure.legend(handles=handles, loc='upper left', bbox_to_anchor=(.05, 1-1.21/height),
                      ncol=min(6, len(handles)), frameon=False, fontsize=11,
                      handlelength=2.5, columnspacing=2)
        figure.text(.055, .035, footer, fontsize=8.5, color='#617087',
                    va='bottom', linespacing=1.65)
    return figure


def _heatmap_families(rows):
    families = defaultdict(list)
    for row in rows:
        name = row['configuration_id']
        if _is_grid(row):
            key = (0, _layout_seed(row), 'Generated grid')
        elif row.get('paper_table') == '4' or name.startswith('table4_'):
            key = (1, -1, 'Paper Table 4 · crossing human')
        elif row.get('paper_table') == '5' or name.startswith('table5_'):
            key = (2, -1, 'Paper Table 5 · manuscript human order')
        else:
            key = (3, -1, row.get('human_layout') or 'Other configurations')
        families[key].append(row)
    return sorted(families.items())


def _cell_label(value, metric):
    if metric in ('success', 'completion'):
        return f'{value:.0f}%' if value.is_integer() else f'{value:.1f}%'
    if metric != 'time':
        return f'{value:.3g}'
    if value == 0:
        return '0 s'
    if value < .001:
        return f'{value*1e6:.2g} µs'
    return f'{value*1000:.2g} ms' if value < 1 else f'{value:.2g} s'


def build_heatmap(rows, metric='success', scoring='physical', time_scale='log'):
    """Compare maps × K with one panel per method and separate layout rows.

    A single normalization and colorbar serve every panel. Missing method/cell
    measurements remain masked; repeated layout seeds are never averaged.
    """
    if metric not in ('success', 'events', 'completion', 'time'):
        raise ValueError('Heatmap metric must be success, events, completion or time')
    if scoring not in ('physical', 'source') or time_scale not in ('log', 'linear'):
        raise ValueError('Use physical/source scoring and log/linear planning time')
    try:
        import matplotlib
        import numpy as np
        from matplotlib.colors import LogNorm, Normalize
        from matplotlib.figure import Figure
        from matplotlib.cm import ScalarMappable
        from matplotlib.ticker import PercentFormatter
    except ImportError as error:
        raise RuntimeError('Matplotlib is required. Install it with: python -m pip install matplotlib') from error
    field, heading, unit = {
        'success': (f'{scoring}_success_pct', 'Collision-free goal success', 'Successful trials (%)'),
        'events': (f'mean_{scoring}_events', 'Collision events', 'Mean events / trial'),
        'completion': ('goal_completion_pct', 'Goal completion', 'Completed goals (%)'),
        'time': ('mean_planning_time_s', 'Planning time', 'Seconds'),
    }[metric]
    if any(field not in row for row in rows):
        raise ValueError(f'Heatmap requires the {field} column')
    measured = [_number(row, field) for row in rows if _measured(row)]
    measured = [value for value in measured if value is not None]
    if not measured:
        raise ValueError('No measured values for the requested heatmap metric')
    log_time = metric == 'time' and time_scale == 'log'
    if log_time:
        positives = [value for value in measured if value > 0]
        low, high = (min(positives), max(positives)) if positives else (.001, 1.)
        if low == high:
            low, high = low/math.sqrt(10), high*math.sqrt(10)
        norm = LogNorm(low, high)
        unit += ' (log scale)'
    else:
        norm = Normalize(0, 100 if metric in ('success', 'completion') else max(measured) or 1)
    cmap = matplotlib.colormaps[
        'YlGnBu' if metric in ('success', 'completion') else 'YlOrRd'].with_extremes(bad='#E2E8F0')
    methods = sorted({row['method'] for row in rows},
                     key=lambda name: (METHOD_ORDER.index(name) if name in METHOD_ORDER else len(METHOD_ORDER), name))
    families = _heatmap_families(rows)
    notes = _notes(rows, scoring, time_scale)
    notes.insert(0, 'One row per human layout; no averaging across layout seeds. Gray / — means no measured value.')
    footer = '\n'.join(textwrap.fill(note, width=175) for note in notes)
    height = 3.2*len(families)+3.9+max(0, len(footer.splitlines())-4)*.17
    width = max(9, 3.2*len(methods)+1.9)
    with matplotlib.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9,
                                'axes.labelcolor': '#455469', 'text.color': '#18283B'}):
        figure = Figure(figsize=(width, height), facecolor='#F6F8FC')
        axes = figure.subplots(len(families), len(methods), squeeze=False)
        bottom, top = max(.20, (len(footer.splitlines())*.17+.9)/height), 1-2.0/height
        figure.subplots_adjust(left=.065, right=.90, top=top, bottom=bottom,
                               wspace=.19, hspace=.75)
        figure.text(.065, 1-.38/height, heading+' · map × human-count heatmaps',
                    fontsize=21, fontweight='bold', va='top')
        direction = 'Higher is better' if metric in ('success', 'completion') else 'Lower is better'
        trials = sorted({int(float(row['completed_trials'])) for row in rows
                         if _measured(row) and row.get('completed_trials')})
        trial_label = (f'{trials[0]} trials per configuration' if len(trials) == 1
                       else 'Completed trial counts vary' if trials else 'Aggregate CSV results')
        figure.text(.065, 1-.91/height,
                    f'{scoring.capitalize()} scoring · {direction} · {trial_label} · Shared color scale across all panels',
                    fontsize=10, color='#617087', va='top')
        for family_index, (key, values) in enumerate(families):
            layouts = sorted({(int(float(row['map_rows'])), int(float(row['map_cols']))) for row in values})
            humans = sorted({int(float(row['K'])) for row in values})
            lookup = {}
            for row in values:
                cell = (int(float(row['map_rows'])), int(float(row['map_cols'])),
                        int(float(row['K'])), row['method'])
                if cell in lookup:
                    raise ValueError('Multiple configurations map to the same heatmap cell; split the CSV by deadline/layout')
                lookup[cell] = row
            label = key[2]+(f' · layout seed {key[1]}' if key[0] == 0 else '')
            position = axes[family_index, 0].get_position()
            figure.text(.065, position.y1+.48/height, label,
                        fontsize=11, fontweight='bold', color='#33455F')
            for column, method in enumerate(methods):
                axis = axes[family_index, column]
                data = np.full((len(layouts), len(humans)), np.nan)
                raw = {}
                for iy, (map_rows, map_cols) in enumerate(layouts):
                    for ix, k in enumerate(humans):
                        item = lookup.get((map_rows, map_cols, k, method))
                        value = _number(item, field) if item is not None and _measured(item) else None
                        if value is not None:
                            raw[iy, ix] = value
                            if not log_time or value > 0:
                                data[iy, ix] = value
                axis.imshow(np.ma.masked_invalid(data), cmap=cmap, norm=norm, aspect='auto')
                axis.set_title('DP (ours)' if method == 'DP' else method, loc='left',
                               fontweight='bold', fontsize=11, pad=10)
                axis.set_xticks(range(len(humans)), [str(k) for k in humans])
                axis.set_yticks(range(len(layouts)), [f'{h}×{w}' for h, w in layouts])
                axis.set_xlabel('Number of humans (K)')
                if column == 0:
                    axis.set_ylabel('Map size (rows × columns)')
                axis.set_xticks(np.arange(-.5, len(humans), 1), minor=True)
                axis.set_yticks(np.arange(-.5, len(layouts), 1), minor=True)
                axis.grid(which='minor', color='white', linewidth=1.5)
                axis.tick_params(which='both', length=0)
                for spine in axis.spines.values():
                    spine.set_visible(False)
                for iy in range(len(layouts)):
                    for ix in range(len(humans)):
                        value = raw.get((iy, ix))
                        ink = '#617087'
                        if value is not None and (not log_time or value > 0):
                            red, green, blue, _ = cmap(norm(value))
                            ink = 'white' if .2126*red+.7152*green+.0722*blue < .48 else '#18283B'
                        axis.text(ix, iy, '—' if value is None else _cell_label(value, metric),
                                  ha='center', va='center', fontsize=9, color=ink)
        color_axis = figure.add_axes([.925, bottom, .014, top-bottom])
        bar = figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=color_axis)
        bar.set_label(unit, labelpad=11)
        if metric in ('success', 'completion'):
            bar.ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        figure.text(.065, .035, footer, fontsize=8.1, color='#617087', va='bottom', linespacing=1.6)
    return figure


def _comparison_panels(rows):
    """Keep every map, deadline and human layout distinct in compact rows."""
    families = []
    for key, values in _heatmap_families(rows):
        layouts = defaultdict(list)
        for row in values:
            layouts[row.get('human_layout', '')].append(row)
        for layout, layout_rows in sorted(layouts.items()):
            groups = defaultdict(list)
            for row in layout_rows:
                geometry = tuple(int(float(row[field])) for field in ('map_rows', 'map_cols', 'horizon'))
                groups[geometry].append(row)
            panels = []
            for (height, width, horizon), items in sorted(groups.items()):
                configurations = {}
                for row in items:
                    k = int(float(row['K']))
                    previous = configurations.setdefault(k, row['configuration_id'])
                    if previous != row['configuration_id']:
                        raise ValueError('Multiple configurations at the same map/K; split the CSV by experiment')
                names = [name for k, name in sorted(configurations.items())]
                panels.append((f'{height}×{width} map', horizon, names, items))
            label = key[2]+(f' · layout seed {key[1]}' if key[0] == 0 else '')
            if len(layouts) > 1:
                label += ' · '+(layout or 'unspecified human layout')
            families.append((label, panels))
    return families


def _check_pair(ours, baseline):
    """A gap is meaningful only for matching trial counts and execution seeds."""
    for field in ('completed_trials', 'first_seed', 'last_seed', 'execution_seed'):
        left, right = ours.get(field, ''), baseline.get(field, '')
        if not left and not right:
            continue
        if not left or not right or float(left) != float(right):
            raise ValueError(f'Cannot compare DP with {baseline["method"]}: '
                             f'{field} differs for {ours["configuration_id"]}')


def _build_comparison_view(rows, metric, scoring, time_scale, gap, *, _figure=None, _compact=False):
    if metric not in ('success', 'events', 'completion', 'time'):
        raise ValueError('Comparison metric must be success, events, completion or time')
    if scoring not in ('physical', 'source') or time_scale not in ('log', 'linear'):
        raise ValueError('Use physical/source scoring and log/linear planning time')
    try:
        import matplotlib
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        from matplotlib.ticker import MaxNLocator, PercentFormatter
    except ImportError as error:
        raise RuntimeError('Matplotlib is required. Install it with: python -m pip install matplotlib') from error
    field, heading, unit = {
        'success': (f'{scoring}_success_pct', 'Collision-free goal success', 'Successful trials (%)'),
        'events': (f'mean_{scoring}_events', 'Collision events', 'Mean events / trial'),
        'completion': ('goal_completion_pct', 'Goal completion', 'Completed goals (%)'),
        'time': ('mean_planning_time_s', 'Planning time', 'Seconds'),
    }[metric]
    if any(field not in row for row in rows):
        raise ValueError(f'Comparison requires the {field} column')
    methods = sorted({row['method'] for row in rows
                      if _measured(row) and _number(row, field) is not None},
                     key=lambda name: (METHOD_ORDER.index(name) if name in METHOD_ORDER else len(METHOD_ORDER), name))
    if not methods:
        raise ValueError('No measured values for the requested comparison metric')
    if gap and 'DP' not in methods:
        raise ValueError('The gap view requires measured DP results')
    methods = [method for method in methods if not gap or method != 'DP']
    if not methods:
        raise ValueError('The gap view requires at least one measured baseline method')
    colors = {method: COLORS.get(method, f'C{index % 10}') for index, method in enumerate(methods)}
    markers = {method: MARKERS[(METHOD_ORDER.index(method) if method in METHOD_ORDER else index) % len(MARKERS)]
               for index, method in enumerate(methods)}
    families = _comparison_panels(rows)
    columns = min(3, max(len(panels) for label, panels in families))
    panel_rows = sum(math.ceil(len(panels)/columns) for label, panels in families)
    log_time = metric == 'time' and time_scale == 'log' and not gap
    notes = _notes(rows, scoring, time_scale if log_time else 'linear')
    if metric != 'time':
        notes = [note for note in notes if not any(word in note for word in
                 ('PARALLEL TIMING', 'CACHED TIMING', 'DP time includes'))]
        notes = [note.replace(' Timings are local implementation measurements.', '') for note in notes]
    if gap:
        formula = ('DP − baseline' if metric in ('success', 'completion') else 'Baseline − DP')
        unit = ('Success gap (percentage points)' if metric == 'success' else
                'Completion gap (percentage points)' if metric == 'completion' else
                'Events saved / trial' if metric == 'events' else 'Time saved (seconds)')
        notes.insert(0, f'{formula}; above zero favors DP, below zero favors the baseline. '
                     'Gaps describe these trials; they do not establish statistical significance.')
    notes.insert(0, 'Each panel uses the same vertical scale. Human layouts and deadlines remain separate; missing measurements leave gaps.')
    footer = '\n'.join(textwrap.fill(note, width=145 if columns == 3 else 93 if columns == 2 else 76)
                       for note in notes)
    footer_height = len(footer.splitlines())*.17+.45
    height = 3.1*panel_rows+.9 if _compact else 3.55*panel_rows+2.2+footer_height
    width = 6.0*columns+1
    style = {'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 13,
             'axes.titleweight': 'bold', 'axes.spines.top': False,
             'axes.spines.right': False, 'axes.edgecolor': '#CAD3DF',
             'axes.labelcolor': '#455469', 'xtick.color': '#455469',
             'ytick.color': '#455469', 'text.color': '#18283B'}
    with matplotlib.rc_context(style):
        figure = _figure if _figure is not None else Figure(figsize=(width, height), facecolor='#F6F8FC')
        axes = figure.subplots(panel_rows, columns, squeeze=False, sharey=True)
        figure.subplots_adjust(left=.075 if columns > 1 else .15, right=.98,
                               top=1-(.9 if _compact else 2.05)/height,
                               bottom=.55/height if _compact else footer_height/height+.05,
                               wspace=.18, hspace=.80)
        title = heading+(' · DP advantage over each baseline' if gap else ' · methods compared directly')
        if not _compact:
            figure.text(.06, 1-.32/height, title, fontsize=21 if columns > 1 else 16,
                        fontweight='bold', va='top')
        counts = sorted({int(float(row['completed_trials'])) for row in rows
                         if _measured(row) and row.get('completed_trials')})
        trials = (f'{counts[0]} paired trials per configuration' if len(counts) == 1
                  else 'Completed trial counts vary' if counts else 'Aggregate CSV results')
        direction = ('Above zero favors DP · below zero favors the baseline' if gap else
                     'Higher is better' if metric in ('success', 'completion') else 'Lower is better')
        if _compact:
            row_title = ('Success gap (DP − baseline)' if gap else heading)+'  ·  '+direction
            figure.text(.06, 1-.07/height, row_title, fontsize=15 if columns > 1 else 10,
                        fontweight='bold', va='top')
        else:
            figure.text(.06, 1-.83/height,
                        f'{scoring.capitalize()} scoring · {trials} · {direction}',
                        fontsize=10 if columns > 1 else 8.5, color='#617087', va='top')
        handles = [Line2D([], [], color=colors[method], marker=markers[method],
                          linewidth=3.3 if method == 'DP' else 2,
                          label='DP (ours)' if method == 'DP' else method)
                   for index, method in enumerate(methods)]
        if not _compact:
            figure.legend(handles=handles, loc='upper left', bbox_to_anchor=(.055, 1-1.10/height),
                          ncol=min(5 if columns > 1 else 3, len(handles)), frameon=False,
                          fontsize=11, handlelength=2.5, columnspacing=1.7)
        plotted, values_on_axes, row_offset = 0, [], 0
        for label, panels in families:
            for chunk in range(math.ceil(len(panels)/columns)):
                plot_row = row_offset+chunk
                first_axis = axes[plot_row, 0]
                figure.text(first_axis.get_position().x0, first_axis.get_position().y1+.47/height,
                            label, fontsize=10, fontweight='bold', color='#617087')
                for column in range(columns):
                    axis = axes[plot_row, column]
                    panel_index = chunk*columns+column
                    if panel_index >= len(panels):
                        figure.delaxes(axis)
                        continue
                    map_title, horizon, names, items = panels[panel_index]
                    axis.set_facecolor('white')
                    axis.set_title(map_title+f'  ·  {horizon}-move deadline', loc='left', pad=13)
                    lookup = {(item['configuration_id'], item['method']): item for item in items}
                    samples = {item['configuration_id']: item for item in items}
                    xs = [int(float(samples[name]['K'])) for name in names]
                    axis.set_xticks(xs)
                    axis.set_xlabel('Number of humans (K)', labelpad=10)
                    if column == 0:
                        axis.set_ylabel(unit+(' (log scale)' if log_time else ''), labelpad=9)
                    axis.grid(axis='y', color='#E4EAF1', linewidth=.8)
                    axis.set_axisbelow(True)
                    if gap:
                        axis.axhline(0, color='#52657C', linestyle='--', linewidth=1.2, zorder=2)
                    for index, method in enumerate(methods):
                        ys = []
                        for name in names:
                            item = lookup.get((name, method))
                            value = _number(item, field) if item is not None and _measured(item) else None
                            if gap and value is not None:
                                ours = lookup.get((name, 'DP'))
                                our_value = _number(ours, field) if ours is not None and _measured(ours) else None
                                if our_value is None:
                                    value = None
                                else:
                                    _check_pair(ours, item)
                                    value = (our_value-value if metric in ('success', 'completion')
                                             else value-our_value)
                            if log_time and value == 0:
                                value = None
                            ys.append(value if value is not None else math.nan)
                        finite = [value for value in ys if math.isfinite(value)]
                        if not finite:
                            continue
                        values_on_axes.extend(finite)
                        plotted += 1
                        highlight = method == 'DP'
                        axis.plot(xs, ys, label=method, color=colors[method],
                                  marker=markers[method],
                                  markersize=8 if highlight else 6, linewidth=3.3 if highlight else 2,
                                  markeredgecolor='white', markeredgewidth=.7,
                                  zorder=9 if highlight else 10 if method == 'MPRL' else 3,
                                  alpha=1 if highlight else .87)
                    axis.margins(x=.08)
            row_offset += math.ceil(len(panels)/columns)
        if not plotted:
            raise ValueError('No matching measured DP/baseline values to compare' if gap
                             else 'No measured values to plot (use --time-scale linear for zero times)')
        for axis in figure.axes:
            if gap:
                low, high = min(0, min(values_on_axes)), max(0, max(values_on_axes))
                padding = (high-low or 1)*.12
                axis.set_ylim(low-padding, high+padding)
                axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
            elif metric in ('success', 'completion'):
                axis.set_ylim(-3, 104)
                axis.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
                axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
            elif log_time:
                axis.set_yscale('log')
                low, high = min(values_on_axes), max(values_on_axes)
                axis.set_ylim(low/1.3, high*1.3)
                axis.grid(axis='y', which='minor', color='#EFF3F7', linewidth=.4)
            else:
                axis.set_ylim(0, (max(values_on_axes) or 1)*1.12)
                axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
        if not _compact:
            figure.text(.06, .035, footer, fontsize=8.2, color='#617087',
                        va='bottom', linespacing=1.5)
    return figure


def build_comparison(rows, metric='success', scoring='physical', time_scale='log'):
    """Put methods on shared axes, with up to three map panels side by side."""
    return _build_comparison_view(rows, metric, scoring, time_scale, gap=False)


def build_gap(rows, metric='success', scoring='physical', time_scale='log'):
    """Plot signed DP advantages; positive values favor DP for every metric."""
    return _build_comparison_view(rows, metric, scoring, time_scale, gap=True)


def build_dashboard(rows, scoring='physical', time_scale='log'):
    """Merge success, DP success gaps, events and timing in one vector figure."""
    try:
        import matplotlib
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
    except ImportError as error:
        raise RuntimeError('Matplotlib is required. Install it with: python -m pip install matplotlib') from error
    families = _comparison_panels(rows)
    if not families:
        raise ValueError('No results to plot')
    columns = min(3, max(len(panels) for label, panels in families))
    panel_rows = sum(math.ceil(len(panels)/columns) for label, panels in families)
    section_height = 3.1*panel_rows+.9
    methods = sorted({row['method'] for row in rows if _measured(row)},
                     key=lambda name: (METHOD_ORDER.index(name) if name in METHOD_ORDER else len(METHOD_ORDER), name))
    notes = _notes(rows, scoring, time_scale)
    notes.insert(0, 'The gap row shows DP minus each baseline in percentage points; above zero favors DP. '
                 'These are descriptive gaps without significance estimates.')
    notes.insert(0, 'Columns compare map sizes; each metric shares its vertical scale across maps. '
                 'Human layouts and deadlines remain separate; missing values leave gaps.')
    footer = '\n'.join(textwrap.fill(note, width=145 if columns == 3 else 93 if columns == 2 else 76)
                       for note in notes)
    footer_height = len(footer.splitlines())*.17+.45
    header_height = 1.55 if columns > 1 else 1.8
    height = header_height+4*section_height+footer_height
    with matplotlib.rc_context({'font.family': 'DejaVu Sans', 'text.color': '#18283B'}):
        figure = Figure(figsize=(6*columns+1, height), facecolor='#F6F8FC')
        figure.subplots_adjust(left=0, right=1, top=1, bottom=0, hspace=0)
        grid = figure.add_gridspec(6, 1, height_ratios=[header_height]+[section_height]*4+[footer_height])
        figure.text(.06, 1-.30/height, 'Planner performance comparison',
                    fontsize=24 if columns > 1 else 18, fontweight='bold', va='top')
        counts = sorted({int(float(row['completed_trials'])) for row in rows
                         if _measured(row) and row.get('completed_trials')})
        trials = (f'{counts[0]} paired trials per configuration' if len(counts) == 1
                  else 'Completed trial counts vary' if counts else 'Aggregate CSV results')
        figure.text(.06, 1-.80/height,
                    f'{scoring.capitalize()} scoring · {trials} · '+
                    f'{len({row["configuration_id"] for row in rows})} configurations',
                    fontsize=11 if columns > 1 else 9, color='#617087', va='top')
        handles = [Line2D([], [], color=COLORS.get(method, f'C{index % 10}'),
                          marker=MARKERS[(METHOD_ORDER.index(method) if method in METHOD_ORDER else index) % len(MARKERS)],
                          linewidth=3.3 if method == 'DP' else 2,
                          label='DP (ours)' if method == 'DP' else method)
                   for index, method in enumerate(methods)]
        figure.legend(handles=handles, loc='upper left', bbox_to_anchor=(.055, 1-1.04/height),
                      ncol=min(5 if columns > 1 else 3, len(handles)), frameon=False,
                      fontsize=11, handlelength=2.5, columnspacing=1.7)
        for index, (metric, gap) in enumerate((('success', False), ('success', True),
                                                ('events', False), ('time', False)), 1):
            section = figure.add_subfigure(grid[index, 0], facecolor='#F6F8FC')
            _build_comparison_view(rows, metric, scoring, time_scale, gap,
                                   _figure=section, _compact=True)
        figure.text(.06, .17/height, footer, fontsize=8.2, color='#617087',
                    va='bottom', linespacing=1.5)
    return figure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, help='CSV produced by compare.py')
    parser.add_argument('--output', '-o', type=Path, help='Figure path: PNG (default), SVG or PDF')
    parser.add_argument('--scoring', choices=('physical', 'source'), default='physical')
    parser.add_argument('--view', choices=('curves', 'heatmap', 'comparison', 'gap', 'dashboard'),
                        default='dashboard', help='Figure layout (default: dashboard, all comparisons in one figure)')
    parser.add_argument('--metric', choices=('success', 'events', 'completion', 'time'),
                        default='success', help='Metric for comparison, gap or heatmap views (default: success)')
    parser.add_argument('--time-scale', choices=('log', 'linear'), default='log')
    parser.add_argument('--dpi', type=int, default=180, help='PNG resolution (default: 180 dpi)')
    args = parser.parse_args(argv)
    suffix = ('_comparison' if args.view == 'curves' else '_dashboard' if args.view == 'dashboard'
              else '_'+args.view+'_'+args.metric)
    output = args.output or args.csv.with_name(args.csv.stem+suffix+'.png')
    if output.suffix.lower() not in ('.png', '.svg', '.pdf'):
        parser.error('--output must end in .png, .svg or .pdf')
    if args.dpi < 1:
        parser.error('--dpi must be positive')
    try:
        rows = load_results(args.csv)
        if args.view == 'curves':
            figure = build_figure(rows, args.scoring, args.time_scale)
        elif args.view == 'dashboard':
            figure = build_dashboard(rows, args.scoring, args.time_scale)
        else:
            builder = {'heatmap': build_heatmap, 'comparison': build_comparison, 'gap': build_gap}[args.view]
            figure = builder(rows, args.metric, args.scoring, args.time_scale)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=args.dpi, facecolor=figure.get_facecolor())
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f'Visualization failed: {error}\n')
    print(f'Figure: {output.resolve()}')
    return 0
