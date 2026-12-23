"""One row per native measurement. Keep a bounded live sample across the whole run."""
from collections import defaultdict
from io import BytesIO
import hashlib
import json
import math
import os
import warnings
from pathlib import Path

TABLE = 'training_history.tsv'
SUMMARY = 'training_summary.json'
FIGURE = 'training.png'
FILES = {TABLE: ('Training history', 'text/tab-separated-values'),
         SUMMARY: ('Training summary', 'application/json'),
         FIGURE: ('Training and validation loss', 'image/png')}
COMMON = ('step', 'epoch', 'loss', 'learning_rate', 'split', 'aggregation', 'window_steps', 'lr_timing', 'phase')


def attempt_path(attempt):
    from .training_progress import _path
    return _path(attempt).with_suffix('.tsv')


class _Curve:
    """Keep original observations at a doubling stride, plus the latest point."""
    def __init__(self):
        self.points = []
        self.stride = 1
        self.count = 0

    def add(self, point):
        if self.count and (self.count - 1) % self.stride:
            self.points.pop()  # Replace the temporary endpoint.
        self.points.append(point)
        self.count += 1
        if len(self.points) > 120:
            self.points = self.points[::2]
            self.stride *= 2


class TrainingHistory:
    def __init__(self, root, attempt):
        self.path = attempt_path(attempt) if attempt else Path(root) / TABLE
        self.curves = defaultdict(_Curve)
        self.step_offset = 0
        self.completion = {}
        self.requested_iterations = None
        self.columns = ()
        self.digest = hashlib.sha256()
        self.size = 0

    def _append(self, data):
        # Each measured row survives a worker exit, including inside temporary stages.
        with self.path.open('ab' if self.size else 'wb') as stream:
            stream.write(data)
        self.digest.update(data)
        self.size += len(data)

    def checkpoint(self):
        return self.size, self.digest.hexdigest()

    def restore(self, attempt, pin):
        """Branch at exactly the saved byte boundary, even if the parent ran further."""
        if not pin or not pin[0]:
            return
        try:
            with attempt_path(attempt).open('rb') as stream:
                prefix = stream.read(pin[0])
        except OSError:
            prefix = b''
        if hashlib.sha256(prefix).hexdigest() != pin[1]:
            warnings.warn('Previous training records unavailable. Recording from the restored step onward.')
            return
        self._append(prefix)
        rows = BytesIO(prefix)
        self.columns = rows.readline().decode().rstrip().split('\t')
        for line in rows:
            self._remember({k: v if k in ('split', 'aggregation', 'lr_timing', 'phase') else float(v)
                            for k, v in zip(self.columns, line.decode().rstrip('\n').split('\t')) if v})

    def __call__(self, step, epoch, loss, learning_rate, *, window_steps=None, split='train',
                 aggregation='window_mean', lr_timing='after_scheduler', phase='', **metrics):
        row = dict(step=int(step), epoch=int(epoch), loss=loss, learning_rate=learning_rate,
                   split=split, aggregation=aggregation, window_steps=window_steps,
                   lr_timing=lr_timing, phase=phase, **metrics)
        if not self.columns:
            self.columns = tuple(row)
            self._append(('\t'.join(self.columns) + '\n').encode())
        self._append(('\t'.join('' if row.get(k) is None else str(row[k]) for k in self.columns) + '\n').encode())
        self._remember(row)

    def _remember(self, row):
        point = {}
        for key, value in row.items():
            if isinstance(value, str):
                if value:
                    point[key] = value
            elif value is not None and math.isfinite(value):
                point[key] = float(value)
        if self.step_offset:
            point['chart_step'] = self.step_offset + point['step']
        self.curves[row['split']].add(point)

    def live(self):
        # Sample train and validation independently so one cannot crowd out the other.
        points = (p for curve in self.curves.values() for p in curve.points)
        return sorted(points, key=lambda p: (p.get('chart_step', p['step']), p['split']))


def publish(root, observations):
    """Use the same table for plotting and for the downloadable summary."""
    if observations.get('optimizer_updates') == 0:
        raise ValueError('Training completed without a successful optimizer update.')
    import pandas as pd
    from .training_progress import current

    path = root / TABLE
    attempt = current()
    if attempt and attempt_path(attempt).exists():
        os.link(attempt_path(attempt), path)
    if not path.exists():
        path.write_text('\t'.join(COMMON) + '\n')
    data = pd.read_csv(path, sep='\t', float_precision='round_trip', dtype={'window_steps': 'Int64'})
    summary = {k: observations[k] for k in ('requested_iterations', 'completion_reason', 'executed_iterations', 'optimizer_updates',
               'amp_skipped_updates', 'classifier_optimizer_updates', 'classifier_amp_skipped_updates') if k in observations}
    summary['records'] = len(data)
    for split, rows in data.groupby('split', sort=False):
        last = rows.iloc[-1].dropna().to_dict()
        summary[split] = {k: v for k, v in last.items() if k != 'split' and (
            isinstance(v, str) or math.isfinite(v))}
    (root / SUMMARY).write_text(json.dumps(summary, allow_nan=False, indent=2) + '\n')
    if len(data):
        _plot(root, data, summary)
    return summary


def _plot(root, data, summary):
    from matplotlib.ticker import MaxNLocator
    from .models.scientific_figures import panels, save

    fig, (ax,) = panels(width=7)
    for (phase, split), rows in data.groupby([data.phase.fillna(''), 'split'], sort=False):
        for column, label in [('loss', 'Total' if split == 'train' else 'Validation'),
                              ('sr_loss', 'Signal reconstruction'), ('cca_loss', 'CCA'),
                              ('classification_loss', 'Classification')]:
            if column == 'classification_loss' and 'cca_loss' not in rows:
                continue  # Classification is the entire SCA objective.
            if column not in rows or not rows[column].notna().any():
                continue
            ax.plot(rows.step, rows[column], marker='o' if len(rows) < 20 else None, markersize=4,
                    label=(phase + ' · ' if phase else '') + label)
    title = 'Training loss'
    if 'optimizer_updates' in summary:
        title += f"  ·  {summary['optimizer_updates']:,}/{summary['executed_iterations']:,} updates applied"
    ax.set(title=title, xlabel='Completed training step', ylabel='Native loss')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False)
    save(fig, root, FIGURE)
