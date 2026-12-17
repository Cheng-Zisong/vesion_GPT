"""Directory layout shared by training, verification, plotting and reference replay."""
import csv
import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from itertools import count
from pathlib import Path

BASE = Path(__file__).resolve().parent
GROUPS = {
    'original': 'result_continuous_k5_70Mbit',
    'alt': 'result_continuous_alt_k5_70Mbit',
    'reference': 'result_continuous_replay_k5_70Mbit',
}


@dataclass(frozen=True)
class Experiment:
    root: Path

    @property
    def config(self):
        return self.root / 'config'

    @property
    def joint(self):
        return self.root / 'joint_P1_P2'

    @property
    def history(self):
        return self.joint / 'joint_history.csv'

    @property
    def final(self):
        return self.joint / 'incumbent'

    @property
    def analysis(self):
        return self.root / 'analysis'

    def p1(self, i):
        return self.root / 'P1' / f'iter_{int(i):02d}'

    def p2(self, i):
        return self.root / 'P2' / f'iter_{int(i):02d}'

    @classmethod
    def create(cls, group, imported_from=None):
        parent = BASE / GROUPS[group]
        parent.mkdir(exist_ok=True)
        now = datetime.now()
        stamp = now.strftime('%Y%m%d_%H%M%S')
        for suffix in count():
            root = parent / (stamp if not suffix else f'{stamp}_{suffix:02d}')
            try:
                root.mkdir()
                break
            except FileExistsError:
                continue
        exp = cls(root)
        for d in (exp.config, exp.joint, exp.analysis, root/'P1', root/'P2'):
            d.mkdir()
        route = 'original' if group == 'reference' else group
        for name in ('P1_effective.yaml', 'P2_effective.json'):
            shutil.copyfile(BASE/'config'/name, exp.config/name)
        shutil.copyfile(BASE/'data'/f'{route}.csv', exp.config/'initial_controls.csv')
        metadata = dict(created=now.isoformat(timespec='seconds'), route=route,
                        mode='replay' if group == 'reference' else 'train',
                        imported_from=imported_from)
        (exp.joint/'run_manifest.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
        return exp

    @classmethod
    def latest(cls, route):
        runs = (BASE/GROUPS[route]).glob('*/joint_P1_P2/joint_history.csv')
        history = max(runs, key=lambda f: f.stat().st_mtime_ns, default=None)
        if history is None:
            raise ValueError(f'No training history for {route}. Specify a run with --run-dir.')
        return cls(history.parents[1])

    def import_rounds(self, source):
        """Copy completed rounds from a flat run or the bundled zip without changing it."""
        with (source/'history.csv').open('r', encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError('No completed rounds to import')
        p2_files = {'U.npy', 'grids.csv', 'trial.npy', 'sqp.csv'}
        for i, row in enumerate(rows):
            if int(row['round']) != i:
                raise ValueError('Expected consecutive rounds starting at zero')
            old = source/f'{i:02d}'
            self.p2(i).mkdir()
            for name in p2_files:
                if (old/name).exists():
                    (self.p2(i)/name).write_bytes((old/name).read_bytes())
            if isinstance(source, Path):
                shutil.copytree(old, self.p1(i), ignore=shutil.ignore_patterns(*p2_files))
            else:
                # The compact reference only contains inputs used by the retained plans.
                if i == 0:
                    self.p1(0).mkdir()
                    (self.p1(0)/'input_trajectory.csv').write_bytes((old/'input_trajectory.csv').read_bytes())
                if (old/'checked'/'p1_plan_best.csv').exists():
                    checked = self.p1(i)/'checked'
                    checked.mkdir(parents=True)
                    for name in ('p1_plan_best.csv', 'p1_plan_best.npz'):
                        (checked/name).write_bytes((old/'checked'/name).read_bytes())
            plan_i = int(row['plan'].replace('\\','/').split('/')[0])
            plan = self.p1(plan_i)/'checked'
            if not (plan/'p1_plan_best.npz').is_file() or not (self.p2(i)/'U.npy').is_file():
                raise ValueError(f'Missing plan or controls in round {i}')
            row['plan'] = plan.relative_to(self.root).as_posix()
        with self.history.open('w', encoding='utf8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
