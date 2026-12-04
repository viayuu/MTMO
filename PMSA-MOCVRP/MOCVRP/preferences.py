import numpy as np


TASKS = {'D': (0,), 'M': (1,), 'V': (2,),
         'DM': (0, 1), 'DV': (0, 2), 'MV': (1, 2), 'DMV': (0, 1, 2)}

# One-, two- and three-objective tasks each get one third of the coverage slots.
COVERAGE = ('D', 'DM', 'DMV', 'M', 'DV', 'DMV', 'V', 'MV', 'DMV')
# The two end intervals deliberately get more draws per unit length.
EDGE_BINS = ((0.08, 0.29), (0, 0.08), (0.50, 0.71),
             (0.92, 1), (0.29, 0.50), (0.71, 0.92))


def open_uniform(low, high):
    return np.random.uniform(max(low, 1e-6), min(high, 1 - 1e-6))


class PreferenceSampler:
    def __init__(self):
        self.draws = 0
        self.cover_index = 0
        self.task_index = dict.fromkeys(TASKS, 0)
        self.gaps = dict.fromkeys(TASKS, 0.)
        self.switches = {}

    def sample(self, k):
        """Choose k preferences for the same graph batch. Pure endpoints occur at most once."""
        if k < 1:
            raise ValueError('k must be positive')
        picked_endpoints = set()
        result = []
        for _ in range(k):
            extra = self.draws % 2 == 1
            self.draws += 1
            if extra:
                names = [name for name in TASKS if name not in picked_endpoints]
                base = np.array([COVERAGE.count(name) for name in names])
                weights = base * [self.gaps[name] for name in names]
                if not weights.any():
                    weights = base
                name = str(np.random.choice(names, p=weights / weights.sum()))
            else:
                while True:
                    name = COVERAGE[self.cover_index % len(COVERAGE)]
                    self.cover_index += 1
                    if name not in picked_endpoints:
                        break
            if len(TASKS[name]) == 1:
                picked_endpoints.add(name)
            result.append((name, self._preference(name, extra)))
        return result

    def _preference(self, name, extra):
        axes = list(TASKS[name])
        pref = np.zeros(3, dtype=np.float32)
        if len(axes) == 1:
            pref[axes[0]] = 1
            return pref

        regions = self.switches.get(name)
        if extra and regions and np.random.random() < 0.5:
            counts = np.array([row[3] for row in regions])
            direction, lo, hi, _ = regions[np.random.choice(len(regions), p=counts / counts.sum())]
            wv = open_uniform(lo, hi)
            pref[:] = ((1 - wv) * direction, (1 - wv) * (1 - direction), wv)
            return pref

        i = self.task_index[name]
        self.task_index[name] += 1
        if len(axes) == 2:
            w = open_uniform(*EDGE_BINS[i % len(EDGE_BINS)])
            pref[axes] = (w, 1 - w)
        elif i % 4 in (0, 2):
            pref[:] = np.random.dirichlet((1, 1, 1))
        else:
            # Rotate the highlighted vertex/edge. All weights on the open face are positive.
            axis = (i // 4) % 3
            eps = open_uniform(0, 0.08)
            pref[axis] = eps if i % 4 == 1 else 1 - eps
            ratio = open_uniform(0.08, 0.92)
            pref[[(axis + 1) % 3, (axis + 2) % 3]] = (1 - pref[axis]) * np.array((ratio, 1 - ratio))
        return pref

    def update(self, gaps, candidates, scales):
        """Update extra slots using held-out validation costs [instances, candidate routes, 3]."""
        self.gaps = {name: float(np.clip(gaps[name], 0, 1)) for name in TASKS}
        costs = np.asarray(candidates) / np.asarray(scales)
        vehicles = costs[:, :, 2]
        batch = np.arange(len(costs))
        grid = np.linspace(0, 1, 17)
        self.switches = {}
        # Sweep the vehicle weight. At each of the indicated D:M ratios, locate
        # intervals where the best validation candidate actually changes fleet size.
        for name, directions in (('DV', [1.]), ('MV', [0.]), ('DMV', [.1, .3, .5, .7, .9])):
            regions = []
            for direction in directions:
                geom = direction * costs[:, :, 0] + (1 - direction) * costs[:, :, 1]
                previous = vehicles[batch, geom.argmin(axis=1)]
                for lo, hi in zip(grid[:-1], grid[1:]):
                    best = ((1 - hi) * geom + hi * vehicles).argmin(axis=1)
                    current = vehicles[batch, best]
                    changed = int(np.count_nonzero(current != previous))
                    if changed:
                        regions.append([direction, float(lo), float(hi), changed])
                    previous = current
            self.switches[name] = regions

    def state_dict(self):
        return dict(draws=self.draws, cover_index=self.cover_index, task_index=self.task_index.copy(),
                    gaps=self.gaps.copy(), switches=self.switches.copy())

    def load_state_dict(self, state):
        self.draws = state['draws']
        self.cover_index = state['cover_index']
        self.task_index = state['task_index'].copy()
        self.gaps = state['gaps'].copy()
        self.switches = state['switches'].copy()
