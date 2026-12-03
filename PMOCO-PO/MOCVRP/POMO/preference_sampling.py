import numpy as np


def _weighted_sum_switches(points):
    """Distance weights at which the cheapest candidate on this graph changes."""
    # Sort by increasing D, breaking equal D by increasing M. Only points with
    # a new minimum M can belong to the lower convex hull.
    points = points[np.lexsort((points[:, 1], points[:, 0]))]
    hull = []
    best_m = np.inf
    for d, m in points:
        if m >= best_m:
            continue
        best_m = m
        while len(hull) >= 2:
            (da, ma), (db, mb) = hull[-2:]
            if (db - da) * (m - mb) > (mb - ma) * (d - db):
                break
            hull.pop()  # Above a supporting line, or tied along the same line.
        hull.append((d, m))

    switches = []
    for (da, ma), (db, mb) in zip(hull, hull[1:]):
        switches.append((ma - mb) / ((db - da) + (ma - mb)))
    return switches[::-1]  # Increasing t = lambda_D.


class PreferenceSampler:
    """Spend rolling slots on exact endpoints, near endpoints, coverage and switches."""

    def __init__(self, seed=None):
        if seed is None:
            seed = np.random.randint(2**31)
        self.rng = np.random.default_rng(seed)
        self.draws = 0
        self.cover_index = 0
        self.regions = []

    def _cover(self):
        # Visit all eight strata, spreading consecutive draws over the interval.
        bins = (0, 4, 2, 6, 1, 5, 3, 7)
        cell = bins[self.cover_index % len(bins)]
        self.cover_index += 1
        return float(np.clip((cell + self.rng.random()) / len(bins), 1e-6, 1 - 1e-6))

    def sample(self, k):
        if k < 1:
            raise ValueError("k must be positive")
        result = []
        for _ in range(k):
            cycle, slot = divmod(self.draws, 4)
            self.draws += 1
            if slot == 0:
                t = float(1 - cycle % 2)  # Pure D, pure M, then repeat.
                if t in result:
                    t = self._cover()
            elif slot == 1:
                eps = self.rng.uniform(1e-6, 0.05)
                t = eps if cycle % 2 == 0 else 1 - eps
            elif slot == 3 and self.regions:
                left, center, right = self.regions[self.rng.integers(len(self.regions))]
                side = left if self.rng.integers(2) == 0 else right
                t = center + (side - center) * self.rng.uniform(0.1, 0.9)
            else:
                t = self._cover()
            result.append(float(t))
        return result

    def update(self, candidate_costs):
        """Refresh from positive [graph, candidate, (D,M)] costs of training/development graphs."""
        regions = []
        for points in np.asarray(candidate_costs, dtype=np.float64):
            cuts = [0.] + _weighted_sum_switches(points) + [1.]
            for a, center, b in zip(cuts, cuts[1:], cuts[2:]):
                # Sample on either side, without crossing another switch on this graph.
                left = center - min(0.05, (center - a) / 2)
                right = center + min(0.05, (b - center) / 2)
                if min(center - left, right - center) > 1e-6:
                    regions.append((float(left), float(center), float(right)))
        self.regions = regions

    def state_dict(self):
        return dict(draws=self.draws, cover_index=self.cover_index, regions=self.regions,
                    rng=self.rng.bit_generator.state)

    def load_state_dict(self, state):
        self.draws = state['draws']
        self.cover_index = state['cover_index']
        self.regions = state['regions']
        self.rng.bit_generator.state = state['rng']
