"""Preferences for the fixed-size WE-CA Bi-CVRP50 experiments."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'PMOCO-PO/MOCVRP/POMO'))
from preference_sampling import PreferenceSampler as PMOCOSampler
sys.path.pop(0)


class PreferenceSampler(PMOCOSampler):
    def __init__(self, variant, seed=None, endpoint_sampling=False):
        super().__init__(seed)
        self.variant = variant
        self.endpoint_slot = 0 if endpoint_sampling else None

    def sample(self, k):
        if self.variant == 'boundary':
            # Continuous U-shaped density. Give the two endpoint evaluation cells
            # their exact labels; keep every other draw continuous.
            weights = self.rng.beta(.5, .5, size=k)
            half_cell = .5 / 100  # 101 evenly spaced WE-CA test preferences
            weights[weights < half_cell] = 0.
            weights[weights > 1 - half_cell] = 1.
            self.draws += k
            return weights.tolist()

        if self.variant != 'po':
            raise ValueError(f'Unknown preference sampler: {self.variant}')
        result = []
        for _ in range(k):
            if self.endpoint_slot is not None:
                slot = self.endpoint_slot
                self.endpoint_slot = (slot + 1) % 6
                if slot in (0, 3):  # D, interior, interior, M, interior, interior
                    result.append(1. if slot == 0 else 0.)
                    continue
            if self.draws % 2 == 0:
                t = self._cover()  # Original eight-stratum coverage.
            elif self.regions:
                left, center, right = self.regions[self.rng.integers(len(self.regions))]
                side = left if self.rng.integers(2) == 0 else right
                t = center + (side - center) * self.rng.uniform(.1, .9)
            else:
                # No development switch localizes this adaptive draw; its support
                # is the entire interval. Keep the stratified slot counter separate.
                t = self.rng.uniform(0., 1.)
            self.draws += 1
            result.append(float(t))
        return result

    def state_dict(self):
        state = super().state_dict()
        if self.endpoint_slot is not None:
            state['endpoint_slot'] = self.endpoint_slot
        return state

    def load_state_dict(self, state):
        super().load_state_dict(state)
        if self.endpoint_slot is not None:
            self.endpoint_slot = state['endpoint_slot']
