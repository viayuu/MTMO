import torch


def random_problems(batch_size, size, device):
    """PMSA's uniform CVRP data, with WE-CA's capacities between benchmark sizes."""
    if not 1 <= size <= 100:
        raise ValueError("Random CVRP instances support 1 to 100 customers")
    if size < 40:
        capacity = 30
    elif size < 70:
        capacity = 40
    else:
        capacity = 50
    xy = torch.rand(batch_size, size + 1, 2, device=device)
    demand = torch.randint(1, 10, (batch_size, size + 1), device=device) / capacity
    demand[:, 0] = 0
    return xy, demand


def augment_xy(xy):
    """Eight POMO rotations/reflections of the same depot and customers."""
    x, y = xy.split(1, dim=-1)
    variants = ((x, y), (1-x, y), (x, 1-y), (1-x, 1-y),
                (y, x), (1-y, x), (y, 1-x), (1-y, 1-x))
    return torch.cat([torch.cat(pair, dim=-1) for pair in variants], dim=0)


class CVRPEnv:
    """POMO CVRP with positive terminal costs (distance, longest route, vehicles)."""

    def __init__(self, xy, demand, pomo_size=None):
        self.xy = xy
        self.demand = demand
        self.distance = torch.cdist(xy, xy, compute_mode="donot_use_mm_for_euclid_dist")
        self.batch_size, nodes = demand.shape
        self.pomo_size = nodes - 1 if pomo_size is None else pomo_size
        if not 1 <= self.pomo_size < nodes:
            raise ValueError("POMO starts must be between 1 and the number of customers")
        self.batch_index = torch.arange(self.batch_size, device=xy.device)[:, None]
        shape = (self.batch_size, self.pomo_size)
        self.step_count = 0
        self.current_node = torch.zeros(shape, dtype=torch.long, device=xy.device)
        self.load = xy.new_ones(shape)
        self.route_length = xy.new_zeros(shape)
        self.max_length = xy.new_zeros(shape)
        self.total_length = xy.new_zeros(shape)
        self.vehicles = xy.new_zeros(shape)
        self.remaining_demand = demand.sum(dim=-1, keepdim=True).expand(shape)
        self.visited = torch.zeros((*shape, nodes), dtype=torch.bool, device=xy.device)
        self.ninf_mask = xy.new_zeros((*shape, nodes))

    def step(self, selected):
        """Advance every rollout; completed rollouts take zero-cost depot padding."""
        at_depot = selected == 0
        length = self.distance[self.batch_index, self.current_node, selected]
        route_length = self.route_length + length  # includes the return edge
        self.total_length = self.total_length + length
        self.max_length = torch.where(at_depot, torch.maximum(self.max_length, route_length),
                                      self.max_length)
        self.route_length = route_length.masked_fill(at_depot, 0)
        self.vehicles = self.vehicles + ((self.current_node == 0) & ~at_depot)
        self.current_node = selected
        self.step_count += 1

        served = self.demand.gather(1, selected)
        self.load = (self.load - served).masked_fill(at_depot, 1)
        self.remaining_demand = (self.remaining_demand - served).clamp_min(0)
        self.visited.scatter_(2, selected[:, :, None], True)
        finished = at_depot & self.visited[:, :, 1:].all(dim=2)
        forbidden = self.visited | (self.demand[:, None, :] > self.load[:, :, None] + 1e-5)
        forbidden[:, :, 0] = at_depot & ~finished
        self.ninf_mask = self.xy.new_zeros(forbidden.shape).masked_fill_(forbidden, float("-inf"))

        if finished.all():
            return torch.stack((self.total_length, self.max_length, self.vehicles), dim=-1)
        return None
