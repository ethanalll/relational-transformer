"""Target-relative coordinates shared by all masked RT blocks."""

import torch


def graph_coordinates(batch, forward):
    """Capped distance and last-hop direction in the sampled row graph.

    forward[b, i, j] means row i references row j. All cells of a reached
    row enter the frontier together. Ties in direction cancel, so this does
    not depend on FK slot order, row IDs, or traversal order.
    """
    valid = ~batch["is_padding"]
    nodes = batch["node_idxs"]
    target = batch["is_targets"].long().argmax(1, keepdim=True)
    frontier = (nodes == nodes.gather(1, target)) & valid
    seen = frontier
    depth = (~seen).float() * 4
    direction = torch.zeros_like(depth)
    for hop in range(1, 4):
        parent = (forward & frontier[:, :, None]).any(1)
        child = (forward & frontier[:, None, :]).any(2)
        frontier = (parent | child) & valid & ~seen
        depth = torch.where(frontier, float(hop), depth)
        direction = torch.where(frontier, parent.float() - child.float(), direction)
        seen = seen | frontier
    return torch.stack((depth, direction), dim=-1).masked_fill(~valid[..., None], 0)


def log_age(batch):
    """Log days before the focal timestamp. Missing times have zero phase."""
    times = batch["timestamps"].long()
    target = batch["is_targets"].long().argmax(1, keepdim=True)
    known = ~batch["is_padding"] & (times != -(2**31)) & (times != 2**31 - 1)
    # Row timestamps are repeated on all cells. Never reveal a masked date.
    hidden = (batch["masks"].bool() & (batch["sem_types"] == 2)).any(1, keepdim=True)
    usable = known & known.gather(1, target) & ~hidden
    seconds = (times.gather(1, target) - times).clamp_min(0)
    return torch.log1p(seconds.float() / 86400).masked_fill(~usable, 0)


def phases(coords, dtype):
    # Four planes per head. Graph uses two frequencies per coordinate.
    frequency = coords.new_tensor(
        [1.0, 0.25, 1.0, 0.25] if coords.ndim == 3 else [1.0, 0.5, 0.25, 0.125]
    )
    angles = (
        coords.repeat_interleave(2, dim=-1) if coords.ndim == 3 else coords[..., None]
    ) * frequency
    return angles[:, None].cos().to(dtype), angles[:, None].sin().to(dtype)


def rotate(x, trig):
    cos, sin = trig
    a, b = x[..., :8].unflatten(-1, (4, 2)).unbind(-1)
    pairs = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1)
    return torch.cat((pairs.flatten(-2), x[..., 8:]), dim=-1)


def graph_bias(coords, weights):
    """Per-head scalar penalties on absolute coordinate differences."""

    # FlexAttention traces tensor-only indices, so split coordinate axes first.
    hops, directions = coords.unbind(-1)
    hop_weight, direction_weight = weights.unbind(-1)

    def score_mod(score, b, h, i, j):
        depth = (hops[b, i] - hops[b, j]).abs()
        direction = (directions[b, i] - directions[b, j]).abs()
        return score + hop_weight[h] * depth + direction_weight[h] * direction

    return score_mod
