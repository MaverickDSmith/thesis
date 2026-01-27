import torch

def depth_weighted_projection(voxel: torch.Tensor, decay_rate=0.1, T=32, device='cpu'):
    """
    Converts a (32, 32, 32) voxel grid into a (6, 32, 32, T) spike tensor.
    Each view direction projects the voxel grid and encodes spike probability
    based on depth from the viewpoint.

    Args:
        voxel: (32, 32, 32) binary tensor [D, H, W] (Z, Y, X)
        decay_rate: probability drop per depth slice (e.g., 0.1 = 10%)
        T: number of depth slices to sample spikes from
        device: 'cpu' or 'cuda'
    
    Returns:
        (6, 32, 32, T) tensor with spike events (0.0 or 1.0)
    """
    assert voxel.shape == (32, 32, 32), "Expected shape (32, 32, 32)"
    voxel = voxel.to(device).bool()
    voxel = voxel.unsqueeze(0)  # Add batch dim: (1, D, H, W)

    views = []

    # Viewing transforms: identity and permutations + flips
    directions = [
        lambda v: v,                                # +Z (front)
        lambda v: torch.flip(v, [1]),               # -Z (back)
        lambda v: v.permute(0, 2, 1, 3),            # +Y (top)
        lambda v: torch.flip(v, [2]).permute(0, 2, 1, 3),  # -Y (bottom)
        lambda v: v.permute(0, 3, 1, 2),            # +X (right)
        lambda v: torch.flip(v, [3]).permute(0, 3, 1, 2),  # -X (left)
    ]

    for view_fn in directions:
        view = view_fn(voxel)  # shape: (1, D, H, W)

        spikes = torch.zeros(32, 32, T, device=device)

        for depth in range(min(T, view.shape[1])):
            prob = max(0.0, 1.0 - decay_rate * depth)
            occupied = view[0, depth]  # (H, W)
            rand = torch.rand_like(occupied, dtype=torch.float32)
            spike_mask = (occupied & (rand < prob))
            spikes[:, :, depth] = spike_mask.float()

        views.append(spikes)

    return torch.stack(views, dim=0)  # (6, 32, 32, T)