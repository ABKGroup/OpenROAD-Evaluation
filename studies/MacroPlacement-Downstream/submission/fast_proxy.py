"""Pin indexing only; no optional congestion approximation."""
import torch


def build_net_index(b, device):
    """Flatten net pin endpoints into pin-aware tensors. Skips nets with <2 pins."""
    N = int(b.num_macros)
    NP = int(b.port_positions.shape[0]) if b.port_positions.numel() > 0 else 0
    n_hard = int(getattr(b, "num_hard_macros", N))
    pin_offsets = getattr(b, "macro_pin_offsets", None) or []
    owner_ids, offset_xy, net_ids = [], [], []
    n_nets = 0
    for net in b.net_pin_nodes:
        if len(net) < 2:
            continue
        for owner, pin_idx in net.tolist():
            owner = int(owner)
            pin_idx = int(pin_idx)
            owner_ids.append(int(owner))
            if owner < n_hard and owner < len(pin_offsets):
                offsets = pin_offsets[owner]
                if getattr(offsets, "numel", lambda: 0)() > 0 and 0 <= pin_idx < offsets.shape[0]:
                    off = offsets[pin_idx]
                    offset_xy.append([float(off[0]), float(off[1])])
                else:
                    offset_xy.append([0.0, 0.0])
            else:
                offset_xy.append([0.0, 0.0])
            net_ids.append(n_nets)
        n_nets += 1
    return (torch.tensor(owner_ids, dtype=torch.long, device=device),
            torch.tensor(offset_xy, dtype=torch.float32, device=device),
            torch.tensor(net_ids, dtype=torch.long, device=device),
            n_nets, N, NP)
