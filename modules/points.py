import torch


def create_training_points(device, z_min=0.0, z_max=0.12, t_min=0.0, t_max=400.0):
    """Create collocation points for PINN training"""
    # Collocation points
    N_colloc = 1000
    z_colloc = torch.rand(N_colloc, 1, device=device) * (z_max - z_min) + z_min
    t_colloc = torch.rand(N_colloc, 1, device=device) * (t_max - t_min) + t_min

    # Initial condition
    N_ic = 100
    z_ic = torch.rand(N_ic, 1, device=device) * (z_max - z_min) + z_min
    t_ic = torch.zeros(N_ic, 1, device=device)
    phi_ic = torch.full((N_ic, 1), 0.139, device=device)

    collocation_points = (z_colloc, t_colloc)
    ic_points = (z_ic, t_ic, phi_ic)

    return collocation_points, ic_points
