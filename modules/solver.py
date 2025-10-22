import torch


class PINNSolver:
    def __init__(self, network, physics, device="cpu"):
        self.network = network.to(device)
        self.physics = physics
        self.device = device
        self.network.phi_max = physics.phi_max

        # Optimizer
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=1e-3)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=500, factor=0.5
        )

    def compute_gradients(self, output, inputs):
        """Compute gradients safely"""
        gradients = torch.autograd.grad(
            outputs=output,
            inputs=inputs,
            grad_outputs=torch.ones_like(output),
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )[0]
        return gradients if gradients is not None else torch.zeros_like(inputs)

    def physics_loss(self, z, t):
        """Compute physics-informed loss"""
        z = z.clone().detach().requires_grad_(True)
        t = t.clone().detach().requires_grad_(True)

        # Neural network prediction
        phi_s_pred = self.network(z, t)

        # Compute gradients
        dphi_dt = self.compute_gradients(phi_s_pred, t)
        dphi_dz = self.compute_gradients(phi_s_pred, z)
        d2phi_dz2 = self.compute_gradients(dphi_dz, z)

        # Physics residual
        residual = self.physics.physics_residual(
            z, t, phi_s_pred, dphi_dt, dphi_dz, d2phi_dz2
        )

        physics_loss = torch.mean()
        return physics_loss

    def initial_condition_loss(self, z_ic, t_ic, phi_ic):
        """Initial condition loss"""
        phi_pred = self.network(z_ic, t_ic)
        return torch.mean((phi_pred - phi_ic) ** 2)

    def boundary_condition_loss(self, z_bc, t_bc, phi_bc):
        """Boundary condition loss"""
        phi_pred = self.network(z_bc, t_bc)
        return torch.mean((phi_pred - phi_bc) ** 2)

    def experimental_loss(self, z_exp, t_exp, phi_exp):
        """Experimental data loss"""
        phi_pred = self.network(z_exp, t_exp)
        return torch.mean((phi_pred - phi_exp) ** 2)

    def train(
        self,
        epochs,
        collocation_points,
        ic_points=None,
        bc_points=None,
        exp_points=None,
        lambda_ic=1.0,
        lambda_bc=1.0,
        lambda_exp=1.0,
        lambda_phys=1.0,
    ):
        """Training loop"""
        losses = {"total": [], "physics": [], "ic": [], "bc": [], "exp": []}

        for epoch in range(epochs):
            self.optimizer.zero_grad()

            # Physics loss
            z_colloc, t_colloc = collocation_points
            loss_physics = self.physics_loss(z_colloc, t_colloc)

            total_loss = lambda_phys * loss_physics
            loss_ic, loss_bc, loss_exp = (
                torch.tensor(0.0),
                torch.tensor(0.0),
                torch.tensor(0.0),
            )

            # Initial condition loss
            if ic_points is not None:
                z_ic, t_ic, phi_ic = ic_points
                loss_ic = self.initial_condition_loss(z_ic, t_ic, phi_ic)
                total_loss += lambda_ic * loss_ic

            # Boundary condition loss
            if bc_points is not None:
                z_bc, t_bc, phi_bc = bc_points
                loss_bc = self.boundary_condition_loss(z_bc, t_bc, phi_bc)
                total_loss += lambda_bc * loss_bc

            # # Experimental data loss
            # if exp_points is not None:
            #     z_exp, t_exp, phi_exp = exp_points
            #     loss_exp = self.experimental_loss(z_exp, t_exp, phi_exp)
            #     total_loss += lambda_exp * loss_exp

            total_loss.backward()
            self.optimizer.step()

            # Store losses - FIXED: Handle both tensor and scalar values properly
            losses["total"].append(total_loss.item())
            losses["physics"].append(loss_physics.item())
            losses["ic"].append(loss_ic.item() if hasattr(loss_ic, "item") else loss_ic)
            losses["bc"].append(loss_bc.item() if hasattr(loss_bc, "item") else loss_bc)
            losses["exp"].append(
                loss_exp.item() if hasattr(loss_exp, "item") else loss_exp
            )

            if epoch % 500 == 0:
                print(f"Epoch {epoch:05d}: Total Loss = {total_loss.item():.6e}")

            if epoch > 500:
                self.scheduler.step(losses["total"][-1])

        return losses

    def predict(self, z, t):
        """Make predictions with the trained network"""
        with torch.no_grad():
            return self.network(z, t)
