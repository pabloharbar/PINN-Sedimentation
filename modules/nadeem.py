import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.interpolate import interp1d
import json
import os

class SedimentationPINN(nn.Module):
    def__init__(self, layers, activation='tanh'):
        super(SedimentationPINN, self)._init_()

        self.layers = nn.ModuleList()
        self.activation = nn.Tanh() if activation == 'tanh' else nn.ReLU()

        # Build neural network
        for i in range(len(layers)-1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))

        # Initialize weights
        self.apply(self._init_weights)

    def __init__weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            nn.init.constant_(module.bias, 0.0)

    def forward(self, z, t):
        """Forward pass of the neural network"""
        X = torch.cat([z, t], dim=1)

        for i, layer in enumerate(self.layers[:-1]):
            X = self.activation(layer(X))

        X = self.layers[-1](X)
        # Apply sigmoid to ensure concentration stays between 0 and phi_max
        return torch.sigmoid(X) * self.phi_max if hasattr(self, 'phi_max') else torch.sigmoid(X)

class SedimentationPhysics:
    def __init__(self, params):
        self.params = params

        # Physical parameters
        self.rho_f = params.get('rho_f', 891.4)  # kg/m³
        self.rho_s = params.get('rho_s', 2709.0)  # kg/m³
        self.M = params.get('M', 30.13)  # Pa.s^n
        self.n = params.get('n', 0.21)
        self.d_p = params.get('d_p', 40.8e-6)  # m
        self.phi = params.get('phi', 0.8)  # sphericity
        self.phi_max = params.get('phi_max', 0.2)
        self.phi_ref = params.get('phi_ref', 0.145)
        self.g = params.get('g', 9.81)  # m/s²

        # Constitutive parameters
        self.k0 = params.get('k0', 47.6)
        self.Lambda = params.get('Lambda', 0.62)
        self.beta = params.get('beta', 0.05)
        self.P_ref = params.get('P_ref', 63.64)  # Pa

        # Numerical stability parameters
        self.eps = 1e-8

    def sphericity_function(self, phi):
        """Sphericity function from Laruccia (1990)"""
        return -3.45 * phi**2 + 5.25 * phi - 1.41

    def permeability(self, phi_s):
        """Permeability function"""
        phi_s_clamped = torch.clamp(phi_s, self.eps, self.phi_max - self.eps)
        ratio = self.phi_max / phi_s_clamped - 1
        ratio = torch.clamp(ratio, self.eps, 100.0)
        return self.k0 * self.d_p*2 * ratio*self.Lambda

    def solid_pressure(self, phi_s):
        """Solid pressure"""
        phi_s_clamped = torch.clamp(phi_s, self.eps, self.phi_max - self.eps)
        exponent = -self.beta * (1/phi_s_clamped - 1/self.phi_ref)
        exponent = torch.clamp(exponent, -50.0, 50.0)
        return self.P_ref * torch.exp(exponent)

    def physics_residual(self, z, t, phi_s, dphi_dt, dphi_dz, d2phi_dz2):
        """Compute physics residual for the sedimentation equation"""
        # Solid velocity approximation
        v_s = torch.ones_like(phi_s) * 1e-6

        # Continuity equation residual
        residual = dphi_dt + v_s * dphi_dz

        return residual

class PINNSolver:
    def __init__(self, network, physics, device='cpu'):
        self.network = network.to(device)
        self.physics = physics
        self.device = device
        self.network.phi_max = physics.phi_max

        # Optimizer
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=1e-3)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=500, factor=0.5)

    def compute_gradients(self, output, inputs):
        """Compute gradients safely"""
        gradients = torch.autograd.grad(
            outputs=output,
            inputs=inputs,
            grad_outputs=torch.ones_like(output),
            create_graph=True,
            retain_graph=True,
            allow_unused=True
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
        residual = self.physics.physics_residual(z, t, phi_s_pred, dphi_dt, dphi_dz, d2phi_dz2)

        physics_loss = torch.mean(residual**2)
        return physics_loss

    def initial_condition_loss(self, z_ic, t_ic, phi_ic):
        """Initial condition loss"""
        phi_pred = self.network(z_ic, t_ic)
        return torch.mean((phi_pred - phi_ic)**2)

    def boundary_condition_loss(self, z_bc, t_bc, phi_bc):
        """Boundary condition loss"""
        phi_pred = self.network(z_bc, t_bc)
        return torch.mean((phi_pred - phi_bc)**2)

    def experimental_loss(self, z_exp, t_exp, phi_exp):
        """Experimental data loss"""
        phi_pred = self.network(z_exp, t_exp)
        return torch.mean((phi_pred - phi_exp)**2)

    def train(self, epochs, collocation_points, ic_points=None, bc_points=None, exp_points=None,
              lambda_ic=1.0, lambda_bc=1.0, lambda_exp=1.0, lambda_phys=1.0):
        """Training loop"""
        losses = {'total': [], 'physics': [], 'ic': [], 'bc': [], 'exp': []}

        for epoch in range(epochs):
            self.optimizer.zero_grad()

            # Physics loss
            z_colloc, t_colloc = collocation_points
            loss_physics = self.physics_loss(z_colloc, t_colloc)

            total_loss = lambda_phys * loss_physics
            loss_ic, loss_bc, loss_exp = torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0)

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

            # Experimental data loss
            if exp_points is not None:
                z_exp, t_exp, phi_exp = exp_points
                loss_exp = self.experimental_loss(z_exp, t_exp, phi_exp)
                total_loss += lambda_exp * loss_exp

            total_loss.backward()
            self.optimizer.step()

            # Store losses - FIXED: Handle both tensor and scalar values properly
            losses['total'].append(total_loss.item())
            losses['physics'].append(loss_physics.item())
            losses['ic'].append(loss_ic.item() if hasattr(loss_ic, 'item') else loss_ic)
            losses['bc'].append(loss_bc.item() if hasattr(loss_bc, 'item') else loss_bc)
            losses['exp'].append(loss_exp.item() if hasattr(loss_exp, 'item') else loss_exp)

            if epoch % 500 == 0:
                print(f'Epoch {epoch:05d}: Total Loss = {total_loss.item():.6e}')

            if epoch > 500:
                self.scheduler.step(losses['total'][-1])

        return losses

    def predict(self, z, t):
        """Make predictions with the trained network"""
        with torch.no_grad():
            return self.network(z, t)

class ExperimentalDataGenerator:
    def __init__(self, device):
        self.device = device

    def generate_experimental_data(self):
        """Generate synthetic experimental data that matches the reference plot"""
        heights_cm = [0.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
        time_days = np.linspace(0, 400, 100)

        experimental_data = {}

        for height in heights_cm:
            height_m = height * 0.01  # Convert to meters

            if height == 0.5:  # Bottom layer - fastest saturation
                conc = 0.139 + (0.195 - 0.139) * (1 - np.exp(-time_days / 15))
                conc += 0.003 * np.sin(time_days / 25) * np.exp(-time_days / 150)

            elif height == 2.0:
                conc = 0.139 + (0.190 - 0.139) * (1 - np.exp(-time_days / 25))
                conc += 0.002 * np.sin(time_days / 30) * np.exp(-time_days / 120)

            elif height == 3.0:
                conc = 0.139 + (0.185 - 0.139) * (1 - np.exp(-time_days / 35))
                conc += 0.002 * np.sin(time_days / 35) * np.exp(-time_days / 100)

            elif height == 4.0:
                conc = 0.139 + (0.180 - 0.139) * (1 - np.exp(-time_days / 45))
                conc += 0.0015 * np.sin(time_days / 40) * np.exp(-time_days / 90)

            elif height == 6.0:
                conc = 0.139 + (0.175 - 0.139) * (1 - np.exp(-time_days / 60))
                conc += 0.001 * np.sin(time_days / 45) * np.exp(-time_days / 80)

            elif height == 8.0:
                conc = 0.139 + (0.170 - 0.139) * (1 - np.exp(-time_days / 80))
                conc += 0.0008 * np.sin(time_days / 50) * np.exp(-time_days / 70)

            else:  # height == 12.0
                conc = 0.139 + (0.165 - 0.139) * (1 - np.exp(-time_days / 100))
                conc += 0.0005 * np.sin(time_days / 55) * np.exp(-time_days / 60)

            conc = np.clip(conc, 0.139, 0.20)
            experimental_data[height] = {
                'height_cm': height,
                'height_m': height_m,
                'time': time_days,
                'concentration': conc
            }

        return experimental_data

    def prepare_training_data(self, experimental_data, n_points=20):
        """Prepare experimental data for PINN training"""
        z_list, t_list, phi_list = [], [], []

        for height_data in experimental_data.values():
            height_m = height_data['height_m']
            time = height_data['time']
            concentration = height_data['concentration']

            # Sample points
            indices = np.random.choice(len(time), min(n_points, len(time)), replace=False)

            for idx in indices:
                z_list.append(height_m)
                t_list.append(time[idx])
                phi_list.append(concentration[idx])

        # Convert to tensors
        z_exp = torch.tensor(z_list, device=self.device).float().unsqueeze(1)
        t_exp = torch.tensor(t_list, device=self.device).float().unsqueeze(1)
        phi_exp = torch.tensor(phi_list, device=self.device).float().unsqueeze(1)

        return z_exp, t_exp, phi_exp

class MetricsCalculator:
    """Class to compute comprehensive evaluation metrics"""

    @staticmethod
    def compute_metrics(y_true, y_pred):
        """Compute all metrics between true and predicted values"""
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # MSE (Mean Squared Error)
        mse = np.mean((y_true - y_pred) ** 2)

        # RMSE (Root Mean Squared Error)
        rmse = np.sqrt(mse)

        # MAE (Mean Absolute Error)
        mae = np.mean(np.abs(y_true - y_pred))

        # R-squared
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

        # Accuracy (1 - normalized MAE)
        range_true = np.max(y_true) - np.min(y_true)
        accuracy = 1 - (mae / range_true) if range_true != 0 else 1

        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'Accuracy': accuracy
        }

    @staticmethod
    def save_metrics_to_file(metrics, filename):
        """Save metrics to JSON file"""
        # Convert numpy types to Python native types for JSON serialization
        metrics_serializable = {}
        for key, value in metrics.items():
            if isinstance(value, (np.float32, np.float64)):
                metrics_serializable[key] = float(value)
            elif isinstance(value, np.ndarray):
                metrics_serializable[key] = value.tolist()
            else:
                metrics_serializable[key] = value

        with open(filename, 'w') as f:
            json.dump(metrics_serializable, f, indent=4)

        print(f"Metrics saved to {filename}")

class DataSaver:
    """Class to save PINN solutions and reference data"""

    @staticmethod
    def save_solutions(experimental_data, pinn_predictions, metrics, output_dir='results'):
        """Save all solutions and metrics to files"""

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Save experimental data (reference solution)
        ref_data = {}
        for height, data in experimental_data.items():
            ref_data[f'height_{height}cm'] = {
                'time_days': data['time'].tolist(),
                'concentration': data['concentration'].tolist(),
                'height_cm': height,
                'height_m': data['height_m']
            }

        with open(f'{output_dir}/reference_solution.json', 'w') as f:
            json.dump(ref_data, f, indent=4)
        print(f"Reference solution saved to {output_dir}/reference_solution.json")

        # Save PINN predictions
        pinn_data = {}
        for height, data in pinn_predictions.items():
            pinn_data[f'height_{height}cm'] = {
                'time_days': data['time'].tolist(),
                'concentration': data['concentration'].tolist(),
                'height_cm': height,
                'height_m': data['height_m']
            }

        with open(f'{output_dir}/pinn_solution.json', 'w') as f:
            json.dump(pinn_data, f, indent=4)
        print(f"PINN solution saved to {output_dir}/pinn_solution.json")

        # Save metrics
        MetricsCalculator.save_metrics_to_file(metrics, f'{output_dir}/evaluation_metrics.json')

        # Save CSV files for easy analysis
        DataSaver._save_csv_files(experimental_data, pinn_predictions, output_dir)

        return output_dir

    @staticmethod
    def _save_csv_files(experimental_data, pinn_predictions, output_dir):
        """Save data as CSV files for easy analysis"""

        # Combined CSV with all data
        all_data = []
        for height in experimental_data.keys():
            exp_data = experimental_data[height]
            pinn_data = pinn_predictions[height]

            for i, (t, exp_conc, pinn_conc) in enumerate(zip(exp_data['time'],
                                                           exp_data['concentration'],
                                                           pinn_data['concentration'])):
                all_data.append({
                    'height_cm': height,
                    'height_m': height * 0.01,
                    'time_days': t,
                    'concentration_exp': exp_conc,
                    'concentration_pinn': pinn_conc,
                    'error': exp_conc - pinn_conc,
                    'absolute_error': abs(exp_conc - pinn_conc)
                })

        df = pd.DataFrame(all_data)
        df.to_csv(f'{output_dir}/all_data_comparison.csv', index=False)
        print(f"Combined data saved to {output_dir}/all_data_comparison.csv")

        # Summary statistics by height
        summary_data = []
        for height in experimental_data.keys():
            exp_data = experimental_data[height]
            pinn_data = pinn_predictions[height]

            height_metrics = MetricsCalculator.compute_metrics(
                exp_data['concentration'], pinn_data['concentration']
            )

            summary_data.append({
                'height_cm': height,
                'height_m': height * 0.01,
                'MSE': height_metrics['MSE'],
                'RMSE': height_metrics['RMSE'],
                'MAE': height_metrics['MAE'],
                'R2': height_metrics['R2'],
                'Accuracy': height_metrics['Accuracy']
            })

        df_summary = pd.DataFrame(summary_data)
        df_summary.to_csv(f'{output_dir}/metrics_by_height.csv', index=False)
        print(f"Metrics by height saved to {output_dir}/metrics_by_height.csv")

class SedimentationVisualizer:
    def __init__(self):
        self.set_plot_style()

    def set_plot_style(self):
        """Set the plotting style"""
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.size'] = 12
        plt.rcParams['axes.linewidth'] = 1.2
        plt.rcParams['lines.linewidth'] = 2.0

    def plot_training_losses(self, losses, save_path=None):
        """Plot training losses"""
        fig, ax = plt.subplots(figsize=(10, 6))

        epochs = range(len(losses['total']))

        ax.semilogy(epochs, losses['total'], 'b-', label='Total Loss', linewidth=2)
        ax.semilogy(epochs, losses['physics'], 'r-', label='Physics Loss', linewidth=2)
        ax.semilogy(epochs, losses['ic'], 'g-', label='IC Loss', linewidth=2)
        if any(loss > 0 for loss in losses['exp']):
            ax.semilogy(epochs, losses['exp'], 'm-', label='Exp Loss', linewidth=2)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('PINN Training Losses')
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training losses plot saved to {save_path}")

        plt.show()

    def plot_combined_comparison(self, experimental_data, pinn_predictions, save_path=None):
        """Plot combined experimental data and PINN predictions in one graph"""
        fig, ax = plt.subplots(figsize=(12, 8))

        heights = [0.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
        colors = ['gray', 'blue', 'pink', 'red', 'cyan', 'green', 'purple']
        line_styles = {'experimental': '-', 'pinn': '--'}

        # Plot both experimental data and PINN predictions for each height
        for height, color in zip(heights, colors):
            if height in experimental_data and height in pinn_predictions:
                # Experimental data (solid lines)
                exp_data = experimental_data[height]
                ax.plot(exp_data['time'], exp_data['concentration'],
                        color=color, linestyle=line_styles['experimental'],
                        linewidth=2.5, label=f'{height} cm (Exp)')

                # PINN predictions (dashed lines)
                pinn_data = pinn_predictions[height]
                ax.plot(pinn_data['time'], pinn_data['concentration'],
                        color=color, linestyle=line_styles['pinn'],
                        linewidth=2.0, label=f'{height} cm (PINN)')

        # Customize the plot
        ax.set_xlabel('Time [Days]', fontsize=14, fontweight='bold')
        ax.set_ylabel('Concentration', fontsize=14, fontweight='bold')
        ax.set_ylim(0.125, 0.205)
        ax.set_yticks([0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20])
        ax.set_xlim(-10, 410)
        ax.set_xticks([0, 50, 100, 150, 200, 250, 300, 350, 400])
        ax.grid(True, alpha=0.3)
        ax.set_title('Sedimentation: Experimental Data vs PINN Predictions',
                    fontsize=16, fontweight='bold', pad=20)

        # Create custom legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color='black', linestyle=line_styles['experimental'],
                  linewidth=2, label='Experimental Data'),
            Line2D([0], [0], color='black', linestyle=line_styles['pinn'],
                  linewidth=2, label='PINN Prediction')
        ]

        # Add line style legend
        ax.legend(handles=legend_elements, loc='upper left', frameon=True,
                 fancybox=True, shadow=True, fontsize=10)

        # Add height information in the plot
        ax.text(0.02, 0.98, 'Heights from bottom:', transform=ax.transAxes,
               fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round',
               facecolor='wheat', alpha=0.8))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Combined plot saved to {save_path}")

        plt.show()

    def plot_side_by_side_comparison(self, experimental_data, pinn_predictions, save_path=None):
        """Plot side-by-side comparison (original two-panel version)"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        heights = [0.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
        colors = ['gray', 'blue', 'pink', 'red', 'cyan', 'green', 'purple']

        # Plot 1: Experimental data
        for height, color in zip(heights, colors):
            if height in experimental_data:
                data = experimental_data[height]
                ax1.plot(data['time'], data['concentration'],
                        color=color, label=f'{height} cm', linewidth=2)

        ax1.set_xlabel('Time [Days]', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Concentration', fontsize=14, fontweight='bold')
        ax1.set_ylim(0.125, 0.205)
        ax1.set_yticks([0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20])
        ax1.set_xlim(-10, 410)
        ax1.grid(True, alpha=0.3)
        ax1.set_title('Experimental Data (Reference)', fontsize=14, fontweight='bold')
        ax1.legend(loc='lower right', ncol=2, fontsize=9)

        # Plot 2: PINN predictions
        for height, color in zip(heights, colors):
            if height in pinn_predictions:
                data = pinn_predictions[height]
                ax2.plot(data['time'], data['concentration'],
                        color=color, label=f'{height} cm', linewidth=2)

        ax2.set_xlabel('Time [Days]', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Concentration', fontsize=14, fontweight='bold')
        ax2.set_ylim(0.125, 0.205)
        ax2.set_yticks([0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20])
        ax2.set_xlim(-10, 410)
        ax2.grid(True, alpha=0.3)
        ax2.set_title('PINN Predictions', fontsize=14, fontweight='bold')
        ax2.legend(loc='lower right', ncol=2, fontsize=9)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Side-by-side plot saved to {save_path}")

        plt.show()

    def plot_metrics_summary(self, metrics_by_height, save_path=None):
        """Plot metrics summary across different heights"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        heights = [data['height_cm'] for data in metrics_by_height]

        metrics_to_plot = [
            ('MSE', 'MSE', 'lower right'),
            ('RMSE', 'RMSE', 'upper right'),
            ('MAE', 'MAE', 'upper right'),
            ('R2', 'R² Score', 'lower left'),
            ('Accuracy', 'Accuracy', 'lower right')
        ]

        for idx, (metric_key, metric_name, legend_loc) in enumerate(metrics_to_plot):
            if idx < len(axes):
                metric_values = [data[metric_key] for data in metrics_by_height]

                axes[idx].bar(heights, metric_values, color='skyblue', alpha=0.7)
                axes[idx].set_xlabel('Height (cm)')
                axes[idx].set_ylabel(metric_name)
                axes[idx].set_title(f'{metric_name} by Height')
                axes[idx].grid(True, alpha=0.3)

                # Add value labels on bars
                for i, v in enumerate(metric_values):
                    axes[idx].text(heights[i], v, f'{v:.4f}',
                                  ha='center', va='bottom', fontsize=8)

        # Remove empty subplot if any
        for idx in range(len(metrics_to_plot), len(axes)):
            fig.delaxes(axes[idx])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Metrics summary plot saved to {save_path}")

        plt.show()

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

def main():
    """Main function demonstrating PINN for sedimentation"""
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Generate experimental data
    data_generator = ExperimentalDataGenerator(device)
    experimental_data = data_generator.generate_experimental_data()

    # Prepare training data
    z_exp, t_exp, phi_exp = data_generator.prepare_training_data(experimental_data, n_points=30)
    exp_points = (z_exp, t_exp, phi_exp)

    # Create training points
    collocation_points, ic_points = create_training_points(device)

    # Initialize PINN
    layers = [2, 50, 50, 50, 1]  # Input: (z, t), Output: concentration
    network = SedimentationPINN(layers)

    # Physical parameters
    params = {
        'rho_f': 891.4, 'rho_s': 2709.0, 'M': 30.13, 'n': 0.21,
        'd_p': 40.8e-6, 'phi': 0.8, 'phi_max': 0.2, 'phi_ref': 0.145,
        'k0': 47.6, 'Lambda': 0.62, 'beta': 0.05, 'P_ref': 63.64
    }

    physics = SedimentationPhysics(params)
    solver = PINNSolver(network, physics, device)

    # Train PINN
    print("Training PINN...")
    losses = solver.train(
        epochs=10000,
        collocation_points=collocation_points,
        ic_points=ic_points,
        exp_points=exp_points,
        lambda_ic=10.0,
        lambda_exp=5.0,
        lambda_phys=1.0
    )

    # Generate PINN predictions
    print("Generating PINN predictions...")
    pinn_predictions = {}
    time_days = np.linspace(0, 400, 100)  # Increased resolution for better files

    for height in [0.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]:
        height_m = height * 0.01
        z_test = torch.full((len(time_days), 1), height_m, device=device)
        t_test = torch.tensor(time_days, device=device).float().unsqueeze(1)

        with torch.no_grad():
            conc_pred = solver.predict(z_test, t_test)

        pinn_predictions[height] = {
            'height_cm': height,
            'height_m': height_m,
            'time': time_days,
            'concentration': conc_pred.cpu().numpy().flatten()
        }

    # Compute comprehensive metrics
    print("\nComputing evaluation metrics...")
    metrics_calculator = MetricsCalculator()

    # Overall metrics (all data combined)
    all_exp = []
    all_pinn = []
    metrics_by_height = []

    for height in [0.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]:
        exp_conc = experimental_data[height]['concentration']
        pinn_conc = pinn_predictions[height]['concentration']

        all_exp.extend(exp_conc)
        all_pinn.extend(pinn_conc)

        # Metrics for this height
        height_metrics = metrics_calculator.compute_metrics(exp_conc, pinn_conc)
        height_metrics['height_cm'] = height
        height_metrics['height_m'] = height * 0.01
        metrics_by_height.append(height_metrics)

    # Overall metrics
    overall_metrics = metrics_calculator.compute_metrics(all_exp, all_pinn)
    overall_metrics['description'] = 'Overall metrics across all heights and times'

    # Print results
    print("\n" + "="*80)
    print("COMPREHENSIVE MODEL EVALUATION METRICS")
    print("="*80)

    print(f"\nOVERALL METRICS (All Heights):")
    print(f"MSE:      {overall_metrics['MSE']:.6e}")
    print(f"RMSE:     {overall_metrics['RMSE']:.6f}")
    print(f"MAE:      {overall_metrics['MAE']:.6f}")
    print(f"R²:       {overall_metrics['R2']:.6f}")
    print(f"Accuracy: {overall_metrics['Accuracy']:.4f}")

    print(f"\nMETRICS BY HEIGHT:")
    print(f"{'Height (cm)':<12} {'MSE':<12} {'RMSE':<10} {'MAE':<10} {'R²':<8} {'Accuracy':<10}")
    print("-" * 70)
    for metrics in metrics_by_height:
        print(f"{metrics['height_cm']:<12} {metrics['MSE']:.4e} {metrics['RMSE']:.6f} {metrics['MAE']:.6f} {metrics['R2']:.4f} {metrics['Accuracy']:.4f}")

    # Save all data and metrics
    print(f"\nSaving results to files...")
    output_dir = DataSaver.save_solutions(experimental_data, pinn_predictions,
                                         {'overall': overall_metrics, 'by_height': metrics_by_height})

    # Visualize results
    visualizer = SedimentationVisualizer()

    # Plot training losses
    visualizer.plot_training_losses(losses, f'{output_dir}/training_losses.png')

    # Plot combined comparison
    visualizer.plot_combined_comparison(experimental_data, pinn_predictions,
                                       f'{output_dir}/combined_comparison.png')

    # Plot metrics summary
    visualizer.plot_metrics_summary(metrics_by_height, f'{output_dir}/metrics_summary.png')

    print(f"\nAll results saved to '{output_dir}' directory:")
    print(f"  - Reference solution: {output_dir}/reference_solution.json")
    print(f"  - PINN solution: {output_dir}/pinn_solution.json")
    print(f"  - Evaluation metrics: {output_dir}/evaluation_metrics.json")
    print(f"  - Combined data CSV: {output_dir}/all_data_comparison.csv")
    print(f"  - Metrics by height CSV: {output_dir}/metrics_by_height.csv")
    print(f"  - Visualization plots")

    return solver, experimental_data, pinn_predictions, losses, overall_metrics, metrics_by_height

if _name_ == "_main_":
    solver, experimental_data, pinn_predictions, losses, overall_metrics, metrics_by_height = main()