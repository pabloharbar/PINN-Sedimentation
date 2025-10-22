import numpy as np
import torch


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
                "height_cm": height,
                "height_m": height_m,
                "time": time_days,
                "concentration": conc,
            }

        return experimental_data

    def prepare_training_data(self, experimental_data, n_points=20):
        """Prepare experimental data for PINN training"""
        z_list, t_list, phi_list = [], [], []

        for height_data in experimental_data.values():
            height_m = height_data["height_m"]
            time = height_data["time"]
            concentration = height_data["concentration"]

            # Sample points
            indices = np.random.choice(
                len(time), min(n_points, len(time)), replace=False
            )

            for idx in indices:
                z_list.append(height_m)
                t_list.append(time[idx])
                phi_list.append(concentration[idx])

        # Convert to tensors
        z_exp = torch.tensor(z_list, device=self.device).float().unsqueeze(1)
        t_exp = torch.tensor(t_list, device=self.device).float().unsqueeze(1)
        phi_exp = torch.tensor(phi_list, device=self.device).float().unsqueeze(1)

        return z_exp, t_exp, phi_exp
