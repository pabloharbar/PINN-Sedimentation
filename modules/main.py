import numpy as np
import torch

from modules.data import DataSaver
from modules.experimental_data import ExperimentalDataGenerator
from modules.metrics import MetricsCalculator
from modules.physics import SedimentationPhysics
from modules.pinn import SedimentationPINN
from modules.points import create_training_points
from modules.solver import PINNSolver
from modules.visualizer import SedimentationVisualizer


def main():
    """Main function demonstrating PINN for sedimentation"""
    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Generate experimental data
    data_generator = ExperimentalDataGenerator(device)
    experimental_data = data_generator.generate_experimental_data()

    # Prepare training data
    z_exp, t_exp, phi_exp = data_generator.prepare_training_data(
        experimental_data, n_points=30
    )
    exp_points = (z_exp, t_exp, phi_exp)

    # Create training points
    collocation_points, ic_points = create_training_points(device)

    # Initialize PINN
    layers = [2, 50, 50, 50, 1]  # Input: (z, t), Output: concentration
    network = SedimentationPINN(layers)

    # Physical parameters
    params = {
        "rho_f": 891.4,
        "rho_s": 2709.0,
        "M": 30.13,
        "n": 0.21,
        "d_p": 40.8e-6,
        "phi": 0.8,
        "phi_max": 0.2,
        "phi_ref": 0.145,
        "k0": 47.6,
        "Lambda": 0.62,
        "beta": 0.05,
        "P_ref": 63.64,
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
        lambda_phys=1.0,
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
            "height_cm": height,
            "height_m": height_m,
            "time": time_days,
            "concentration": conc_pred.cpu().numpy().flatten(),
        }

    # Compute comprehensive metrics
    print("\nComputing evaluation metrics...")
    metrics_calculator = MetricsCalculator()

    # Overall metrics (all data combined)
    all_exp = []
    all_pinn = []
    metrics_by_height = []

    for height in [0.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]:
        exp_conc = experimental_data[height]["concentration"]
        pinn_conc = pinn_predictions[height]["concentration"]

        all_exp.extend(exp_conc)
        all_pinn.extend(pinn_conc)

        # Metrics for this height
        height_metrics = metrics_calculator.compute_metrics(exp_conc, pinn_conc)
        height_metrics["height_cm"] = height
        height_metrics["height_m"] = height * 0.01
        metrics_by_height.append(height_metrics)

    # Overall metrics
    overall_metrics = metrics_calculator.compute_metrics(all_exp, all_pinn)
    overall_metrics["description"] = "Overall metrics across all heights and times"

    # Print results
    print("\n" + "=" * 80)
    print("COMPREHENSIVE MODEL EVALUATION METRICS")
    print("=" * 80)

    print(f"\nOVERALL METRICS (All Heights):")
    print(f"MSE:      {overall_metrics['MSE']:.6e}")
    print(f"RMSE:     {overall_metrics['RMSE']:.6f}")
    print(f"MAE:      {overall_metrics['MAE']:.6f}")
    print(f"R²:       {overall_metrics['R2']:.6f}")
    print(f"Accuracy: {overall_metrics['Accuracy']:.4f}")

    print(f"\nMETRICS BY HEIGHT:")
    print(
        f"{'Height (cm)':<12} {'MSE':<12} {'RMSE':<10} {'MAE':<10} {'R²':<8} {'Accuracy':<10}"
    )
    print("-" * 70)
    for metrics in metrics_by_height:
        print(
            f"{metrics['height_cm']:<12} {metrics['MSE']:.4e} {metrics['RMSE']:.6f} {metrics['MAE']:.6f} {metrics['R2']:.4f} {metrics['Accuracy']:.4f}"
        )

    # Save all data and metrics
    print(f"\nSaving results to files...")
    output_dir = DataSaver.save_solutions(
        experimental_data,
        pinn_predictions,
        {"overall": overall_metrics, "by_height": metrics_by_height},
    )

    # Visualize results
    visualizer = SedimentationVisualizer()

    # Plot training losses
    visualizer.plot_training_losses(losses, f"{output_dir}/training_losses.png")

    # Plot combined comparison
    visualizer.plot_combined_comparison(
        experimental_data, pinn_predictions, f"{output_dir}/combined_comparison.png"
    )

    # Plot metrics summary
    visualizer.plot_metrics_summary(
        metrics_by_height, f"{output_dir}/metrics_summary.png"
    )

    print(f"\nAll results saved to '{output_dir}' directory:")
    print(f"  - Reference solution: {output_dir}/reference_solution.json")
    print(f"  - PINN solution: {output_dir}/pinn_solution.json")
    print(f"  - Evaluation metrics: {output_dir}/evaluation_metrics.json")
    print(f"  - Combined data CSV: {output_dir}/all_data_comparison.csv")
    print(f"  - Metrics by height CSV: {output_dir}/metrics_by_height.csv")
    print(f"  - Visualization plots")

    return (
        solver,
        experimental_data,
        pinn_predictions,
        losses,
        overall_metrics,
        metrics_by_height,
    )


# if _name_ == "_main_":
#     solver, experimental_data, pinn_predictions, losses, overall_metrics, metrics_by_height = main()
