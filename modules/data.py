import json
import os

import numpy as np
import pandas as pd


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

        return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2, "Accuracy": accuracy}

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

        with open(filename, "w") as f:
            json.dump(metrics_serializable, f, indent=4)

        print(f"Metrics saved to {filename}")


class DataSaver:
    """Class to save PINN solutions and reference data"""

    @staticmethod
    def save_solutions(
        experimental_data, pinn_predictions, metrics, output_dir="results"
    ):
        """Save all solutions and metrics to files"""

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Save experimental data (reference solution)
        ref_data = {}
        for height, data in experimental_data.items():
            ref_data[f"height_{height}cm"] = {
                "time_days": data["time"].tolist(),
                "concentration": data["concentration"].tolist(),
                "height_cm": height,
                "height_m": data["height_m"],
            }

        with open(f"{output_dir}/reference_solution.json", "w") as f:
            json.dump(ref_data, f, indent=4)
        print(f"Reference solution saved to {output_dir}/reference_solution.json")

        # Save PINN predictions
        pinn_data = {}
        for height, data in pinn_predictions.items():
            pinn_data[f"height_{height}cm"] = {
                "time_days": data["time"].tolist(),
                "concentration": data["concentration"].tolist(),
                "height_cm": height,
                "height_m": data["height_m"],
            }

        with open(f"{output_dir}/pinn_solution.json", "w") as f:
            json.dump(pinn_data, f, indent=4)
        print(f"PINN solution saved to {output_dir}/pinn_solution.json")

        # Save metrics
        MetricsCalculator.save_metrics_to_file(
            metrics, f"{output_dir}/evaluation_metrics.json"
        )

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

            for i, (t, exp_conc, pinn_conc) in enumerate(
                zip(
                    exp_data["time"],
                    exp_data["concentration"],
                    pinn_data["concentration"],
                )
            ):
                all_data.append(
                    {
                        "height_cm": height,
                        "height_m": height * 0.01,
                        "time_days": t,
                        "concentration_exp": exp_conc,
                        "concentration_pinn": pinn_conc,
                        "error": exp_conc - pinn_conc,
                        "absolute_error": abs(exp_conc - pinn_conc),
                    }
                )

        df = pd.DataFrame(all_data)
        df.to_csv(f"{output_dir}/all_data_comparison.csv", index=False)
        print(f"Combined data saved to {output_dir}/all_data_comparison.csv")

        # Summary statistics by height
        summary_data = []
        for height in experimental_data.keys():
            exp_data = experimental_data[height]
            pinn_data = pinn_predictions[height]

            height_metrics = MetricsCalculator.compute_metrics(
                exp_data["concentration"], pinn_data["concentration"]
            )

            summary_data.append(
                {
                    "height_cm": height,
                    "height_m": height * 0.01,
                    "MSE": height_metrics["MSE"],
                    "RMSE": height_metrics["RMSE"],
                    "MAE": height_metrics["MAE"],
                    "R2": height_metrics["R2"],
                    "Accuracy": height_metrics["Accuracy"],
                }
            )

        df_summary = pd.DataFrame(summary_data)
        df_summary.to_csv(f"{output_dir}/metrics_by_height.csv", index=False)
        print(f"Metrics by height saved to {output_dir}/metrics_by_height.csv")
