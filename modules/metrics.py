import json

import numpy as np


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
