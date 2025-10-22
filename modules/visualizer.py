import matplotlib.pyplot as plt


class SedimentationVisualizer:
    def __init__(self):
        self.set_plot_style()

    def set_plot_style(self):
        """Set the plotting style"""
        plt.rcParams["font.family"] = "serif"
        plt.rcParams["font.size"] = 12
        plt.rcParams["axes.linewidth"] = 1.2
        plt.rcParams["lines.linewidth"] = 2.0

    def plot_training_losses(self, losses, save_path=None):
        """Plot training losses"""
        fig, ax = plt.subplots(figsize=(10, 6))

        epochs = range(len(losses["total"]))

        ax.semilogy(epochs, losses["total"], "b-", label="Total Loss", linewidth=2)
        ax.semilogy(epochs, losses["physics"], "r-", label="Physics Loss", linewidth=2)
        ax.semilogy(epochs, losses["ic"], "g-", label="IC Loss", linewidth=2)
        if any(loss > 0 for loss in losses["exp"]):
            ax.semilogy(epochs, losses["exp"], "m-", label="Exp Loss", linewidth=2)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("PINN Training Losses")
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Training losses plot saved to {save_path}")

        plt.show()

    def plot_combined_comparison(
        self, experimental_data, pinn_predictions, save_path=None
    ):
        """Plot combined experimental data and PINN predictions in one graph"""
        fig, ax = plt.subplots(figsize=(12, 8))

        heights = [0.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
        colors = ["gray", "blue", "pink", "red", "cyan", "green", "purple"]
        line_styles = {"experimental": "-", "pinn": "--"}

        # Plot both experimental data and PINN predictions for each height
        for height, color in zip(heights, colors):
            if height in experimental_data and height in pinn_predictions:
                # Experimental data (solid lines)
                exp_data = experimental_data[height]
                ax.plot(
                    exp_data["time"],
                    exp_data["concentration"],
                    color=color,
                    linestyle=line_styles["experimental"],
                    linewidth=2.5,
                    label=f"{height} cm (Exp)",
                )

                # PINN predictions (dashed lines)
                pinn_data = pinn_predictions[height]
                ax.plot(
                    pinn_data["time"],
                    pinn_data["concentration"],
                    color=color,
                    linestyle=line_styles["pinn"],
                    linewidth=2.0,
                    label=f"{height} cm (PINN)",
                )

        # Customize the plot
        ax.set_xlabel("Time [Days]", fontsize=14, fontweight="bold")
        ax.set_ylabel("Concentration", fontsize=14, fontweight="bold")
        ax.set_ylim(0.125, 0.205)
        ax.set_yticks([0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20])
        ax.set_xlim(-10, 410)
        ax.set_xticks([0, 50, 100, 150, 200, 250, 300, 350, 400])
        ax.grid(True, alpha=0.3)
        ax.set_title(
            "Sedimentation: Experimental Data vs PINN Predictions",
            fontsize=16,
            fontweight="bold",
            pad=20,
        )

        # Create custom legend
        from matplotlib.lines import Line2D

        legend_elements = [
            Line2D(
                [0],
                [0],
                color="black",
                linestyle=line_styles["experimental"],
                linewidth=2,
                label="Experimental Data",
            ),
            Line2D(
                [0],
                [0],
                color="black",
                linestyle=line_styles["pinn"],
                linewidth=2,
                label="PINN Prediction",
            ),
        ]

        # Add line style legend
        ax.legend(
            handles=legend_elements,
            loc="upper left",
            frameon=True,
            fancybox=True,
            shadow=True,
            fontsize=10,
        )

        # Add height information in the plot
        ax.text(
            0.02,
            0.98,
            "Heights from bottom:",
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Combined plot saved to {save_path}")

        plt.show()

    def plot_side_by_side_comparison(
        self, experimental_data, pinn_predictions, save_path=None
    ):
        """Plot side-by-side comparison (original two-panel version)"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        heights = [0.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
        colors = ["gray", "blue", "pink", "red", "cyan", "green", "purple"]

        # Plot 1: Experimental data
        for height, color in zip(heights, colors):
            if height in experimental_data:
                data = experimental_data[height]
                ax1.plot(
                    data["time"],
                    data["concentration"],
                    color=color,
                    label=f"{height} cm",
                    linewidth=2,
                )

        ax1.set_xlabel("Time [Days]", fontsize=14, fontweight="bold")
        ax1.set_ylabel("Concentration", fontsize=14, fontweight="bold")
        ax1.set_ylim(0.125, 0.205)
        ax1.set_yticks([0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20])
        ax1.set_xlim(-10, 410)
        ax1.grid(True, alpha=0.3)
        ax1.set_title("Experimental Data (Reference)", fontsize=14, fontweight="bold")
        ax1.legend(loc="lower right", ncol=2, fontsize=9)

        # Plot 2: PINN predictions
        for height, color in zip(heights, colors):
            if height in pinn_predictions:
                data = pinn_predictions[height]
                ax2.plot(
                    data["time"],
                    data["concentration"],
                    color=color,
                    label=f"{height} cm",
                    linewidth=2,
                )

        ax2.set_xlabel("Time [Days]", fontsize=14, fontweight="bold")
        ax2.set_ylabel("Concentration", fontsize=14, fontweight="bold")
        ax2.set_ylim(0.125, 0.205)
        ax2.set_yticks([0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20])
        ax2.set_xlim(-10, 410)
        ax2.grid(True, alpha=0.3)
        ax2.set_title("PINN Predictions", fontsize=14, fontweight="bold")
        ax2.legend(loc="lower right", ncol=2, fontsize=9)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Side-by-side plot saved to {save_path}")

        plt.show()

    def plot_metrics_summary(self, metrics_by_height, save_path=None):
        """Plot metrics summary across different heights"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        heights = [data["height_cm"] for data in metrics_by_height]

        metrics_to_plot = [
            ("MSE", "MSE", "lower right"),
            ("RMSE", "RMSE", "upper right"),
            ("MAE", "MAE", "upper right"),
            ("R2", "R² Score", "lower left"),
            ("Accuracy", "Accuracy", "lower right"),
        ]

        for idx, (metric_key, metric_name, legend_loc) in enumerate(metrics_to_plot):
            if idx < len(axes):
                metric_values = [data[metric_key] for data in metrics_by_height]

                axes[idx].bar(heights, metric_values, color="skyblue", alpha=0.7)
                axes[idx].set_xlabel("Height (cm)")
                axes[idx].set_ylabel(metric_name)
                axes[idx].set_title(f"{metric_name} by Height")
                axes[idx].grid(True, alpha=0.3)

                # Add value labels on bars
                for i, v in enumerate(metric_values):
                    axes[idx].text(
                        heights[i], v, f"{v:.4f}", ha="center", va="bottom", fontsize=8
                    )

        # Remove empty subplot if any
        for idx in range(len(metrics_to_plot), len(axes)):
            fig.delaxes(axes[idx])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Metrics summary plot saved to {save_path}")

        plt.show()
