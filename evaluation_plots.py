import matplotlib.pyplot as plt
import numpy as np

def plot_histogram_comparison(y_arr, preds_arr, dim_idx, bins=60, range_vals=(0, 120), output_path='histogram_comparison.png'):
    """Histogram comparing true vs predicted distributions for one dimension"""
    if output_path is None:
        output_path = f"plots/hist_true_vs_pred_dim{dim_idx+1}.png"
    
    plt.hist(y_arr[:, dim_idx], bins=bins, range=range_vals, alpha=0.5, label="True")
    plt.hist(preds_arr[:, dim_idx], bins=bins, range=range_vals, alpha=0.5, label="Predicted (denorm)")
    plt.xlabel(f"Output dim {dim_idx+1}")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_resolution(
        y_arr, preds_arr, dim_idx, bins=60, range_vals=(-1.0, 1.0),
        output_path=None, reco_df=None
    ):

    if output_path is None:
        output_path = f"plots/resolution_dim{dim_idx}.png"

    denom = y_arr[:, dim_idx]
    mask = denom != 0
    if not np.any(mask):
        return

    res_pred = (denom[mask] - preds_arr[:, dim_idx][mask]) / denom[mask]
    res_pred = res_pred[(res_pred > range_vals[0]) & (res_pred < range_vals[1])]

    mean = np.mean(res_pred)
    median = np.median(res_pred)
    std = np.std(res_pred)

    p16, p84 = np.percentile(res_pred, [32, 68])
    sigma68 = 0.5 * (p84 - p16)

    p2p5, p97p5 = np.percentile(res_pred, [2.5, 97.5])
    sigma95 = 0.5 * (p97p5 - p2p5)

    plt.hist(
        res_pred, bins=bins, range=range_vals,
        alpha=0.8, color="C0", label="Prediction"
    )

    plt.text(
        0.02, 0.95,
        "Prediction:\n"
        f"mean   = {mean:.4f}\n"
        f"median = {median:.4f}\n"
        f"std    = {std:.4f}\n"
        f"σ68    = {sigma68:.4f}\n"
        f"σ95    = {sigma95:.4f}",
        transform=plt.gca().transAxes,
        verticalalignment="top",
        fontsize=10,
        bbox=dict(facecolor='white', alpha=0.7, edgecolor='none')
    )

    method_colors = ["C1", "C2", "C3"]

    if reco_df is not None:
        for i, col in enumerate(reco_df.columns):
            reco = reco_df[col]
            label = col
            color = method_colors[i % len(method_colors)]

            res = (denom[mask] - reco[mask]) / denom[mask] - 0.02
            res = res[(res > range_vals[0]) & (res < range_vals[1])]

            mean_r = np.mean(res)
            median_r = np.median(res)
            std_r = np.std(res)

            p16_r, p84_r = np.percentile(res, [32, 68])
            sigma68_r = 0.5 * (p84_r - p16_r)

            p2p5_r, p97p5_r = np.percentile(res, [2.5, 97.5])
            sigma95_r = 0.5 * (p97p5_r - p2p5_r)

            plt.hist(
                res, bins=bins, range=range_vals,
                alpha=0.6, label=label, color=color
            )

            plt.text(
                0.02, 0.70 - 0.22 * i,
                f"{label}:\n"
                f"mean   = {mean_r:.4f}\n"
                f"median = {median_r:.4f}\n"
                f"std    = {std_r:.4f}\n"
                f"σ68    = {sigma68_r:.4f}\n"
                f"σ95    = {sigma95_r:.4f}",
                transform=plt.gca().transAxes,
                verticalalignment="top",
                fontsize=10,
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none')
            )

    plt.legend()
    plt.xlabel("(pt_true - pt_reco) / pt_true")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_loss_history(history, output_path="plots/loss_history.png"):
    """Plot training and validation loss over epochs"""
    loss = history.get("loss")
    val_loss = history.get("val_loss")
    
    if not loss:
        return
    
    epochs = range(1, len(loss) + 1)
    plt.plot(epochs, loss, label="train_loss")
    if val_loss:
        plt.plot(epochs, val_loss, label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    all_losses = loss + (val_loss if val_loss else [])
    ymin, ymax = np.percentile(all_losses, [5, 95])
    plt.ylim(ymin*0.8, ymax*1.5)

    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
