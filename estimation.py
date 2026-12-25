import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


def save_results(output_dir, metrics, trials, test_predictions, future_predictions):
    sns.set_theme(style="whitegrid")
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    trials.to_csv(output_dir / "search_history.csv", index=False)
    test_predictions.to_csv(output_dir / "test_predictions.csv")
    future_predictions.to_csv(output_dir / "forecast.csv")

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    sns.lineplot(
        data=trials, x="attempt", y="best_rmse", hue="method", drawstyle="steps-post", ax=ax
    )
    ax.set(title="Search convergence", xlabel="Evaluated configurations", ylabel="Best CV RMSE (units)")
    fig.savefig(output_dir / "convergence.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    sns.lineplot(
        data=test_predictions.rename_axis("date").reset_index().melt("date", var_name="series"),
        x="date", y="value", hue="series", style="series", ax=ax,
    )
    ax.set(title=f"{len(test_predictions)}-day holdout forecast", xlabel="Date", ylabel="Units sold")
    fig.autofmt_xdate()
    fig.savefig(output_dir / "forecast.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 2.5), layout="constrained")
    ax.set_title("Forecast accuracy · lower RMSE is better", loc="left", fontweight="bold")
    ax.axis("off")
    table = ax.table(
        cellText=[
            (row.method, f"{row.cv_rmse:.2f}", f"{row.test_rmse:.2f}")
            for row in metrics.itertuples()
        ],
        colLabels=["Method", "Mean CV RMSE", "Holdout RMSE"],
        cellLoc="center",
        bbox=(0, 0.02, 1, 0.82),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#d8e1eb")
        cell.set_facecolor("#e6eef7" if row == 0 else "#f7f9fc")
        if row == 0:
            cell.set_text_props(weight="bold")
    fig.savefig(output_dir / "metrics.png", dpi=180)
    plt.close(fig)


def save_bias_comparison(output_dir, metrics, trials, test, future):
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    trials.to_csv(output_dir / "candidates.csv", index=False)
    test.to_csv(output_dir / "test_predictions.csv")
    future.to_csv(output_dir / "forecast.csv")

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    style = {
        "Actual": ("#23364d", "-"),
        "Original LightGBM": ("#c3612d", "--"),
        "Blended": ("#147e77", "-"),
        "Weekday mean": ("#8796a9", ":"),
    }
    for column, (color, line) in style.items():
        ax.plot(test.index, test[column], color=color, linestyle=line, linewidth=1.8, label=column)
    ax.set(title="Observed sales and bias adjustment on the holdout", xlabel="Date", ylabel="Units sold")
    ax.legend()
    fig.autofmt_xdate()
    fig.savefig(output_dir / "comparison.png", dpi=180)
    plt.close(fig)
