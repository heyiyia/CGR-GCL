import subprocess
import json
import numpy as np
import os
import pandas as pd

configs = [
    # ("mPowerTapping_experiment", "mPowerTapping"),
    ("mPowerWalking_experiment", "mPowerWalking"),
    # ("mPowerWalkingRest_experiment", "mPowerWalkingRest"),
    # ("mPowerWalkingReturn_experiment", "mPowerWalkingReturn")
]

# 5个随机种子
seeds = [42, 3407, 2023, 1024, 0]
# seeds = [42, 3407]

# 训练模式
training_modes = [
    # "ssl",
    # "ft_1p",
    "ft_10p"
]

logs_save_dir = "experiments_logs-woRM"


def summarize_metrics(logs_save_dir, exp, training_mode, seeds):
    all_metrics = []

    for seed in seeds:
        exp_dir = os.path.join(
            logs_save_dir, exp, f"{training_mode}_seed_{seed}"
        )
        metrics_path = os.path.join(exp_dir, "metrics.json")

        if os.path.exists(metrics_path):
            with open(metrics_path, "r", encoding="utf-8") as f:
                all_metrics.append(json.load(f))
        else:
            print(f"Metrics file not found: {metrics_path}")

    if len(all_metrics) == 0:
        print(f"No metrics found for {exp} | {training_mode}")
        return None

    metric_names = all_metrics[0].keys()
    summary = {}

    for name in metric_names:
        values = [m[name] for m in all_metrics]
        summary[name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        }

    summary_path = os.path.join(
        logs_save_dir, exp, f"{training_mode}_summary.json"
    )
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    return summary


if __name__ == "__main__":
    all_results_rows = []

    for exp, dataset in configs:
        print(f"\n==================== {dataset} ====================")

        dataset_failed = False
        dataset_modes_to_summarize = []

        for training_mode in training_modes:
            mode_failed = False

            for seed in seeds:
                if training_mode == "ssl" and seed != seeds[0]:
                    continue

                command = [
                    "python", "main.py",
                    "--experiment_description", exp,
                    "--seed", str(seed),
                    "--dataset", dataset,
                    "--training_mode", training_mode
                ]

                print("Running:", " ".join(command))
                result = subprocess.run(command, capture_output=True, text=True)

                print(result.stdout)

                if result.stderr:
                    print(result.stderr)

                if result.returncode != 0:
                    print(f"Failed: dataset={dataset}, mode={training_mode}, seed={seed}")
                    mode_failed = True
                    dataset_failed = True
                    break

            # ssl 不需要汇总求均值，只汇总 ft 阶段的
            if not mode_failed and training_mode != "ssl":
                dataset_modes_to_summarize.append(training_mode)

            if mode_failed:
                print(f"Stop current dataset because mode {training_mode} failed.")
                break

        if dataset_failed:
            break

        print(f"\n========== Final Summary for {dataset} ==========")

        for training_mode in dataset_modes_to_summarize:
            summary = summarize_metrics(logs_save_dir, exp, training_mode, seeds)

            if summary is not None:
                print(f"\n[{dataset} | {training_mode}]")
                for name, stats in summary.items():
                    print(f"{name}: {stats['mean']:.4f} ± {stats['std']:.4f}")

                row = {
                    "Dataset": dataset,
                    "Experiment": exp,
                    "Training Mode": training_mode
                }

                for metric_name, stats in summary.items():
                    row[f"{metric_name} (mean±std)"] = f"{stats['mean']:.4f} ± {stats['std']:.4f}"

                all_results_rows.append(row)

        print(f"\n========== Finished {dataset} ==========\n")

    if len(all_results_rows) > 0:
        final_df = pd.DataFrame(all_results_rows)
        os.makedirs(logs_save_dir, exist_ok=True)
        csv_path = os.path.join(logs_save_dir, "Summary_ResultsWalking.csv")
        final_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        print("\n" + "=" * 50)
        print("All dataset summaries have been saved successfully:")
        print(csv_path)
        print("=" * 50 + "\n")
    else:
        print("No results collected. CSV not generated.")