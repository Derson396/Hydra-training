from __future__ import annotations

import argparse
import csv
import itertools
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from check_training_status import InspectionResult, inspect_run, write_status_file


@dataclass(frozen=True)
class SweepCombination:
    batch_size: int
    majority_loss: float
    encoder_loss_weight: float
    decoder_loss_weight: float
    adversarial_loss_weight: float
    early_stop_patience: int
    early_stop_min_delta: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a Hydra training hyperparameter search without modifying main.py, "
            "reusing existing runs when possible."
        )
    )

    parser.add_argument("--runs-folder", type=str, default="./runs")
    parser.add_argument("--output-root", type=str, default="./automation_outputs")
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--execute", action="store_true", help="Execute training runs.", default=True)
    parser.add_argument("--plan-only", action="store_false", dest="execute", help="Do not run training; only generate the plan.")
    parser.add_argument("--stop-on-error", action="store_true", help="Stop the sweep if any training run fails.")
    parser.add_argument("--max-combinations", type=int, default=0, help="Limit the number of processed combinations.")

    parser.add_argument("--data-dir", type=str, default="./coco")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--message", type=int, default=64)
    parser.add_argument("--name-prefix", type=str, default="64bit_blocks_256_search")
    parser.add_argument("--use-vgg", default=False,action="store_true")
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--enable-fp16", action="store_true")

    parser.add_argument("--batch-size-values", nargs="+", type=int, default=[16])
    parser.add_argument("--majority-loss-values", nargs="+", type=float, default=[0.25, 1.0, 1.5])
    parser.add_argument("--encoder-loss-weight-values", nargs="+", type=float, default=[0.20, 0.25])
    parser.add_argument("--decoder-loss-weight-values", nargs="+", type=float, default=[1.0])
    parser.add_argument("--adversarial-loss-weight-values", nargs="+", type=float, default=[1e-3, 2e-4])
    parser.add_argument("--early-stop-patience-values", nargs="+", type=int, default=[14])
    parser.add_argument("--early-stop-min-delta-values", nargs="+", type=float, default=[0.001])

    return parser.parse_args()


def unique_preserve_order(values: list[object]) -> list[object]:
    result = []
    seen = set()
    for value in values:
        key = repr(value)
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result


def sanitize_float(value: float) -> str:
    text = format(value, ".10g")
    text = text.replace("-", "m").replace(".", "p").replace("+", "")
    return text


def variant_suffix(args: argparse.Namespace) -> str:
    suffix_parts = []
    if args.use_vgg:
        suffix_parts.append("vgg1")
    return "" if not suffix_parts else "__" + "__".join(suffix_parts)


def build_sweep_label(args: argparse.Namespace) -> str:
    return f"{args.name_prefix}{variant_suffix(args)}"


def build_experiment_name(args: argparse.Namespace, combination: SweepCombination) -> str:
    return (
        f"{build_sweep_label(args)}"
        f"__bs{combination.batch_size}"
        f"__maj{sanitize_float(combination.majority_loss)}"
        f"__enc{sanitize_float(combination.encoder_loss_weight)}"
        f"__dec{sanitize_float(combination.decoder_loss_weight)}"
        f"__adv{sanitize_float(combination.adversarial_loss_weight)}"
        f"__pat{combination.early_stop_patience}"
        f"__delta{sanitize_float(combination.early_stop_min_delta)}"
    )


def build_combinations(args: argparse.Namespace) -> list[SweepCombination]:
    combinations = []
    for values in itertools.product(
        unique_preserve_order(args.batch_size_values),
        unique_preserve_order(args.majority_loss_values),
        unique_preserve_order(args.encoder_loss_weight_values),
        unique_preserve_order(args.decoder_loss_weight_values),
        unique_preserve_order(args.adversarial_loss_weight_values),
        unique_preserve_order(args.early_stop_patience_values),
        unique_preserve_order(args.early_stop_min_delta_values),
    ):
        combinations.append(SweepCombination(*values))

    if args.max_combinations and args.max_combinations > 0:
        combinations = combinations[: args.max_combinations]

    return combinations


def build_new_args(args: argparse.Namespace, combination: SweepCombination) -> list[str]:
    command_args = [
        "--data-dir",
        args.data_dir,
        "--batch-size",
        str(combination.batch_size),
        "--epochs",
        str(args.epochs),
        "--size",
        str(args.size),
        "--block-size",
        str(args.block_size),
        "--message",
        str(args.message),
        "--majority-loss",
        str(combination.majority_loss),
        "--encoder-loss-weight",
        str(combination.encoder_loss_weight),
        "--decoder-loss-weight",
        str(combination.decoder_loss_weight),
        "--adversarial-loss-weight",
        str(combination.adversarial_loss_weight),
        "--early-stop-patience",
        str(combination.early_stop_patience),
        "--early-stop-min-delta",
        str(combination.early_stop_min_delta),
    ]

    if args.tensorboard:
        command_args.append("--tensorboard")
    if args.use_vgg:
        command_args.append("--use-vgg")
    if args.enable_fp16:
        command_args.append("--enable-fp16")

    return command_args


def build_inspection_args(
    args: argparse.Namespace,
    experiment_name: str,
    combination: SweepCombination,
    status_file: Path,
) -> SimpleNamespace:
    return SimpleNamespace(
        name=experiment_name,
        run_folder=None,
        runs_folder=args.runs_folder,
        output_root=args.output_root,
        status_file=str(status_file),
        execute=True,
        python=args.python,
        new_args=build_new_args(args, combination),
        continue_epochs=args.epochs,
        continue_data_dir=args.data_dir,
        continue_early_stop_patience=combination.early_stop_patience,
        continue_early_stop_min_delta=combination.early_stop_min_delta,
    )


def run_command(command: list[str]) -> int:
    print("Executing: " + subprocess.list2cmdline(command))
    completed = subprocess.run(command, check=False)
    return completed.returncode


def read_best_metric(run_folder: Path | None) -> dict[str, object]:
    if run_folder is None:
        return {}

    best_file = run_folder / "best_checkpoint.json"
    if best_file.exists():
        try:
            data = json.loads(best_file.read_text(encoding="utf-8"))
            return {
                "metric_source": "best_checkpoint.json",
                "best_bitwise_error": float(data["best_bitwise_error"]),
                "best_epoch": int(data["best_epoch"]),
                "checkpoint": data.get("checkpoint", ""),
            }
        except Exception:
            pass

    validation_file = run_folder / "validation.csv"
    if not validation_file.exists():
        return {}

    best_error = None
    best_epoch = None
    try:
        with validation_file.open("r", encoding="utf-8", newline="") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                if "bitwise-error" not in row or "epoch" not in row:
                    continue
                current_error = float(row["bitwise-error"])
                current_epoch = int(float(row["epoch"]))
                if best_error is None or current_error < best_error:
                    best_error = current_error
                    best_epoch = current_epoch
    except Exception:
        return {}

    if best_error is None:
        return {}

    return {
        "metric_source": "validation.csv",
        "best_bitwise_error": best_error,
        "best_epoch": best_epoch,
        "checkpoint": "",
    }


def result_row(
    combination: SweepCombination,
    experiment_name: str,
    inspection_result: InspectionResult,
    metric_data: dict[str, object],
    execution_return_code: int | None,
) -> dict[str, object]:
    row = {
        "experiment_name": experiment_name,
        "status": inspection_result.status,
        "summary": inspection_result.summary,
        "run_folder": str(inspection_result.run_folder) if inspection_result.run_folder else "",
        "target_epochs": inspection_result.target_epochs or "",
        "last_checkpoint_epoch": inspection_result.last_checkpoint_epoch or "",
        "next_epoch": inspection_result.next_epoch or "",
        "early_stop_epoch": inspection_result.early_stop_epoch or "",
        "best_metric_epoch": metric_data.get("best_epoch", ""),
        "best_bitwise_error": metric_data.get("best_bitwise_error", ""),
        "metric_source": metric_data.get("metric_source", ""),
        "checkpoint": metric_data.get("checkpoint", ""),
        "suggested_command": (
            subprocess.list2cmdline(inspection_result.suggested_command)
            if inspection_result.suggested_command
            else ""
        ),
        "batch_size": combination.batch_size,
        "majority_loss": combination.majority_loss,
        "encoder_loss_weight": combination.encoder_loss_weight,
        "decoder_loss_weight": combination.decoder_loss_weight,
        "adversarial_loss_weight": combination.adversarial_loss_weight,
        "early_stop_patience": combination.early_stop_patience,
        "early_stop_min_delta": combination.early_stop_min_delta,
        "return_code": "" if execution_return_code is None else execution_return_code,
    }
    return row


def write_results(
    rows: list[dict[str, object]],
    results_csv: Path,
    leaderboard_csv: Path,
    summary_txt: Path,
    args: argparse.Namespace,
) -> None:
    results_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "experiment_name",
        "status",
        "summary",
        "run_folder",
        "target_epochs",
        "last_checkpoint_epoch",
        "next_epoch",
        "early_stop_epoch",
        "best_metric_epoch",
        "best_bitwise_error",
        "metric_source",
        "checkpoint",
        "suggested_command",
        "batch_size",
        "majority_loss",
        "encoder_loss_weight",
        "decoder_loss_weight",
        "adversarial_loss_weight",
        "early_stop_patience",
        "early_stop_min_delta",
        "return_code",
    ]

    with results_csv.open("w", encoding="utf-8", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    ranked_rows = [
        row for row in rows if row.get("best_bitwise_error", "") not in ("", None)
    ]
    ranked_rows.sort(key=lambda row: float(row["best_bitwise_error"]))
    new_rows = [row for row in rows if row.get("status") == "NEW"]
    continue_rows = [row for row in rows if row.get("status") == "CAN_CONTINUE"]
    finished_rows = [row for row in rows if row.get("status") == "FINISHED"]
    no_checkpoint_rows = [row for row in rows if row.get("status") == "NO_CHECKPOINT"]

    with leaderboard_csv.open("w", encoding="utf-8", newline="") as csvfile:
        fieldnames_with_rank = ["rank", *fieldnames]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames_with_rank)
        writer.writeheader()
        for index, row in enumerate(ranked_rows, start=1):
            writer.writerow({"rank": index, **row})

    lines = [
        "Hydra Training Sweep Summary",
        f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "Fixed defaults",
        f"Name prefix: {args.name_prefix}",
        f"Sweep label: {build_sweep_label(args)}",
        f"Data dir: {args.data_dir}",
        f"Epochs: {args.epochs}",
        f"Size: {args.size}",
        f"Block size: {args.block_size}",
        f"Message: {args.message}",
        f"Use VGG: {'yes' if args.use_vgg else 'no'}",
        f"Execute mode: {'yes' if args.execute else 'no'}",
        "",
        "Grid",
        f"Batch sizes: {', '.join(map(str, args.batch_size_values))}",
        f"Majority loss: {', '.join(map(str, args.majority_loss_values))}",
        f"Encoder loss weight: {', '.join(map(str, args.encoder_loss_weight_values))}",
        f"Decoder loss weight: {', '.join(map(str, args.decoder_loss_weight_values))}",
        f"Adversarial loss weight: {', '.join(map(str, args.adversarial_loss_weight_values))}",
        f"Early stop patience: {', '.join(map(str, args.early_stop_patience_values))}",
        f"Early stop min delta: {', '.join(map(str, args.early_stop_min_delta_values))}",
        "",
        "Counts",
        f"Total combinations: {len(rows)}",
        f"Ranked combinations: {len(ranked_rows)}",
        f"New combinations: {len(new_rows)}",
        f"Continue combinations: {len(continue_rows)}",
        f"Finished combinations: {len(finished_rows)}",
        f"No checkpoint combinations: {len(no_checkpoint_rows)}",
        "",
        "Files",
        f"Results CSV: {results_csv}",
        f"Leaderboard CSV: {leaderboard_csv}",
        f"Status folder: {results_csv.parent / 'status'}",
    ]

    if ranked_rows:
        best = ranked_rows[0]
        lines.extend(
            [
                "",
                "Best model",
                f"Experiment name: {best['experiment_name']}",
                f"Status: {best['status']}",
                f"Run folder: {best['run_folder']}",
                f"Best bitwise error: {best['best_bitwise_error']}",
                f"Best epoch: {best['best_metric_epoch']}",
                f"Metric source: {best['metric_source']}",
                f"Checkpoint: {best['checkpoint'] or '-'}",
            ]
        )
    else:
        lines.extend(["", "Best model", "Experiment name: -"])
        if new_rows or continue_rows:
            lines.extend(
                [
                    "",
                    "Pending action",
                    "No metrics are available yet because some combinations still need to start or resume.",
                    f"NEW: {len(new_rows)}",
                    f"CAN_CONTINUE: {len(continue_rows)}",
                ]
            )

    if ranked_rows:
        lines.extend(["", "Top ranking"])
        for row in ranked_rows[:10]:
            lines.append(
                f"- {row['experiment_name']} | bitwise-error={row['best_bitwise_error']} | "
                f"epoch={row['best_metric_epoch']} | status={row['status']}"
            )

    summary_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


def process_combination(
    args: argparse.Namespace,
    combination: SweepCombination,
    output_dir: Path,
) -> tuple[dict[str, object], int | None]:
    experiment_name = build_experiment_name(args, combination)
    status_file = output_dir / "status" / f"{experiment_name}.txt"
    inspection_args = build_inspection_args(args, experiment_name, combination, status_file)

    inspection_result = inspect_run(inspection_args)
    write_status_file(inspection_result)
    print(f"[{experiment_name}] {inspection_result.status}: {inspection_result.summary}")
    if inspection_result.suggested_command:
        print(
            f"[{experiment_name}] suggested_command="
            + subprocess.list2cmdline(inspection_result.suggested_command)
        )

    execution_return_code = None
    if args.execute and not inspection_result.finished:
        if inspection_result.suggested_command is None:
            print(f"[{experiment_name}] No executable command was generated.")
        else:
            execution_return_code = run_command(inspection_result.suggested_command)
            inspection_result = inspect_run(inspection_args)
            write_status_file(inspection_result)
            print(f"[{experiment_name}] Pos-execucao: {inspection_result.status}: {inspection_result.summary}")

    metric_data = read_best_metric(inspection_result.run_folder)
    row = result_row(combination, experiment_name, inspection_result, metric_data, execution_return_code)
    return row, execution_return_code


def main() -> int:
    args = parse_args()
    combinations = build_combinations(args)

    output_dir = (Path(args.output_root) / "sweeps" / build_sweep_label(args)).resolve()
    results_csv = output_dir / "results.csv"
    leaderboard_csv = output_dir / "leaderboard.csv"
    summary_txt = output_dir / "summary.txt"

    print(f"Planned combinations: {len(combinations)}")
    print(f"results_csv={results_csv}")
    print(f"leaderboard_csv={leaderboard_csv}")
    print(f"summary_txt={summary_txt}")

    rows: list[dict[str, object]] = []
    final_return_code = 0

    for index, combination in enumerate(combinations, start=1):
        experiment_name = build_experiment_name(args, combination)
        print(f"[{index}/{len(combinations)}] {experiment_name}")
        row, execution_return_code = process_combination(args, combination, output_dir)
        rows.append(row)

        if execution_return_code not in (None, 0):
            final_return_code = execution_return_code
            if args.stop_on_error:
                break

    write_results(rows, results_csv, leaderboard_csv, summary_txt, args)

    ranked_rows = [row for row in rows if row.get("best_bitwise_error", "") not in ("", None)]
    ranked_rows.sort(key=lambda row: float(row["best_bitwise_error"]))
    new_count = sum(1 for row in rows if row.get("status") == "NEW")
    continue_count = sum(1 for row in rows if row.get("status") == "CAN_CONTINUE")

    if ranked_rows:
        best = ranked_rows[0]
        print(
            "Best model so far: "
            f"{best['experiment_name']} with bitwise-error={best['best_bitwise_error']} "
            f"at epoch {best['best_metric_epoch']}"
        )
    else:
        if new_count or continue_count:
            print(
                "No metrics are available yet. "
                f"NEW={new_count}, CAN_CONTINUE={continue_count}. "
                f"See {summary_txt} for the summary and use --execute to start or resume training."
            )
        else:
            print("No model with available metrics was found.")

    return final_return_code


if __name__ == "__main__":
    raise SystemExit(main())
