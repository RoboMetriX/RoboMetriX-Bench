"""Score valid 20-task evaluations across experiment groups."""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import re
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from robometricx.cli.eef_experiment import ExperimentResults


def numbered_fields(pattern: str, count: int) -> tuple[str, ...]:
    return tuple(pattern.format(i=i) for i in range(1, count + 1))


EXECUTION_FIELDS = {
    "arc_slide_block": ("position_error_cm",),
    "area_select": (),
    "circular_placement": tuple(f"target_{i}_position_error_cm" for i in range(3)),
    "equal_spacing": (
        *(f"target_error_{i}_cm" for i in range(4)),
        *(f"spacing_error_{i}_cm" for i in range(3)),
    ),
    "length_select": (),
    "metric_gap_placement": ("left_gap_error_cm", "right_gap_error_cm", "left_lateral_error_cm", "right_lateral_error_cm"),
    "metric_overhang_push": ("absolute_error_cm",),
    "metric_select": (),
    "open_laptop": ("angle_error_deg",),
    "position_placement": ("radius_error_cm", "angle_error_deg"),
    "pull_drawer": ("position_error_cm",),
    "push_object": ("position_error_cm",),
    "rectangle_formation": tuple(f"bottle_{i}_position_error_cm" for i in range(1, 5)),
    "rod_angle": ("angle_error_deg",),
    "rotate_pointer": ("angle_error_deg",),
    "slide_block": ("position_error_cm",),
    "stack_to_height": ("height_error_cm",),
    "surface_gap_placement": ("gap_error_cm", "rubik_cube_a_lateral_error_cm", "rubik_cube_b_lateral_error_cm"),
    "two_anchor_placement": ("red_error_cm", "blue_error_cm"),
    "volume_select": (),
}
QA = {
    "arc_slide_block": ("center_error_cm", "radius_error_cm"),
    "area_select": numbered_fields("item_{i}_absolute_error_cm2", 10),
    "circular_placement": ("center_position_error_cm",),
    "equal_spacing": ("start_error_cm",),
    "length_select": numbered_fields("lane_{i}_absolute_error_cm", 5),
    "metric_gap_placement": ("reference_error_cm",),
    "metric_overhang_push": ("absolute_error_cm",),
    "metric_select": numbered_fields("cup_{i}_height_error_cm", 5),
    "open_laptop": ("hinge_y_error_cm", "initial_angle_error_deg"),
    "position_placement": ("origin_position_error_cm",),
    "pull_drawer": ("direction_error_deg",),
    "push_object": ("position_error_cm",),
    "rectangle_formation": ("position_error_cm",),
    "rod_angle": ("angle_error_deg",),
    "rotate_pointer": ("position_error_cm",),
    "slide_block": ("q1_error_deg", "q2_error_cm"),
    "stack_to_height": numbered_fields("block_{i}_height_error_cm", 6),
    "surface_gap_placement": ("cube_1_edge_absolute_error_cm", "cube_2_edge_absolute_error_cm", "line_y_env_absolute_error_cm"),
    "two_anchor_placement": ("red_error_cm", "blue_error_cm"),
    "volume_select": numbered_fields("item_{i}_absolute_error_cm3", 5),
}

CATEGORY_TASKS = {
    "GAS": ("area_select", "length_select", "metric_select", "volume_select"),
    "DDC": (
        "slide_block", "pull_drawer", "push_object", "metric_overhang_push",
        "surface_gap_placement", "metric_gap_placement",
    ),
    "ARC": ("rotate_pointer", "rod_angle", "open_laptop"),
    "SPF": (
        "position_placement", "two_anchor_placement", "equal_spacing",
        "rectangle_formation", "circular_placement",
    ),
    "CGM": ("arc_slide_block", "stack_to_height"),
}

SCORING_RULE = {
    "original": "Continuous execution uses the lowest component score. A failed hard constraint makes the episode score 0.\n"
                "Selection scores 100 when the selection is correct and all hard constraints pass, and 0 otherwise.",
    "qa": "QA uses the unweighted mean of queried-quantity scores. Missing numerical answers score 0.",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def csv_text(fields, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return "\ufeff" + stream.getvalue()


def render_images(destination, score_row, error_rows, tasks):
    """Render the same statistics as two readable PNG tables, without changing scoring."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.facecolor": "white"})
    label = f"{score_row['model']} | {score_row['mode'].upper()}"

    def table_image(filename, title, subtitle, headers, rows, widths, footer, score_column=None):
        height = max(5.0, 2.0 + 0.30 * (len(rows) + 1))
        width = 12 if filename == "scores.png" else 20
        fig = plt.figure(figsize=(width, height), dpi=160, facecolor="white")
        fig.text(0.035, 1 - 0.34 / height, title, fontsize=19, weight="bold", color="#142b45", va="top")
        fig.text(0.035, 1 - 0.78 / height, subtitle, fontsize=11, color="#526279", va="top")
        ax = fig.add_axes([0.035, 0.70 / height, 0.93, (height - 1.85) / height])
        ax.axis("off")
        table = ax.table(cellText=rows, colLabels=headers, colWidths=widths, cellLoc="left", bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(11 if filename == "scores.png" else 10)
        for (r, c), cell in table.get_celld().items():
            cell.set_edgecolor("#dce3eb")
            cell.set_linewidth(0.5)
            cell.PAD = 0.07
            if r == 0:
                cell.set_facecolor("#18334f")
                cell.set_text_props(color="white", weight="bold", ha="left")
            else:
                cell.set_facecolor("#f0f4f8" if r % 2 == 0 else "white")
                cell.set_text_props(color="#182c43")
                if c > 0:
                    cell.get_text().set_ha("right" if c != 1 or filename == "scores.png" else "left")
                if score_column is not None and c == score_column:
                    value = float(rows[r - 1][c])
                    cell.set_facecolor(plt.get_cmap("YlGn")(0.12 + 0.68 * value / 100))
                    cell.set_text_props(weight="bold", color="#102d20")
        fig.text(0.035, 0.28 / height, footer, fontsize=9, color="#526279", va="bottom")
        path = destination / filename
        temporary = path.with_suffix(".png.tmp")
        try:
            fig.savefig(temporary, format="png", dpi=160)
            temporary.replace(path)
        finally:
            plt.close(fig)

    table_image(
        "scores.png", f"Task scores - {label}",
        f"200 completed episodes | 20 tasks x 10 seeds | Overall mean: {score_row['overall_mean']:.2f} / 100",
        ["Task", "Score / 100"],
        [[task, f"{score_row[task]:.2f}"] for task in tasks]
        + [[f"{category} MEAN", f"{score_row[f'{category}_mean']:.2f}"] for category in CATEGORY_TASKS]
        + [["OVERALL MEAN", f"{score_row['overall_mean']:.2f}"]],
        [0.76, 0.24],
        "Each error: 100 x max(0, 1 - |error| / cutoff). Each task averages 10 seeds.\n"
        "Category means weight tasks equally; the overall mean weights the five categories equally.\n"
        + SCORING_RULE[score_row["mode"]],
        score_column=1,
    )
    table_image(
        "errors.png", f"Mean absolute errors - {label}",
        "Every error component is listed separately. Units are not mixed; counts show available / 10 seeds.",
        ["Task", "Error metric", "Unit", "Mean abs. error", "Available / 10", "Missing"],
        [[r["task"], r["metric"], r["unit"], f"{r['mean_absolute_error']:.4f}" if isinstance(r["mean_absolute_error"], (int, float)) else "N/A", f"{r['count']} / 10", str(r["missing"])] for r in error_rows],
        [0.23, 0.37, 0.06, 0.13, 0.12, 0.09],
        "Missing errors are excluded from the mean and counted explicitly. N/A is not zero.\n"
        "Selection-task scores appear in scores.png.",
    )


def unit(field):
    return field.rsplit("_", 1)[1]


def error_value(metrics, field):
    value = metrics.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"Non-finite or non-numeric error: {field}={value!r}")
    return abs(value)


def generate(roots: list[Path], output: Path, tolerances: dict[str, float],
             cache: dict[Path, ExperimentResults]) -> str:
    manifest = read(roots[0] / "experiment.json")
    for root in roots:
        if root not in cache:
            cache[root] = ExperimentResults(root, read(root / "experiment.json"))
        else:
            cache[root].refresh()
    results = [cache[root] for root in roots]
    if any(result.completed != result.requested for result in results):
        return "pending"
    tasks = sorted(task for result in results for task in result.rows)
    if len(tasks) != len(set(tasks)):
        raise ValueError(f"Overlapping task groups: {roots}")
    if set(tasks) != set(EXECUTION_FIELDS) or len(tasks) != 20 or manifest["episodes_per_task"] != 10:
        return "pending"
    modes = {result.manifest["configs"][task + "/default.json"]["evaluation"]["mode"]
             for result in results for task in result.rows}
    if len(modes) != 1 or not modes <= {"original", "qa"}:
        raise ValueError(f"Expected one original/qa mode, got {modes}")
    mode = modes.pop()
    fields_by_task = QA if mode == "qa" else EXECUTION_FIELDS
    seeds = set(range(manifest["base_seed"], manifest["base_seed"] + 10))
    rows = {}
    sources = []
    for collected in results:
        for task, completed in collected.rows.items():
            for seed, row in sorted(completed.items()):
                path = (collected.root / row.replay).with_name("result.json")
                key = (task, seed)
                if key in rows:
                    raise ValueError(f"Duplicate valid task/seed: {key}")
                rows[key] = read(path)
                stat = path.stat()
                sources.append([str(path), stat.st_size, stat.st_mtime_ns])
    expected = {(task, seed) for task in tasks for seed in seeds}
    if rows.keys() != expected:
        raise ValueError(f"Missing valid checkpoints: {sorted(expected - rows.keys())}")
    label = re.sub(r"[^\w.-]+", "-", f"{manifest['model']}-{mode}")
    destination = output / f"{label}-score"
    signature = hashlib.sha256(json.dumps([Path(__file__).read_text(), list(map(str, roots)), tolerances, sources], sort_keys=True).encode()).hexdigest()
    marker = destination / "statistics.json"
    if marker.exists() and read(marker).get("signature") == signature and all((destination / name).is_file() for name in ("scores.png", "errors.png", "scores.csv", "errors.csv", "report.md")):
        return "unchanged"
    destination.mkdir(parents=True, exist_ok=True)
    score_row = {"model": manifest["model"], "mode": mode}
    error_rows = []
    details = []
    task_details = {}
    for task in tasks:
        fields = tuple(fields_by_task[task])
        method = "constrained_success_rate"
        if fields:
            method = "linear_error" if mode == "qa" else "min_linear_error"
        episodes = [rows[task, seed] for seed in sorted(seeds)]
        values = {field: [] for field in fields}
        scores = []
        successes = []
        for episode in episodes:
            evaluation = episode["evaluation"]
            metrics = evaluation["metrics"]
            constraints = evaluation["hard_constraints"] if mode == "original" else {}
            constraints_passed = all(passed for indicators in constraints.values() for passed in indicators.values())
            errors = {field: error_value(metrics, field) for field in fields}
            success = episode["success"]
            if fields:
                component_scores = {field: 100.0 * max(0.0, 1.0 - value / tolerances[unit(field)]) if value is not None else 0.0 for field, value in errors.items()}
                scores_by_field = component_scores.values()
                score = fmean(scores_by_field) if mode == "qa" else min(scores_by_field)
            else:
                component_scores = {}
                score = 100.0 * success
            if not constraints_passed:
                score = 0.0
            for field, value in errors.items():
                if value is not None:
                    values[field].append(value)
            scores.append(score)
            successes.append(success and constraints_passed)
            details.append({"task": task, "seed": episode["seed"], "success": episode["success"], "score": score, "errors": errors, "component_scores": component_scores,
                            "hard_constraints": constraints, "hard_constraints_passed": constraints_passed, "scored_success": successes[-1]})
        score_row[task] = fmean(scores)
        task_details[task] = {"score": score_row[task], "success_rate": fmean(successes), "method": method}
        if mode != "qa":
            task_details[task]["error_metrics"] = fields
        for field in fields:
            samples = values[field]
            error_rows.append({"model": manifest["model"], "mode": mode, "task": task, "metric": field, "unit": unit(field), "tolerance": tolerances[unit(field)], "count": len(samples), "missing": 10 - len(samples), "mean_absolute_error": fmean(samples) if samples else ""})
        if not fields:
            error_rows.append({"model": manifest["model"], "mode": mode, "task": task, "metric": method, "unit": "ratio", "tolerance": "", "count": 10, "missing": 0, "mean_absolute_error": ""})
    categorized_tasks = [task for category_tasks in CATEGORY_TASKS.values() for task in category_tasks]
    if len(categorized_tasks) != len(set(categorized_tasks)) or set(tasks) != set(categorized_tasks):
        raise ValueError("Category task mapping does not match the evaluated task set")
    category_means = {
        category: fmean(score_row[task] for task in category_tasks)
        for category, category_tasks in CATEGORY_TASKS.items()
    }
    score_row.update({f"{category}_mean": value for category, value in category_means.items()})
    score_row["overall_mean"] = fmean(category_means.values())
    score_fields = ["model", "mode", *tasks, *(f"{category}_mean" for category in CATEGORY_TASKS), "overall_mean"]
    publish(destination / "scores.csv", csv_text(score_fields, [score_row]))
    publish(destination / "errors.csv", csv_text(list(error_rows[0]), error_rows))
    render_images(destination, score_row, error_rows, tasks)
    lines = [
        f"# {label}", "", f"Sources: {', '.join(map(str, roots))}; 200 unique valid episodes.", "",
        "## Score table image", "", "![Task scores](scores.png)", "",
        "## Error table image", "", "![Mean absolute errors](errors.png)", "",
        "Scores use 0–100. Zero-score cutoffs: "
        + ", ".join(f"{v:g} {k}" for k, v in tolerances.items()) + ".", "",
        ("Each component scores 100 × max(0, 1 - abs(error) / cutoff), or 0 if the error is missing. "
        "Each task score averages 10 seeds. Missing errors are excluded from MAE and counted explicitly. "
        "Component scores and MAE retain the measured errors before the constraint gate. "
        "The original episode success flag is recorded separately; scored_success also requires the hard constraints to pass."), "",
        SCORING_RULE[mode], "",
        "Category means weight tasks equally; the overall mean weights the five categories equally.", "",
    ]
    lines.extend([
        "## Scores", "", "| Model | Mode | " + " | ".join(tasks) + " | "
        + " | ".join(f"{category} mean" for category in CATEGORY_TASKS) + " | Overall mean |",
        "|" + " --- |" * (len(tasks) + len(CATEGORY_TASKS) + 3),
        "| " + manifest['model'] + " | " + mode + " | "
        + " | ".join(f"{score_row[t]:.6f}" for t in tasks) + " | "
        + " | ".join(f"{score_row[f'{category}_mean']:.6f}" for category in CATEGORY_TASKS)
        + f" | {score_row['overall_mean']:.6f} |", "",
        "## Errors", "", "| Model | Mode | Task | Error metric | Unit | Mean absolute error | Observed / 10 | Missing |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: |",
    ])
    for row in error_rows:
        mae = row["mean_absolute_error"]
        display = f"{mae:.6f}" if isinstance(mae, (float, int)) else "N/A"
        lines.append(f"| {manifest['model']} | {mode} | {row['task']} | {row['metric']} | {row['unit']} | {display} | {row['count']} | {row['missing']} |")
    publish(destination / "report.md", "\n".join(lines) + "\n")
    statistics = {
        "signature": signature,
        "generated_at": datetime.now(UTC).isoformat(),
        "source": list(map(str, roots)),
        "model": manifest["model"],
        "mode": mode,
        "tolerances": tolerances,
        "task_statistics": task_details,
        "category_statistics": category_means,
        "overall_mean": score_row["overall_mean"],
        "episodes": details,
        "sources": sources,
    }
    publish(marker, json.dumps(statistics, ensure_ascii=False, indent=2) + "\n")
    print(f"Generated {destination}", flush=True)
    return "generated"


def experiment_groups(roots: list[Path]) -> list[list[Path]]:
    groups = {}
    labels = {}
    for root in roots:
        manifest = read(root / "experiment.json")
        mode = manifest["configs"][manifest["tasks"][0] + "/default.json"]["evaluation"]["mode"]
        common = {key: value for key, value in manifest["configs"].items() if "/" not in key}
        common["policy.json"] = {key: value for key, value in common["policy.json"].items()
                                 if key != "timeout_s"}
        conditions = {key: value for key, value in manifest.items()
                      if key not in {"tasks", "configs", "revision"}}
        key = json.dumps([mode, conditions, common], sort_keys=True)
        label = (manifest["model"], mode)
        if label in labels and labels[label] != key:
            raise ValueError(f"Multiple evaluation conditions for {label}; select --experiment")
        labels[label] = key
        groups.setdefault(key, []).append(root)
    return list(groups.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "outputs/new-experiments")
    parser.add_argument("--experiment", type=Path, help="Check one experiment instead of all groups.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=60)
    parser.add_argument("--area-tolerance", type=float, default=2.0, help="cm²")
    parser.add_argument("--volume-tolerance", type=float, default=5.0, help="cm³")
    args = parser.parse_args()
    if any(not math.isfinite(v) or v <= 0 for v in (args.interval, args.area_tolerance, args.volume_tolerance)):
        parser.error("Interval and tolerances must be finite and positive")
    output = (args.output or args.root / "score").resolve()
    output.mkdir(parents=True, exist_ok=True)
    tolerances = {"cm": 1.0, "deg": 1.0, "cm2": args.area_tolerance, "cm3": args.volume_tolerance}
    with (output / ".watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache = {}
        while True:
            failures = 0
            roots = [args.experiment.resolve()] if args.experiment else sorted(p.parent for p in args.root.glob("*/experiment.json"))
            counts = {"pending": 0, "generated": 0, "unchanged": 0}
            for group in experiment_groups(roots):
                try:
                    counts[generate(group, output, tolerances, cache)] += 1
                except (OSError, ValueError, RuntimeError):
                    failures += 1
                    print(f"Failed to report {group}", flush=True)
                    traceback.print_exc()
            print(f"{datetime.now(UTC).isoformat()} {counts}, errors={failures}", flush=True)
            if not args.watch:
                return int(failures > 0)
            time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
