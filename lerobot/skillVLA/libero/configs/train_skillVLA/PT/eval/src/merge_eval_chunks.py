#!/usr/bin/env python3
"""Merge chunked skill-eval metrics and draw success-rate comparisons.

The shared skill-conditioned evaluator writes one ``metrics/eval_info[_tA-B].json``
per Slurm array chunk, keyed by panel label. This tool merges every chunk found
so far and regenerates:

* ``metrics/eval_info_merged.json`` — per-label union of per-task metrics with a
  recomputed overall success rate.
* ``task_success_rates.png`` — grouped horizontal bars, one group per task and
  one bar per panel, so Stage-2 and its frozen prior sit next to each other.
* ``checkpoint_success_rates.png`` — checkpoint sweep: one overall SR line per model.
* ``checkpoint_task_success_rates/*.png`` — checkpoint sweep: a separate chart
  for each model, with one line per task.

Idempotent and safe to run from every chunk job; whichever job finishes last
leaves the complete chart behind.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import socket
import time
import uuid
from pathlib import Path

# Okabe-Ito subset validated for CVD separation on a light surface; identity is
# never color-alone (legend + per-bar value labels).
# Okabe-Ito, colour-blind safe. More panels than colours reuse a colour with a second encoding
# (bar hatch / line marker), so identity is never carried by colour alone.
_PALETTE = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000")
_HATCHES = ("", "//", "..", "xx")
_INK = "#333333"
_MUTED_INK = "#666666"


def _chunk_files(out_dir: Path) -> list[Path]:
    files = sorted((out_dir / "metrics").glob("eval_info*.json"))
    files = [path for path in files if path.name != "eval_info_merged.json"]
    # Chunks written before eval JSONs moved under metrics/.
    files += sorted(out_dir.glob("eval_info*.json"))
    return files


def _task_success(task: dict) -> float | None:
    metrics = task.get("metrics", task)
    successes = metrics.get("successes")
    if isinstance(successes, list) and successes:
        return float(sum(bool(value) for value in successes)) / len(successes)
    rate = metrics.get("pc_success", metrics.get("success_rate"))
    if rate is None:
        return None
    rate = float(rate)
    return rate / 100.0 if rate > 1.0 else rate


def merge(out_dir: Path) -> tuple[dict, list[str]]:
    labels: list[str] = []
    merged: dict[str, dict] = {}
    for path in _chunk_files(out_dir):
        chunks = json.loads(path.read_text())
        if not isinstance(chunks, dict):
            continue
        for label, info in chunks.items():
            if not isinstance(info, dict):
                continue
            if label not in merged:
                merged[label] = {"per_task": {}}
                labels.append(label)
            for task in info.get("per_task", []):
                key = (str(task.get("task_group", "")), int(task.get("task_id", -1)))
                merged[label]["per_task"][key] = task

    result = {}
    for label in labels:
        tasks = [
            task
            for _, task in sorted(merged[label]["per_task"].items())
        ]
        rates = [rate for task in tasks if (rate := _task_success(task)) is not None]
        result[label] = {
            "overall": {
                "pc_success": 100.0 * sum(rates) / len(rates) if rates else 0.0,
                "n_tasks": len(tasks),
            },
            "per_task": tasks,
        }
    return result, labels


def _atomic_write(path: Path, write) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def draw_chart(
    merged: dict,
    labels: list[str],
    chart_path: Path,
    *,
    expected_tasks: int,
    title_extra: str = "",
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as error:  # noqa: BLE001
        print(f"merge: chart skipped (matplotlib unavailable: {error})")
        return False
    if not labels:
        return False
    if len(labels) > len(_PALETTE) * len(_HATCHES):
        print(
            f"merge: chart skipped ({len(labels)} panels exceed the "
            f"{len(_PALETTE) * len(_HATCHES)} colour/hatch combinations; split the comparison instead)"
        )
        return False

    task_keys: list[tuple[str, int]] = sorted(
        {
            (str(task.get("task_group", "")), int(task.get("task_id", -1)))
            for info in merged.values()
            for task in info["per_task"]
        }
    )
    by_label = {
        label: {
            (str(task.get("task_group", "")), int(task.get("task_id", -1))): task
            for task in merged[label]["per_task"]
        }
        for label in labels
    }

    rows: list[tuple[str, tuple[str, int] | None]] = [("overall", None)]
    rows += [
        (f"{group}_{task_id}", (group, task_id)) for group, task_id in task_keys
    ]
    n_labels = len(labels)
    bar_height = 0.72 / n_labels
    figure_height = max(2.4, 0.34 * len(rows) * n_labels + 1.2)
    figure, axis = plt.subplots(figsize=(8.0, figure_height))

    for label_index, label in enumerate(labels):
        positions, values = [], []
        for row_index, (_, key) in enumerate(rows):
            if key is None:
                rate = merged[label]["overall"]["pc_success"] / 100.0
            else:
                task = by_label[label].get(key)
                if task is None:
                    continue
                rate = _task_success(task)
                if rate is None:
                    continue
            positions.append(
                row_index + (label_index - (n_labels - 1) / 2.0) * bar_height
            )
            values.append(rate)
        bars = axis.barh(
            positions,
            values,
            height=bar_height * 0.92,
            color=_PALETTE[label_index % len(_PALETTE)],
            hatch=_HATCHES[(label_index // len(_PALETTE)) % len(_HATCHES)],
            edgecolor="white",
            linewidth=0.0,
            label=label,
        )
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                min(value + 0.015, 1.02),
                bar.get_y() + bar.get_height() / 2.0,
                f"{100.0 * value:.0f}%",
                va="center",
                ha="left",
                fontsize=8,
                color=_INK,
            )

    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels(
        [name for name, _ in rows],
        fontsize=9,
        color=_INK,
    )
    axis.invert_yaxis()
    axis.set_xlim(0.0, 1.12)
    axis.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axis.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8, color=_MUTED_INK)
    axis.set_xlabel("success rate", fontsize=9, color=_INK)
    axis.xaxis.grid(True, linestyle=":", linewidth=0.6, color="#cccccc")
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    completeness = (
        f"{len(task_keys)}/{expected_tasks} tasks"
        if expected_tasks and len(task_keys) < expected_tasks
        else f"{len(task_keys)} tasks"
    )
    axis.set_title(f"Task success rates ({completeness}){title_extra}", fontsize=10, color=_INK)
    if len(labels) > 1:
        axis.legend(loc="lower right", fontsize=8, frameon=False)
    figure.tight_layout()
    _atomic_write(
        chart_path, lambda path: figure.savefig(path, dpi=150, format="png")
    )
    plt.close(figure)
    return True


_CHECKPOINT_LABEL = re.compile(r"^(?P<series>.*) \| ckpt (?P<checkpoint>\d+)$")
_COMPACT_CHECKPOINT_LABEL = re.compile(
    r"^(?P<series>.*)_(?P<checkpoint_k>\d+)k$"
)
_COMPACT_RAW_CHECKPOINT_LABEL = re.compile(r"^(?P<series>.*)_ckpt_(?P<checkpoint>\d+)$")
# Marker shape is the secondary encoding: the palette's worst colour-blind pair sits in the
# 6--8 dE band, which is only legal when identity is not carried by colour alone.
_MARKERS = ("o", "s", "^", "D", "v", "P")
# Colour and marker advance together, so a repeated colour never repeats its marker.
_LINE_STYLES = math.lcm(len(_PALETTE), len(_MARKERS))


def checkpoint_sweep(labels: list[str]) -> dict[str, list[tuple[int, str]]] | None:
    """Group verbose or compact checkpoint panel labels into ordered series.

    Returns None unless every label follows the pattern and some series has >= 2 checkpoints,
    i.e. unless the evaluation really is a checkpoint sweep.
    """
    series: dict[str, list[tuple[int, str]]] = {}
    for label in labels:
        match = _CHECKPOINT_LABEL.match(label)
        if match is not None:
            series_name = match["series"]
            checkpoint = int(match["checkpoint"])
        else:
            match = _COMPACT_CHECKPOINT_LABEL.match(label)
            if match is not None:
                series_name = match["series"]
                checkpoint = int(match["checkpoint_k"]) * 1000
            else:
                # FT's compact UI uses raw steps for non-multiples of 1k.
                match = _COMPACT_RAW_CHECKPOINT_LABEL.match(label)
                if match is None:
                    return None
                series_name = match["series"]
                checkpoint = int(match["checkpoint"])
        series.setdefault(series_name, []).append((checkpoint, label))
    if not series or max(len(points) for points in series.values()) < 2:
        return None
    return {name: sorted(points) for name, points in series.items()}


def draw_checkpoint_chart(
    merged: dict[str, dict],
    labels: list[str],
    chart_path: Path,
    *,
    expected_tasks: int,
) -> bool:
    """Overall success vs. checkpoint, one line per model setting.

    A sweep puts ``settings x checkpoints`` panels in one evaluation, which the per-task grouped
    bar chart cannot show (it would need one colour per panel). The checkpoint is an ordered
    axis, so the series here are only the model settings.
    """
    sweep = checkpoint_sweep(labels)
    if sweep is None:
        return False
    if len(sweep) > _LINE_STYLES:
        print(
            f"merge: checkpoint chart skipped ({len(sweep)} model settings exceed the "
            f"{_LINE_STYLES} colour/marker combinations; split the comparison instead)"
        )
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as error:  # noqa: BLE001
        print(f"merge: checkpoint chart skipped (matplotlib unavailable: {error})")
        return False

    figure, axis = plt.subplots(figsize=(8.0, 4.2))
    checkpoints = sorted({step for points in sweep.values() for step, _ in points})
    task_counts = set()
    end_labels = []
    for index, (name, points) in enumerate(sweep.items()):
        steps = [step for step, _ in points]
        rates = [merged[label]["overall"]["pc_success"] for _, label in points]
        task_counts.update(int(merged[label]["overall"]["n_tasks"]) for _, label in points)
        axis.plot(
            steps, rates, color=_PALETTE[index % len(_PALETTE)],
            marker=_MARKERS[index % len(_MARKERS)], linewidth=2.0,
            markersize=8, markeredgecolor="white", markeredgewidth=1.5, label=name, clip_on=False,
        )
        best = max(range(len(rates)), key=lambda item: (rates[item], -item))
        axis.annotate(
            f"{rates[best]:.0f}%", (steps[best], rates[best]), xytext=(0, 9),
            textcoords="offset points", ha="center", fontsize=8, color=_INK,
        )
        end_labels.append((rates[-1], steps[-1], name))

    # Direct labels at the line ends, nudged apart so equal final values stay readable.
    end_labels.sort()
    previous = None
    for rate, step, name in end_labels:
        position = rate if previous is None else max(rate, previous + 6.0)
        axis.annotate(
            name, (step, rate), xytext=(8, (position - rate) * 1.6), textcoords="offset points",
            va="center", ha="left", fontsize=8, color=_INK,
        )
        previous = position

    axis.set_xticks(checkpoints)
    axis.set_xticklabels(
        [f"{step // 1000}k" if step % 1000 == 0 else str(step) for step in checkpoints],
        fontsize=8, color=_MUTED_INK,
    )
    axis.set_ylim(0.0, 100.0)
    axis.set_yticks([0, 25, 50, 75, 100])
    axis.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8, color=_MUTED_INK)
    axis.set_xlabel("checkpoint (training step)", fontsize=9, color=_INK)
    axis.set_ylabel("overall success rate", fontsize=9, color=_INK)
    axis.yaxis.grid(True, linestyle=":", linewidth=0.6, color="#cccccc")
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    tasks = max(task_counts) if task_counts else 0
    completeness = (
        f"{tasks}/{expected_tasks} tasks" if expected_tasks and tasks < expected_tasks else f"{tasks} tasks"
    )
    axis.set_title(f"Success rate by checkpoint ({completeness})", fontsize=10, color=_INK)
    if len(sweep) > 1:
        axis.legend(loc="upper left", fontsize=8, frameon=False)
    figure.subplots_adjust(right=0.78)
    _atomic_write(chart_path, lambda path: figure.savefig(path, dpi=150, format="png"))
    plt.close(figure)
    return True


def ordered_labels(merged: dict, found_labels: list[str], requested: list[str] | None = None) -> list[str]:
    """Panel order: explicit ``requested`` labels, else MODELS_JSON order, then any leftovers."""
    ordered = [label for label in (requested or []) if label]
    if not ordered:
        try:
            ordered = [spec["label"] for spec in json.loads(os.environ.get("MODELS_JSON", "") or "[]")]
        except (json.JSONDecodeError, KeyError, TypeError):
            ordered = []
    labels = [label for label in ordered if label in merged]
    return labels + [label for label in found_labels if label not in labels]


def checkpoint_task_rates(
    merged: dict[str, dict], points: list[tuple[int, str]],
) -> dict[tuple[str, int], list[float]]:
    """Return per-task SR percentages aligned to the model's checkpoint axis.

    A task missing from a partially finished checkpoint remains a gap, never a
    zero-success rollout or an interpolation across unavailable results.
    """
    per_checkpoint = [
        {
            (str(task.get("task_group", "")), int(task.get("task_id", -1))): _task_success(task)
            for task in merged[label].get("per_task", [])
        }
        for _, label in points
    ]
    task_keys = sorted({key for tasks in per_checkpoint for key in tasks})
    return {
        key: [
            100.0 * rate if (rate := tasks.get(key)) is not None else float("nan")
            for tasks in per_checkpoint
        ]
        for key in task_keys
    }


def draw_checkpoint_task_charts(
    merged: dict[str, dict], labels: list[str], out_dir: Path, *, expected_tasks: int,
) -> list[Path]:
    """One checkpoint-vs-SR chart per model, with its tasks as separate lines."""
    sweep = checkpoint_sweep(labels)
    if sweep is None:
        return []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as error:  # noqa: BLE001
        print(f"merge: per-task checkpoint charts skipped (matplotlib unavailable: {error})")
        return []

    series = {name: checkpoint_task_rates(merged, points) for name, points in sweep.items()}
    all_tasks = sorted({key for tasks in series.values() for key in tasks})
    task_styles = {key: index for index, key in enumerate(all_tasks)}
    checkpoints = sorted({step for points in sweep.values() for step, _ in points})
    chart_dir = out_dir / "checkpoint_task_success_rates"
    written = []
    for model_index, (name, points) in enumerate(sweep.items()):
        tasks = series[name]
        if not tasks:
            continue
        steps = [step for step, _ in points]
        figure, axis = plt.subplots(figsize=(9.5, max(4.8, 0.22 * len(tasks) + 1.8)))
        groups = {group for group, _ in tasks}
        for key, rates in tasks.items():
            index = task_styles[key]
            group, task_id = key
            axis.plot(
                steps, rates,
                color=_PALETTE[index % len(_PALETTE)],
                marker=_MARKERS[index % len(_MARKERS)],
                linestyle=("-", "--", "-.", ":")[(index // _LINE_STYLES) % 4],
                linewidth=1.7, markersize=6, markeredgecolor="white", markeredgewidth=0.8,
                label=f"Task {task_id}" if len(groups) == 1 else f"{group} / Task {task_id}",
                clip_on=False,
            )
        axis.set_xticks(checkpoints)
        axis.set_xticklabels(
            [f"{step // 1000}k" if step % 1000 == 0 else str(step) for step in checkpoints],
            fontsize=8, color=_MUTED_INK,
        )
        axis.set_ylim(0.0, 100.0)
        axis.set_yticks([0, 25, 50, 75, 100])
        axis.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8, color=_MUTED_INK)
        axis.set_xlabel("checkpoint (training step)", fontsize=9, color=_INK)
        axis.set_ylabel("task success rate", fontsize=9, color=_INK)
        axis.yaxis.grid(True, linestyle=":", linewidth=0.6, color="#cccccc")
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        completeness = (
            f"{len(tasks)}/{expected_tasks} tasks"
            if expected_tasks and len(tasks) < expected_tasks else f"{len(tasks)} tasks"
        )
        axis.set_title(f"{name} — task SR by checkpoint ({completeness})", fontsize=11, color=_INK)
        axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8, frameon=False)
        figure.tight_layout()
        chart_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "model"
        path = chart_dir / f"{model_index:02d}_{safe_name}.png"
        _atomic_write(path, lambda target: figure.savefig(target, dpi=150, format="png"))
        plt.close(figure)
        written.append(path)
    return written


def sweep_task_charts(
    merged: dict[str, dict],
    labels: list[str],
    out_dir: Path,
    *,
    expected_tasks: int,
) -> list[Path]:
    """One per-task bar chart per checkpoint of a sweep (models side by side).

    The success-vs-checkpoint lines show the trend but not which task fails, and one chart with
    every (model, checkpoint) panel gets unreadable, so each checkpoint also gets its own chart.
    """
    sweep = checkpoint_sweep(labels)
    if sweep is None:
        return []
    by_checkpoint: dict[int, set[str]] = {}
    for points in sweep.values():
        for step, label in points:
            by_checkpoint.setdefault(step, set()).add(label)
    written = []
    for step, step_labels in sorted(by_checkpoint.items()):
        ordered = [label for label in labels if label in step_labels]
        path = out_dir / f"task_success_rates_ckpt{step:06d}.png"
        if draw_chart(
            merged, ordered, path, expected_tasks=expected_tasks,
            title_extra=f" - ckpt {step:06d}",
        ):
            written.append(path)
    return written


def draw_partial_success_charts(
    merged: dict[str, dict], labels: list[str], out_dir: Path
) -> list[Path]:
    """Draw per-panel BDDL partial-completion diagnostics.

    Ordinary LIBERO SR remains the source of truth. These charts expose where
    a failed rollout stopped: before any stable subgoal, after one subgoal, or
    after lifting the second target object in a two-object task.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as error:  # noqa: BLE001
        print(f"merge: partial-success charts skipped (matplotlib unavailable: {error})")
        return []

    chart_dir = out_dir / "partial_success"
    written = []
    for label in labels:
        rows = []
        for task in merged[label].get("per_task", []):
            metrics = task.get("metrics", task)
            partial = metrics.get("partial_success", {})
            if not partial.get("supported"):
                continue
            rows.append(
                (
                    int(task.get("task_id", -1)),
                    float(partial.get("any_target_stable_pct", 0.0)),
                    float(partial.get("all_targets_simultaneous_ever_pct", 0.0)),
                    partial.get("second_object_lift_after_first_target_pct"),
                )
            )
        if not rows:
            continue
        rows.sort()
        chart_dir.mkdir(parents=True, exist_ok=True)
        safe_label = re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("_") or "panel"
        path = chart_dir / f"{safe_label}.png"
        y = list(range(len(rows)))
        figure, axis = plt.subplots(figsize=(9.0, max(3.0, 0.48 * len(rows) + 1.4)))
        height = 0.24
        first = [row[1] for row in rows]
        complete = [row[2] for row in rows]
        second_lift = [float("nan") if row[3] is None else float(row[3]) for row in rows]
        axis.barh(
            [value - height for value in y], first, height=height,
            color="#56B4E9", label="at least one target stable",
        )
        axis.barh(
            y, complete, height=height,
            color="#0072B2", label="all targets simultaneous",
        )
        finite = [(index, value) for index, value in enumerate(second_lift) if math.isfinite(value)]
        if finite:
            axis.barh(
                [y[index] + height for index, _ in finite],
                [value for _, value in finite],
                height=height,
                color="#E69F00",
                label="second-object lift after first target",
            )
        axis.set_yticks(y)
        axis.set_yticklabels([f"task{row[0]:02d}" for row in rows], fontsize=9)
        axis.invert_yaxis()
        axis.set_xlim(0.0, 105.0)
        axis.set_xticks([0, 25, 50, 75, 100])
        axis.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        axis.set_xlabel("episode rate")
        axis.set_title(f"Partial success — {label}", fontsize=10)
        axis.xaxis.grid(True, linestyle=":", linewidth=0.6, color="#cccccc")
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        axis.legend(loc="lower right", fontsize=8, frameon=False)
        figure.tight_layout()
        _atomic_write(path, lambda target: figure.savefig(target, dpi=150, format="png"))
        plt.close(figure)
        written.append(path)
    return written


def draw_manipulation_charts(merged: dict, labels: list[str], out_dir: Path) -> list[Path]:
    """Compare grasp-and-lift, actual BDDL placement, and P(placement | grasp)."""
    by_task = {}
    multi_rows = []
    for label in labels:
        for task in merged[label].get("per_task", []):
            metrics = task.get("metrics", task)
            partial = metrics.get("partial_success", {})
            manipulation = partial.get("single_object_manipulation", {})
            if manipulation.get("supported"):
                by_task.setdefault(int(task["task_id"]), []).append({
                    "panel": label, "official_sr_pct": metrics.get("pc_success"), **manipulation,
                })
            else:
                for name, object_metrics in partial.get("object_manipulations", {}).items():
                    if object_metrics.get("supported"):
                        by_task.setdefault(int(task["task_id"]), []).append({
                            "panel": label, "object": name,
                            "official_sr_pct": metrics.get("pc_success"), **object_metrics,
                        })
            multi = partial.get("multi_object_manipulation", {})
            if multi.get("supported"):
                multi_rows.append({"task_id": int(task["task_id"]), "panel": label,
                                   "official_sr_pct": metrics.get("pc_success"), **multi})
    if not by_task:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = out_dir / "partial_success"
    output.mkdir(parents=True, exist_ok=True)
    written = []
    fields = ["panel", "object", "n_episodes", "n_total_episodes", "n_unsupported_episodes", "n_grasp_success", "official_sr_pct", "contact_ever_pct",
              "lifted_ever_pct", "grasp_success_pct", "placement_ever_pct", "placement_final_pct",
              "placement_given_grasp_pct", "stable_steps", "lift_threshold_m", "grasp_definition"]
    for task_id, rows in sorted(by_task.items()):
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        csv_path = output / f"task{task_id:02d}_grasp_placement.csv"
        _atomic_write(csv_path, lambda path: path.write_text(buffer.getvalue()))
        written.append(csv_path)
        figure, axis = plt.subplots(figsize=(max(9, len(rows) * 2.1), 5.2))
        for offset, key, name, color in (
            (-.25, "grasp_success_pct", "Stable grasp + >=3cm lift", "#56B4E9"),
            (0, "placement_ever_pct", "BDDL placement", "#009E73"),
            (.25, "placement_given_grasp_pct", "Placement given detected grasp", "#E69F00"),
        ):
            values = [float("nan") if row.get(key) is None else row[key] for row in rows]
            bars = axis.bar([index + offset for index in range(len(rows))], values, width=.24,
                            label=name, color=color)
            axis.bar_label(bars, labels=["N/A" if not math.isfinite(v) else f"{v:.0f}%" for v in values],
                           padding=3, fontsize=8)
        axis.set_xticks(range(len(rows)), [
            row["panel"] + ("\n" + row["object"] if row.get("object") else "") for row in rows
        ], rotation=12, ha="right", fontsize=8)
        axis.set(ylim=(0, 110), ylabel="Episode rate (%)",
                 title=f"Task {task_id}: grasp vs placement (read-only diagnostics)")
        axis.legend(loc="upper center", bbox_to_anchor=(.5, 1.0), fontsize=8)
        axis.yaxis.grid(alpha=.2)
        axis.set_axisbelow(True)
        figure.tight_layout()
        image_path = output / f"task{task_id:02d}_grasp_placement.png"
        _atomic_write(image_path, lambda path: figure.savefig(path, dpi=150, format="png"))
        plt.close(figure)
        written.append(image_path)
    if multi_rows:
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=[
            "task_id", "panel", "official_sr_pct", "objects", "n_episodes", "n_total_episodes",
            "n_unsupported_episodes", "n_all_grasp_success", "all_objects_grasp_success_pct",
            "n_task_outcomes_given_all_grasps", "n_task_success_and_all_grasps",
            "task_success_given_all_grasps_pct",
        ], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(multi_rows)
        path = output / "multi_object_grasp_task_summary.csv"
        _atomic_write(path, lambda target: target.write_text(buffer.getvalue()))
        written.append(path)
    return written


def run_merge(
    out_dir: Path, *, expected_tasks: int = 0, labels: list[str] | None = None,
) -> tuple[dict, list[str]]:
    """Merge every metrics chunk under ``out_dir`` and redraw the charts. Returns (merged, labels)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # NFS mounts with local_lock=all make flock local to each node. Atomic mkdir
    # also serializes readers across nodes, preventing an older partial merge
    # from publishing after a newer complete one. Never steal an unknown lock.
    lock = out_dir / ".merge_eval_chunks.lock.d"
    deadline = time.monotonic() + 1800
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Merge lock still held; inspect {lock / 'owner.json'}")
            time.sleep(0.1)
    owner = lock / "owner.json"
    try:
        owner.write_text(json.dumps({"host": socket.gethostname(), "pid": os.getpid(), "started_at": time.time()}))
        return _run_merge(out_dir, expected_tasks=expected_tasks, labels=labels)
    finally:
        owner.unlink(missing_ok=True)
        lock.rmdir()


def _run_merge(
    out_dir: Path, *, expected_tasks: int = 0, labels: list[str] | None = None,
) -> tuple[dict, list[str]]:
    merged, found_labels = merge(out_dir)
    if not merged:
        print(f"merge: no eval_info chunks under {out_dir}; nothing to do.")
        return {}, []
    labels = ordered_labels(merged, found_labels, labels)

    merged_path = out_dir / "metrics" / "eval_info_merged.json"
    merged_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(merged_path, lambda path: path.write_text(json.dumps(merged, indent=2)))
    for label in labels:
        overall = merged[label]["overall"]
        print(f"merge: {label}: pc_success={overall['pc_success']:.1f} over {overall['n_tasks']} task(s)")
    if draw_chart(merged, labels, out_dir / "task_success_rates.png", expected_tasks=expected_tasks):
        print(f"merge: wrote {out_dir / 'task_success_rates.png'}")
    if draw_checkpoint_chart(
        merged, labels, out_dir / "checkpoint_success_rates.png", expected_tasks=expected_tasks,
    ):
        print(f"merge: wrote {out_dir / 'checkpoint_success_rates.png'}")
    for path in draw_checkpoint_task_charts(merged, labels, out_dir, expected_tasks=expected_tasks):
        print(f"merge: wrote {path}")
    for path in sweep_task_charts(merged, labels, out_dir, expected_tasks=expected_tasks):
        print(f"merge: wrote {path}")
    for path in draw_partial_success_charts(merged, labels, out_dir):
        print(f"merge: wrote {path}")
    for path in draw_manipulation_charts(merged, labels, out_dir):
        print(f"merge: wrote {path}")
    print(f"merge: wrote {merged_path}")
    return merged, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument(
        "--expected_tasks",
        type=int,
        default=0,
        help="Total task count across all chunks; 0 skips the partial annotation.",
    )
    parser.add_argument(
        "--labels",
        default="",
        help="Comma-separated panel order; defaults to MODELS_JSON order.",
    )
    args = parser.parse_args()
    run_merge(
        args.out_dir,
        expected_tasks=args.expected_tasks,
        labels=[label.strip() for label in args.labels.split(",") if label.strip()],
    )


if __name__ == "__main__":
    main()
