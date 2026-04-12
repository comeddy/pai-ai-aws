#!/usr/bin/env python3
"""Generate benchmark report from simulation results.

Reads simulation_results.json and produces an HTML report with
charts, tables, and failure analysis.

Usage:
    python lab/simulation/benchmark_report.py \
        --input output/simulation_results.json \
        --output output/benchmark_report.html
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from textwrap import dedent
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional imports
# ---------------------------------------------------------------------------

try:
    import matplotlib

    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import numpy as np

    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False
    logger.warning("matplotlib/numpy not installed — charts will be omitted.")

try:
    import boto3  # type: ignore[import-untyped]

    _BOTO3_AVAILABLE = True
except ImportError:
    _BOTO3_AVAILABLE = False


# ---------------------------------------------------------------------------
# Chart generation helpers
# ---------------------------------------------------------------------------


def _fig_to_base64(fig: Any) -> str:
    """Render a matplotlib figure to a base64-encoded PNG string.

    Args:
        fig: A :class:`matplotlib.figure.Figure`.

    Returns:
        Base64-encoded PNG data suitable for embedding in ``<img>`` tags.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("ascii")
    plt.close(fig)
    return encoded


def chart_success_rate(scenario_summaries: dict[str, dict[str, Any]]) -> str:
    """Create a bar chart of success rate by scenario.

    Args:
        scenario_summaries: Mapping of scenario name to its summary dict.

    Returns:
        Base64-encoded PNG string, or empty string if matplotlib is unavailable.
    """
    if not _MPL_AVAILABLE:
        return ""

    names = list(scenario_summaries.keys())
    rates = [scenario_summaries[n]["success_rate_pct"] for n in names]

    fig, ax = plt.subplots(figsize=(8, 4))
    colours = ["#2ecc71" if r >= 80 else "#f39c12" if r >= 50 else "#e74c3c" for r in rates]
    bars = ax.bar(names, rates, color=colours, edgecolor="white", linewidth=0.8)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("Success Rate by Scenario")
    ax.set_ylim(0, 105)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(10))
    ax.bar_label(bars, fmt="%.1f%%", padding=3)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    return _fig_to_base64(fig)


def chart_time_to_goal_boxplot(scenario_runs: dict[str, list[dict[str, Any]]]) -> str:
    """Create a box plot of time-to-goal by scenario (successful runs only).

    Args:
        scenario_runs: Mapping of scenario name to list of run dicts.

    Returns:
        Base64-encoded PNG string.
    """
    if not _MPL_AVAILABLE:
        return ""

    names: list[str] = []
    data: list[list[float]] = []
    for name, runs in scenario_runs.items():
        times = [r["time_to_goal"] for r in runs if r.get("success")]
        if times:
            names.append(name)
            data.append(times)

    if not data:
        return ""

    fig, ax = plt.subplots(figsize=(8, 4))
    bp = ax.boxplot(data, labels=names, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#3498db")
        patch.set_alpha(0.7)

    ax.set_ylabel("Time to Goal (s)")
    ax.set_title("Time to Goal Distribution (Successful Runs)")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    return _fig_to_base64(fig)


def chart_collision_heatmap(all_runs: list[dict[str, Any]]) -> str:
    """Create a 2-D heatmap of collision locations across all runs.

    Args:
        all_runs: Flat list of all run dicts (across scenarios).

    Returns:
        Base64-encoded PNG string.
    """
    if not _MPL_AVAILABLE:
        return ""

    xs: list[float] = []
    ys: list[float] = []
    for run in all_runs:
        for pos in run.get("collision_positions", []):
            if len(pos) >= 2:
                xs.append(pos[0])
                ys.append(pos[1])

    if len(xs) < 3:
        return ""

    fig, ax = plt.subplots(figsize=(6, 6))
    heatmap, xedges, yedges = np.histogram2d(xs, ys, bins=20, range=[[-10, 10], [-10, 10]])
    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]

    im = ax.imshow(
        heatmap.T,
        extent=extent,
        origin="lower",
        cmap="YlOrRd",
        aspect="equal",
    )
    fig.colorbar(im, ax=ax, label="Collision Count")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Collision Location Heatmap")

    fig.tight_layout()
    return _fig_to_base64(fig)


# ---------------------------------------------------------------------------
# Failure analysis
# ---------------------------------------------------------------------------


def analyse_failures(scenario_runs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Categorise and summarise failure modes across all scenarios.

    Args:
        scenario_runs: Mapping of scenario name to list of run dicts.

    Returns:
        Dictionary with per-scenario and overall failure statistics.
    """
    overall: dict[str, int] = {}
    per_scenario: dict[str, dict[str, int]] = {}
    total_failures = 0

    for name, runs in scenario_runs.items():
        per_scenario[name] = {}
        for run in runs:
            if not run.get("success"):
                total_failures += 1
                reason = run.get("failure_reason", "unknown")
                overall[reason] = overall.get(reason, 0) + 1
                per_scenario[name][reason] = per_scenario[name].get(reason, 0) + 1

    patterns: list[str] = []
    if overall.get("collision", 0) > total_failures * 0.4 and total_failures > 0:
        patterns.append("Collision is the dominant failure mode — consider improving obstacle detection.")
    if overall.get("timeout", 0) > total_failures * 0.3 and total_failures > 0:
        patterns.append("Timeout failures are frequent — navigation policy may be stuck in local minima.")
    if overall.get("off_path", 0) > total_failures * 0.2 and total_failures > 0:
        patterns.append("Off-path failures detected — localisation drift may be an issue.")

    return {
        "total_failures": total_failures,
        "overall_breakdown": overall,
        "per_scenario": per_scenario,
        "identified_patterns": patterns,
    }


# ---------------------------------------------------------------------------
# HTML report generation
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = dedent("""\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Benchmark Report</title>
<style>
  :root {{
    --bg: #f8f9fa; --card: #ffffff; --border: #dee2e6;
    --text: #212529; --muted: #6c757d; --primary: #0d6efd;
    --success: #198754; --warning: #ffc107; --danger: #dc3545;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.6; padding: 2rem; }}
  h1 {{ margin-bottom: 0.5rem; }}
  h2 {{ margin: 2rem 0 1rem; border-bottom: 2px solid var(--border); padding-bottom: 0.4rem; }}
  h3 {{ margin: 1.5rem 0 0.5rem; }}
  .meta {{ color: var(--muted); margin-bottom: 2rem; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px;
           padding: 1.5rem; margin-bottom: 1.5rem; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
  th, td {{ padding: 0.6rem 1rem; border: 1px solid var(--border); text-align: left; }}
  th {{ background: #e9ecef; font-weight: 600; }}
  tr:nth-child(even) {{ background: #f8f9fa; }}
  .chart {{ text-align: center; margin: 1.5rem 0; }}
  .chart img {{ max-width: 100%; height: auto; border-radius: 4px; }}
  .badge {{ display: inline-block; padding: 0.15rem 0.5rem; border-radius: 4px;
            font-size: 0.85rem; font-weight: 600; color: #fff; }}
  .badge-success {{ background: var(--success); }}
  .badge-warning {{ background: var(--warning); color: #000; }}
  .badge-danger {{ background: var(--danger); }}
  ul {{ margin-left: 1.5rem; }}
  footer {{ margin-top: 3rem; color: var(--muted); font-size: 0.85rem; text-align: center; }}
</style>
</head>
<body>
<h1>Simulation Benchmark Report</h1>
<p class="meta">Generated: {generated_at} &middot; Seed: {seed} &middot; Runs per variant: {num_runs}</p>

{summary_section}

{charts_section}

{details_section}

{failure_section}

<footer>
  Generated by <code>benchmark_report.py</code> &middot; PAI-AI-AWS Workshop
</footer>
</body>
</html>
""")


def _badge(rate: float) -> str:
    """Return an HTML badge span coloured by success rate."""
    if rate >= 80:
        cls = "badge-success"
    elif rate >= 50:
        cls = "badge-warning"
    else:
        cls = "badge-danger"
    return f'<span class="badge {cls}">{rate:.1f}%</span>'


def build_summary_table(scenario_summaries: dict[str, dict[str, Any]]) -> str:
    """Build the HTML summary table.

    Args:
        scenario_summaries: Scenario name to summary dict mapping.

    Returns:
        HTML string for the summary section.
    """
    rows = ""
    for name, s in scenario_summaries.items():
        rows += (
            f"<tr>"
            f"<td>{name}</td>"
            f"<td>{_badge(s['success_rate_pct'])}</td>"
            f"<td>{s['time_to_goal_mean']:.2f} &plusmn; {s['time_to_goal_std']:.2f}</td>"
            f"<td>{s['collisions_mean']:.1f}</td>"
            f"<td>{s['path_length_mean']:.1f} &plusmn; {s['path_length_std']:.1f}</td>"
            f"<td>{s['path_efficiency']:.3f}</td>"
            f"</tr>\n"
        )

    return dedent(f"""\
    <h2>Summary</h2>
    <div class="card">
    <table>
    <thead>
    <tr>
      <th>Scenario</th><th>Success Rate</th><th>Time to Goal (s)</th>
      <th>Mean Collisions</th><th>Path Length (m)</th><th>Path Efficiency</th>
    </tr>
    </thead>
    <tbody>
    {rows}
    </tbody>
    </table>
    </div>
    """)


def build_charts_section(
    scenario_summaries: dict[str, dict[str, Any]],
    scenario_runs: dict[str, list[dict[str, Any]]],
    all_runs: list[dict[str, Any]],
) -> str:
    """Build the HTML charts section with embedded base64 images.

    Args:
        scenario_summaries: Scenario name to summary dict.
        scenario_runs: Scenario name to list of run dicts.
        all_runs: Flat list of all run dicts.

    Returns:
        HTML string for the charts section.
    """
    if not _MPL_AVAILABLE:
        return '<h2>Charts</h2><div class="card"><p><em>matplotlib not available — charts omitted.</em></p></div>'

    parts = ['<h2>Charts</h2>']

    sr_img = chart_success_rate(scenario_summaries)
    if sr_img:
        parts.append(
            f'<div class="card chart"><h3>Success Rate by Scenario</h3>'
            f'<img src="data:image/png;base64,{sr_img}" alt="Success rate bar chart"></div>'
        )

    ttg_img = chart_time_to_goal_boxplot(scenario_runs)
    if ttg_img:
        parts.append(
            f'<div class="card chart"><h3>Time to Goal Distribution</h3>'
            f'<img src="data:image/png;base64,{ttg_img}" alt="Time to goal boxplot"></div>'
        )

    hm_img = chart_collision_heatmap(all_runs)
    if hm_img:
        parts.append(
            f'<div class="card chart"><h3>Collision Location Heatmap</h3>'
            f'<img src="data:image/png;base64,{hm_img}" alt="Collision heatmap"></div>'
        )

    return "\n".join(parts)


def build_details_section(
    scenario_runs: dict[str, list[dict[str, Any]]],
    scenario_summaries: dict[str, dict[str, Any]],
) -> str:
    """Build per-scenario detail cards.

    Args:
        scenario_runs: Scenario name to list of run dicts.
        scenario_summaries: Scenario name to summary dict.

    Returns:
        HTML string for the detailed breakdown section.
    """
    parts = ["<h2>Per-Scenario Breakdown</h2>"]
    for name, runs in scenario_runs.items():
        s = scenario_summaries.get(name, {})
        total = s.get("total_runs", len(runs))
        successes = sum(1 for r in runs if r.get("success"))
        failures = total - successes

        parts.append(f'<div class="card"><h3>{name}</h3>')
        parts.append(f"<p>Total runs: {total} &middot; Successes: {successes} &middot; Failures: {failures}</p>")
        parts.append("<table><thead><tr>")
        parts.append("<th>Metric</th><th>Value</th>")
        parts.append("</tr></thead><tbody>")
        for key in (
            "success_rate_pct",
            "time_to_goal_mean",
            "time_to_goal_std",
            "collisions_mean",
            "path_length_mean",
            "path_length_std",
            "min_obstacle_distance_mean",
            "path_efficiency",
        ):
            val = s.get(key, "N/A")
            label = key.replace("_", " ").title()
            parts.append(f"<tr><td>{label}</td><td>{val}</td></tr>")

        # Failure reason breakdown
        fr = s.get("failure_reasons", {})
        if fr:
            fr_str = ", ".join(f"{k}: {v}" for k, v in fr.items())
            parts.append(f"<tr><td>Failure Reasons</td><td>{fr_str}</td></tr>")

        parts.append("</tbody></table></div>")

    return "\n".join(parts)


def build_failure_section(failure_analysis: dict[str, Any]) -> str:
    """Build the failure analysis section.

    Args:
        failure_analysis: Output from :func:`analyse_failures`.

    Returns:
        HTML string for the failure analysis section.
    """
    parts = ['<h2>Failure Analysis</h2>', '<div class="card">']
    parts.append(f"<p>Total failures across all scenarios: <strong>{failure_analysis['total_failures']}</strong></p>")

    overall = failure_analysis.get("overall_breakdown", {})
    if overall:
        parts.append("<h3>Overall Failure Breakdown</h3><ul>")
        for reason, count in sorted(overall.items(), key=lambda x: -x[1]):
            parts.append(f"<li><strong>{reason}</strong>: {count}</li>")
        parts.append("</ul>")

    patterns = failure_analysis.get("identified_patterns", [])
    if patterns:
        parts.append("<h3>Identified Patterns</h3><ul>")
        for p in patterns:
            parts.append(f"<li>{p}</li>")
        parts.append("</ul>")
    else:
        parts.append("<p>No dominant failure patterns identified.</p>")

    parts.append("</div>")
    return "\n".join(parts)


def generate_report(results: dict[str, Any]) -> str:
    """Generate a complete HTML benchmark report.

    Args:
        results: Full results dictionary (as produced by ``run_scenarios.py``).

    Returns:
        HTML string of the complete report.
    """
    metadata = results.get("metadata", {})
    scenario_data = results.get("results", {})

    scenario_summaries: dict[str, dict[str, Any]] = {}
    scenario_runs: dict[str, list[dict[str, Any]]] = {}
    all_runs: list[dict[str, Any]] = []

    for name, data in scenario_data.items():
        scenario_summaries[name] = data.get("summary", {})
        runs = data.get("runs", [])
        scenario_runs[name] = runs
        all_runs.extend(runs)

    failure_analysis = analyse_failures(scenario_runs)

    summary_section = build_summary_table(scenario_summaries)
    charts_section = build_charts_section(scenario_summaries, scenario_runs, all_runs)
    details_section = build_details_section(scenario_runs, scenario_summaries)
    failure_section = build_failure_section(failure_analysis)

    html = _HTML_TEMPLATE.format(
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        seed=metadata.get("seed", "N/A"),
        num_runs=metadata.get("num_runs_per_variant", "N/A"),
        summary_section=summary_section,
        charts_section=charts_section,
        details_section=details_section,
        failure_section=failure_section,
    )

    return html


# ---------------------------------------------------------------------------
# S3 upload
# ---------------------------------------------------------------------------


def upload_to_s3(local_path: Path, bucket: str, prefix: str) -> str:
    """Upload the report to an S3 bucket.

    Args:
        local_path: Local file path of the report.
        bucket: S3 bucket name.
        prefix: Key prefix (folder) inside the bucket.

    Returns:
        The full S3 URI of the uploaded object.

    Raises:
        RuntimeError: If boto3 is not installed.
    """
    if not _BOTO3_AVAILABLE:
        raise RuntimeError("boto3 is required for S3 upload.  Install it with: pip install boto3")

    s3 = boto3.client("s3")
    key = f"{prefix.rstrip('/')}/{local_path.name}"

    s3.upload_file(
        str(local_path),
        bucket,
        key,
        ExtraArgs={"ContentType": "text/html"},
    )
    uri = f"s3://{bucket}/{key}"
    logger.info("Report uploaded to %s", uri)
    return uri


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Parsed :class:`argparse.Namespace`.
    """
    parser = argparse.ArgumentParser(
        description="Generate an HTML benchmark report from simulation results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("output/simulation_results.json"),
        help="Path to the simulation results JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/benchmark_report.html"),
        help="Path to write the HTML report.",
    )
    parser.add_argument(
        "--s3-bucket",
        type=str,
        default=None,
        help="Optional S3 bucket name for uploading the report.",
    )
    parser.add_argument(
        "--s3-prefix",
        type=str,
        default="benchmark-reports",
        help="S3 key prefix for the uploaded report.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Entry-point: load results, generate report, optionally upload to S3."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    args = parse_args(argv)

    # -- load results --------------------------------------------------------
    input_path: Path = args.input
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)

    with open(input_path, "r", encoding="utf-8") as fh:
        results = json.load(fh)

    logger.info("Loaded results from %s", input_path)

    # -- generate report -----------------------------------------------------
    html = generate_report(results)

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(html)

    logger.info("Report written to %s", output_path)

    # -- optional S3 upload --------------------------------------------------
    if args.s3_bucket:
        try:
            uri = upload_to_s3(output_path, args.s3_bucket, args.s3_prefix)
            print(f"Report uploaded: {uri}")
        except Exception:
            logger.exception("Failed to upload report to S3.")
            sys.exit(1)
    else:
        print(f"Report saved to: {output_path}")


if __name__ == "__main__":
    main()
