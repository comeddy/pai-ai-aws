#!/usr/bin/env python3
"""Run multiple test scenarios in headless mode for systematic evaluation.

Executes a predefined set of scenarios with varying difficulty levels,
collects performance metrics, and saves results for analysis.

Usage:
    python lab/simulation/run_scenarios.py \
        --num-runs 20 \
        --output output/simulation_results.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency: tqdm for progress bars
# ---------------------------------------------------------------------------

try:
    from tqdm import tqdm  # type: ignore[import-untyped]
except ImportError:

    def tqdm(iterable, **kwargs):  # type: ignore[no-redef]
        """Transparent fallback when tqdm is not installed."""
        total = kwargs.get("total")
        desc = kwargs.get("desc", "")
        for i, item in enumerate(iterable, 1):
            if total:
                logger.info("[%s] %d / %d", desc, i, total)
            yield item


# ---------------------------------------------------------------------------
# Optional dependency: Isaac Sim
# ---------------------------------------------------------------------------

_ISAAC_SIM_AVAILABLE = False

try:
    from isaacsim import SimulationApp  # type: ignore[import-untyped]

    _ISAAC_SIM_AVAILABLE = True
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

SCENARIOS: list[dict[str, Any]] = [
    {
        "name": "empty_corridor",
        "difficulty": "easy",
        "obstacles": 0,
        "dynamic": False,
        "description": "Empty corridor navigation",
    },
    {
        "name": "static_obstacles",
        "difficulty": "medium",
        "obstacles": 10,
        "dynamic": False,
        "description": "Static obstacle avoidance",
    },
    {
        "name": "dynamic_obstacles",
        "difficulty": "hard",
        "obstacles": 5,
        "dynamic": True,
        "num_dynamic": 3,
        "description": "Dynamic obstacle avoidance",
    },
    {
        "name": "narrow_passage",
        "difficulty": "hard",
        "passage_width": 1.2,
        "description": "Narrow passage navigation",
    },
    {
        "name": "multi_waypoint",
        "difficulty": "hard",
        "waypoints": 5,
        "description": "Multi-waypoint tour",
    },
]

# Domain randomisation presets
DOMAIN_RANDOMIZATION_VARIANTS: list[dict[str, Any]] = [
    {"name": "default", "lighting": "noon", "texture_set": "default"},
    {"name": "dim_lighting", "lighting": "dusk", "texture_set": "default"},
    {"name": "bright_lighting", "lighting": "overcast", "texture_set": "default"},
    {"name": "alt_textures", "lighting": "noon", "texture_set": "industrial"},
    {"name": "night_industrial", "lighting": "night", "texture_set": "industrial"},
]


# ---------------------------------------------------------------------------
# Run metrics
# ---------------------------------------------------------------------------


@dataclass
class RunMetrics:
    """Metrics collected for a single simulation run."""

    run_id: int
    scenario: str
    variant: str = "default"
    success: bool = False
    time_to_goal: float = float("inf")
    num_collisions: int = 0
    path_length: float = 0.0
    min_obstacle_distance: float = float("inf")
    failure_reason: Optional[str] = None
    collision_positions: list[tuple[float, float]] = field(default_factory=list)
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-friendly dictionary."""
        d = asdict(self)
        # Convert tuples to lists for JSON
        d["collision_positions"] = [list(p) for p in d["collision_positions"]]
        return d


# ---------------------------------------------------------------------------
# Scenario runner (Isaac Sim)
# ---------------------------------------------------------------------------


class ScenarioRunner:
    """Executes scenarios inside Isaac Sim and collects metrics.

    If Isaac Sim is not available the runner falls back to a lightweight
    *stub* mode that generates synthetic metrics so that the downstream
    pipeline (``benchmark_report.py``) can still be exercised.
    """

    def __init__(
        self,
        perception_model: Path,
        navigation_policy: Path,
        seed: int = 42,
    ) -> None:
        self.perception_model = perception_model
        self.navigation_policy = navigation_policy
        self.base_seed = seed
        self._sim_app: Any = None
        self._rng = random.Random(seed)

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        """Initialise the simulation application (headless)."""
        if _ISAAC_SIM_AVAILABLE:
            self._sim_app = SimulationApp({"headless": True})
            logger.info("Isaac Sim initialised in headless mode.")
        else:
            logger.warning(
                "Isaac Sim not available — running in stub/synthetic mode."
            )

    def shutdown(self) -> None:
        """Gracefully shut down the simulation application."""
        if self._sim_app is not None:
            self._sim_app.close()
            logger.info("Isaac Sim closed.")

    # -- scene setup ---------------------------------------------------------

    def _configure_scene(self, scenario: dict[str, Any], variant: dict[str, Any]) -> None:
        """Load the scene and apply scenario parameters plus domain randomisation."""
        if not _ISAAC_SIM_AVAILABLE:
            return

        import omni.usd  # type: ignore[import-untyped]

        scene_path = "/Isaac/Environments/Simple_Warehouse/warehouse.usd"
        omni.usd.get_context().open_stage(scene_path)

        # Apply domain randomisation variant
        self._apply_domain_randomization(variant)

        # Spawn obstacles
        num_obstacles = scenario.get("obstacles", 0)
        for i in range(num_obstacles):
            self._spawn_obstacle(
                f"/World/Obstacle_{i}",
                dynamic=scenario.get("dynamic", False),
            )

        # Spawn dynamic agents if requested
        num_dynamic = scenario.get("num_dynamic", 0)
        for i in range(num_dynamic):
            self._spawn_dynamic_agent(f"/World/DynamicAgent_{i}")

        logger.debug(
            "Scene configured: scenario=%s, variant=%s, obstacles=%d, dynamic_agents=%d",
            scenario["name"],
            variant["name"],
            num_obstacles,
            num_dynamic,
        )

    def _apply_domain_randomization(self, variant: dict[str, Any]) -> None:
        """Apply lighting and texture randomisation to the current stage."""
        if not _ISAAC_SIM_AVAILABLE:
            return

        try:
            import omni.replicator.core as rep  # type: ignore[import-untyped]

            # Randomise distant light
            lights = rep.get.prims(semantics=[("class", "light")])
            with lights:
                intensity_map = {
                    "noon": 1000.0,
                    "dusk": 300.0,
                    "overcast": 600.0,
                    "night": 50.0,
                }
                rep.modify.attribute(
                    "intensity",
                    intensity_map.get(variant.get("lighting", "noon"), 1000.0),
                )
            logger.debug("Domain randomisation applied: %s", variant["name"])
        except ImportError:
            logger.debug("omni.replicator not available; skipping domain randomisation.")

    def _spawn_obstacle(self, prim_path: str, dynamic: bool = False) -> None:
        """Spawn a single obstacle at a random location."""
        if not _ISAAC_SIM_AVAILABLE:
            return

        from omni.isaac.core.objects import DynamicCuboid, VisualCuboid  # type: ignore[import-untyped]

        x = self._rng.uniform(-8.0, 8.0)
        y = self._rng.uniform(-8.0, 8.0)
        size = self._rng.uniform(0.3, 1.0)

        cls = DynamicCuboid if dynamic else VisualCuboid
        cls(
            prim_path=prim_path,
            name=prim_path.rsplit("/", 1)[-1],
            position=[x, y, size / 2.0],
            scale=[size, size, size],
        )

    def _spawn_dynamic_agent(self, prim_path: str) -> None:
        """Spawn a simple dynamic agent that moves on a predefined path."""
        self._spawn_obstacle(prim_path, dynamic=True)

    # -- single run ----------------------------------------------------------

    def execute_run(
        self,
        scenario: dict[str, Any],
        variant: dict[str, Any],
        run_id: int,
    ) -> RunMetrics:
        """Execute a single run of a scenario and collect metrics.

        Args:
            scenario: Scenario definition dictionary.
            variant: Domain randomisation variant dictionary.
            run_id: Unique run identifier.

        Returns:
            :class:`RunMetrics` with collected data.
        """
        run_seed = self.base_seed + run_id
        self._rng = random.Random(run_seed)

        if _ISAAC_SIM_AVAILABLE:
            return self._execute_run_sim(scenario, variant, run_id, run_seed)
        else:
            return self._execute_run_stub(scenario, variant, run_id, run_seed)

    def _execute_run_sim(
        self,
        scenario: dict[str, Any],
        variant: dict[str, Any],
        run_id: int,
        seed: int,
    ) -> RunMetrics:
        """Run a scenario inside Isaac Sim."""
        from omni.isaac.core import World  # type: ignore[import-untyped]

        self._configure_scene(scenario, variant)

        world = World(physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0)
        world.reset()

        # Import and set up the OmniGraph pipeline
        from lab.simulation.integrate_models import OmniGraphPipeline, PipelineConfig

        config = PipelineConfig(
            perception_model=self.perception_model.resolve(),
            navigation_policy=self.navigation_policy.resolve(),
            headless=True,
        )
        pipeline = OmniGraphPipeline(config)
        pipeline.build()

        # Determine waypoints
        waypoints = self._get_waypoints(scenario)
        metrics = RunMetrics(run_id=run_id, scenario=scenario["name"], variant=variant["name"], seed=seed)

        total_path_length = 0.0
        prev_pos: Optional[tuple[float, float]] = None
        min_obs_dist = float("inf")
        collisions = 0
        collision_positions: list[tuple[float, float]] = []

        for wp_x, wp_y in waypoints:
            pipeline.set_goal(wp_x, wp_y)

            for step in range(2000):
                world.step(render=False)

                import omni.isaac.core.utils.stage as stage_utils  # type: ignore[import-untyped]

                prim = stage_utils.get_current_stage().GetPrimAtPath("/World/NovaCarter")
                if not (prim and prim.IsValid()):
                    continue

                xform = prim.GetAttribute("xformOp:translate").Get()
                if xform is None:
                    continue

                rx, ry = float(xform[0]), float(xform[1])
                if prev_pos is not None:
                    total_path_length += math.sqrt(
                        (rx - prev_pos[0]) ** 2 + (ry - prev_pos[1]) ** 2
                    )
                prev_pos = (rx, ry)

                dist = math.sqrt((rx - wp_x) ** 2 + (ry - wp_y) ** 2)
                if dist < 0.5:
                    break
            else:
                metrics.success = False
                metrics.failure_reason = "timeout"
                metrics.path_length = total_path_length
                metrics.num_collisions = collisions
                metrics.min_obstacle_distance = min_obs_dist
                metrics.collision_positions = collision_positions
                return metrics

        metrics.success = True
        metrics.time_to_goal = step * (1.0 / 60.0)
        metrics.path_length = total_path_length
        metrics.num_collisions = collisions
        metrics.min_obstacle_distance = min_obs_dist
        metrics.collision_positions = collision_positions
        return metrics

    def _execute_run_stub(
        self,
        scenario: dict[str, Any],
        variant: dict[str, Any],
        run_id: int,
        seed: int,
    ) -> RunMetrics:
        """Generate synthetic metrics when Isaac Sim is unavailable."""
        rng = self._rng
        difficulty = scenario.get("difficulty", "medium")

        # Success probability varies with difficulty
        success_prob = {"easy": 0.95, "medium": 0.80, "hard": 0.60}.get(difficulty, 0.70)
        success = rng.random() < success_prob

        time_to_goal = rng.uniform(8.0, 45.0) if success else rng.uniform(50.0, 60.0)
        num_collisions = rng.randint(0, 2 if success else 5)
        path_length = rng.uniform(5.0, 15.0) + (0 if success else rng.uniform(5.0, 15.0))
        min_obstacle_distance = rng.uniform(0.05, 2.0)

        collision_positions = [
            (rng.uniform(-8, 8), rng.uniform(-8, 8)) for _ in range(num_collisions)
        ]

        failure_reason: Optional[str] = None
        if not success:
            failure_reason = rng.choice(["collision", "timeout", "off_path"])

        return RunMetrics(
            run_id=run_id,
            scenario=scenario["name"],
            variant=variant["name"],
            success=success,
            time_to_goal=time_to_goal,
            num_collisions=num_collisions,
            path_length=path_length,
            min_obstacle_distance=min_obstacle_distance,
            failure_reason=failure_reason,
            collision_positions=collision_positions,
            seed=seed,
        )

    # -- waypoint helpers ----------------------------------------------------

    def _get_waypoints(self, scenario: dict[str, Any]) -> list[tuple[float, float]]:
        """Return a list of (x, y) waypoints for the given scenario."""
        num_wp = scenario.get("waypoints", 1)
        if num_wp <= 1:
            return [(5.0, 0.0)]
        return [
            (self._rng.uniform(-6, 6), self._rng.uniform(-6, 6)) for _ in range(num_wp)
        ]


# ---------------------------------------------------------------------------
# Result aggregation
# ---------------------------------------------------------------------------


def summarise_runs(runs: list[RunMetrics]) -> dict[str, Any]:
    """Compute summary statistics for a list of runs.

    Args:
        runs: List of :class:`RunMetrics` from the same scenario.

    Returns:
        Dictionary with aggregated statistics.
    """
    total = len(runs)
    if total == 0:
        return {}

    successes = [r for r in runs if r.success]
    success_rate = len(successes) / total * 100.0

    times = [r.time_to_goal for r in successes] or [0.0]
    collisions = [r.num_collisions for r in runs]
    path_lengths = [r.path_length for r in runs]
    min_dists = [r.min_obstacle_distance for r in runs]

    # Failure breakdown
    failure_reasons: dict[str, int] = {}
    for r in runs:
        if not r.success and r.failure_reason:
            failure_reasons[r.failure_reason] = failure_reasons.get(r.failure_reason, 0) + 1

    return {
        "total_runs": total,
        "success_rate_pct": round(success_rate, 2),
        "time_to_goal_mean": round(statistics.mean(times), 3),
        "time_to_goal_std": round(statistics.stdev(times), 3) if len(times) > 1 else 0.0,
        "collisions_mean": round(statistics.mean(collisions), 3),
        "path_length_mean": round(statistics.mean(path_lengths), 3),
        "path_length_std": round(statistics.stdev(path_lengths), 3) if len(path_lengths) > 1 else 0.0,
        "min_obstacle_distance_mean": round(statistics.mean(min_dists), 3),
        "path_efficiency": round(
            statistics.mean([5.0 / pl if pl > 0 else 0.0 for pl in path_lengths]), 3
        ),
        "failure_reasons": failure_reasons,
    }


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------


def run_all_scenarios(
    runner: ScenarioRunner,
    num_runs: int = 20,
    include_domain_rand: bool = True,
) -> dict[str, Any]:
    """Execute all scenarios and collect results.

    Args:
        runner: Configured :class:`ScenarioRunner`.
        num_runs: Number of runs per scenario per variant.
        include_domain_rand: Whether to include domain-randomisation variants.

    Returns:
        Full results dictionary ready for JSON serialisation.
    """
    variants = DOMAIN_RANDOMIZATION_VARIANTS if include_domain_rand else [DOMAIN_RANDOMIZATION_VARIANTS[0]]

    results: dict[str, Any] = {}
    total_tasks = len(SCENARIOS) * len(variants) * num_runs

    progress = tqdm(total=total_tasks, desc="Scenarios")

    for scenario in SCENARIOS:
        scenario_name = scenario["name"]
        all_runs: list[dict[str, Any]] = []

        for variant in variants:
            for run_id in range(num_runs):
                metrics = runner.execute_run(scenario, variant, run_id)
                all_runs.append(metrics.to_dict())
                progress.update(1)  # type: ignore[union-attr]

        run_objs = [
            RunMetrics(**{k: (tuple(v) if k == "collision_positions" else v) for k, v in r.items()})
            for r in all_runs
        ]

        results[scenario_name] = {
            "runs": all_runs,
            "summary": summarise_runs(run_objs),
        }

    metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "num_runs_per_variant": num_runs,
        "num_variants": len(variants),
        "total_runs": total_tasks,
        "models": {
            "perception": str(runner.perception_model),
            "navigation": str(runner.navigation_policy),
        },
        "scenarios": [s["name"] for s in SCENARIOS],
        "seed": runner.base_seed,
    }

    return {"metadata": metadata, "results": results}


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
        description="Run simulation scenarios and collect metrics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--perception-model",
        type=Path,
        default=Path("output/models/perception.onnx"),
        help="Path to the perception ONNX model.",
    )
    parser.add_argument(
        "--navigation-policy",
        type=Path,
        default=Path("output/models/navigation.onnx"),
        help="Path to the navigation policy ONNX model.",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=20,
        help="Number of runs per scenario per variant.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/simulation_results.json"),
        help="Path to save the results JSON file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--no-domain-rand",
        action="store_true",
        default=False,
        help="Disable domain randomisation variants (only run default).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Entry-point: run scenarios, aggregate, and save results."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    args = parse_args(argv)

    runner = ScenarioRunner(
        perception_model=args.perception_model,
        navigation_policy=args.navigation_policy,
        seed=args.seed,
    )

    runner.start()
    try:
        results = run_all_scenarios(
            runner,
            num_runs=args.num_runs,
            include_domain_rand=not args.no_domain_rand,
        )
    finally:
        runner.shutdown()

    # Ensure output directory exists
    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    logger.info("Results saved to %s", output_path)

    # Print quick summary
    print("\n=== Scenario Summary ===")
    for name, data in results["results"].items():
        s = data["summary"]
        print(
            f"  {name:25s}  success={s['success_rate_pct']:6.1f}%  "
            f"time={s['time_to_goal_mean']:6.2f}s  "
            f"collisions={s['collisions_mean']:.1f}  "
            f"path_eff={s['path_efficiency']:.3f}"
        )
    print()


if __name__ == "__main__":
    main()
