#!/usr/bin/env python3
"""Integrate trained models into Isaac Sim using OmniGraph.

Creates a complete perception-to-control pipeline:
  Sensors -> Perception Model -> Navigation Policy -> Motor Control

Usage:
    ./isaac-sim.sh --exec lab/simulation/integrate_models.py \
        --perception-model output/models/perception.onnx \
        --navigation-policy output/models/navigation.onnx
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Isaac Sim standalone bootstrap – must happen before any Omniverse imports.
# ---------------------------------------------------------------------------

_ISAAC_SIM_AVAILABLE = False

try:
    from isaacsim import SimulationApp  # type: ignore[import-untyped]

    _ISAAC_SIM_AVAILABLE = True
except ImportError:
    logger.warning(
        "Isaac Sim Python packages not found.  "
        "Run this script via ./isaac-sim.sh or set PYTHONPATH accordingly."
    )


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    """Configuration for the OmniGraph perception-to-control pipeline."""

    perception_model: Path
    navigation_policy: Path
    scene: str = "/Isaac/Environments/Simple_Warehouse/warehouse.usd"
    goal_x: float = 5.0
    goal_y: float = 0.0
    headless: bool = False
    lidar_prim_path: str = "/World/NovaCarter/chassis_link/Lidar"
    camera_prim_path: str = "/World/NovaCarter/chassis_link/Camera"
    robot_prim_path: str = "/World/NovaCarter"
    wheel_base: float = 0.413
    wheel_radius: float = 0.08


@dataclass
class BoundingBox:
    """A 2-D bounding box with class label and confidence."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float
    label: str = "obstacle"
    confidence: float = 1.0


@dataclass
class NavigationCommand:
    """Velocity command output from the navigation policy."""

    linear_x: float = 0.0
    angular_z: float = 0.0


# ---------------------------------------------------------------------------
# OmniGraph pipeline builder
# ---------------------------------------------------------------------------


class OmniGraphPipeline:
    """Builds and manages the OmniGraph perception-to-control pipeline.

    The pipeline graph is structured as follows::

        LiDAR Sensor  ─┐
                        ├─► Perception ONNX ─► BBox output
        Camera Sensor ──┘                         │
                                                   ▼
                            Navigation Policy ─► Velocity Cmd
                                                   │
                                                   ▼
                            Differential Controller ─► Motor Cmd ─► Nova Carter
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self._graph: Any = None
        self._controller: Any = None
        self._nav_path: list[tuple[float, float]] = []
        self._bboxes: list[BoundingBox] = []

    # -- setup helpers -------------------------------------------------------

    def build(self) -> None:
        """Construct the full OmniGraph pipeline inside the open USD stage."""
        import omni.graph.core as og  # type: ignore[import-untyped]

        keys = og.Controller.Keys
        controller = og.Controller()

        graph_spec: dict[str, Any] = {
            keys.CREATE_NODES: [
                ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                ("LidarSensor", "omni.isaac.range_sensor.IsaacReadLidarBeams"),
                ("CameraSensor", "omni.isaac.sensor.IsaacReadCamera"),
                ("PerceptionInference", "omni.isaac.ml.OnnxRuntimeInference"),
                ("NavigationInference", "omni.isaac.ml.OnnxRuntimeInference"),
                ("DiffController", "omni.isaac.wheeled_robots.DifferentialController"),
                ("ArticulationController", "omni.isaac.core_nodes.IsaacArticulationController"),
            ],
            keys.SET_VALUES: [
                # LiDAR sensor
                ("LidarSensor.inputs:lidarPrim", self.config.lidar_prim_path),
                # Camera sensor
                ("CameraSensor.inputs:cameraPrim", self.config.camera_prim_path),
                ("CameraSensor.inputs:type", "rgb"),
                ("CameraSensor.inputs:width", 640),
                ("CameraSensor.inputs:height", 480),
                # Perception model (ONNX)
                ("PerceptionInference.inputs:modelPath", str(self.config.perception_model)),
                ("PerceptionInference.inputs:inputNames", ["lidar_data", "camera_rgb"]),
                ("PerceptionInference.inputs:outputNames", ["bounding_boxes", "confidences"]),
                # Navigation policy (ONNX)
                ("NavigationInference.inputs:modelPath", str(self.config.navigation_policy)),
                ("NavigationInference.inputs:inputNames", ["perception_features", "goal_position"]),
                ("NavigationInference.inputs:outputNames", ["linear_velocity", "angular_velocity"]),
                # Differential controller
                ("DiffController.inputs:wheelBase", self.config.wheel_base),
                ("DiffController.inputs:wheelRadius", self.config.wheel_radius),
                ("DiffController.inputs:maxLinearSpeed", 1.0),
                ("DiffController.inputs:maxAngularSpeed", 2.0),
                # Articulation controller
                ("ArticulationController.inputs:robotPath", self.config.robot_prim_path),
                ("ArticulationController.inputs:usePath", True),
            ],
            keys.CONNECT: [
                # Tick drives the pipeline
                ("OnPlaybackTick.outputs:tick", "LidarSensor.inputs:execIn"),
                ("OnPlaybackTick.outputs:tick", "CameraSensor.inputs:execIn"),
                # Sensor outputs feed perception
                ("LidarSensor.outputs:data", "PerceptionInference.inputs:input_0"),
                ("CameraSensor.outputs:data", "PerceptionInference.inputs:input_1"),
                # Perception feeds navigation
                ("PerceptionInference.outputs:output_0", "NavigationInference.inputs:input_0"),
                # Navigation feeds differential controller
                ("NavigationInference.outputs:output_0", "DiffController.inputs:linearVelocity"),
                ("NavigationInference.outputs:output_1", "DiffController.inputs:angularVelocity"),
                # Diff controller feeds articulation controller
                ("DiffController.outputs:velocityCommand", "ArticulationController.inputs:velocityCommand"),
            ],
        }

        self._graph, _, _, _ = controller.edit("/World/PipelineGraph", graph_spec)
        self._controller = controller
        logger.info("OmniGraph pipeline built successfully.")

    # -- goal interface ------------------------------------------------------

    def set_goal(self, x: float, y: float) -> None:
        """Set the navigation goal position in world coordinates.

        Args:
            x: Target X coordinate in metres.
            y: Target Y coordinate in metres.
        """
        import omni.graph.core as og  # type: ignore[import-untyped]

        if self._controller is None:
            raise RuntimeError("Pipeline has not been built yet.  Call build() first.")

        self._controller.set(
            "/World/PipelineGraph/NavigationInference.inputs:input_1",
            [x, y],
        )
        logger.info("Goal set to (%.2f, %.2f)", x, y)

    # -- visualisation -------------------------------------------------------

    def draw_bounding_boxes(self, bboxes: Sequence[BoundingBox]) -> None:
        """Draw 2-D bounding boxes on the viewport overlay.

        Args:
            bboxes: Sequence of :class:`BoundingBox` detections to visualise.
        """
        try:
            from omni.isaac.debug_draw import _debug_draw  # type: ignore[import-untyped]

            draw = _debug_draw.acquire_debug_draw_interface()
        except ImportError:
            logger.debug("Debug draw extension not available; skipping bbox overlay.")
            return

        for bbox in bboxes:
            cx = (bbox.x_min + bbox.x_max) / 2.0
            cy = (bbox.y_min + bbox.y_max) / 2.0
            w = bbox.x_max - bbox.x_min
            h = bbox.y_max - bbox.y_min
            color = (1.0, 0.0, 0.0, bbox.confidence)
            draw.draw_rect_2d(cx, cy, w, h, color)

        self._bboxes = list(bboxes)
        logger.debug("Drew %d bounding boxes.", len(bboxes))

    def draw_navigation_path(self, path: Sequence[tuple[float, float]]) -> None:
        """Draw the planned navigation path as a 3-D line strip.

        Args:
            path: Ordered sequence of (x, y) waypoints.
        """
        try:
            from omni.isaac.debug_draw import _debug_draw  # type: ignore[import-untyped]

            draw = _debug_draw.acquire_debug_draw_interface()
        except ImportError:
            logger.debug("Debug draw extension not available; skipping nav path.")
            return

        points = [(x, y, 0.1) for x, y in path]
        colors = [(0.0, 1.0, 0.0, 0.8)] * len(points)
        sizes = [3.0] * len(points)

        if len(points) >= 2:
            draw.draw_lines(points[:-1], points[1:], colors[:-1], sizes[:-1])

        self._nav_path = list(path)
        logger.debug("Drew navigation path with %d waypoints.", len(path))

    # -- single-episode execution -------------------------------------------

    def run_episode(self, max_steps: int = 2000, dt: float = 1.0 / 60.0) -> dict[str, Any]:
        """Execute a single simulation episode for pipeline verification.

        Args:
            max_steps: Maximum physics steps before timeout.
            dt: Physics timestep in seconds.

        Returns:
            Dictionary with episode metrics: ``reached_goal``, ``steps``,
            ``elapsed_time``, ``final_distance``.
        """
        import math

        import omni.isaac.core.utils.stage as stage_utils  # type: ignore[import-untyped]
        from omni.isaac.core import World  # type: ignore[import-untyped]

        world = World.instance()
        if world is None:
            world = World(physics_dt=dt, rendering_dt=dt)
        world.reset()

        goal_x, goal_y = self.config.goal_x, self.config.goal_y
        self.set_goal(goal_x, goal_y)

        reached_goal = False
        step = 0
        goal_threshold = 0.5  # metres

        for step in range(1, max_steps + 1):
            world.step(render=not self.config.headless)

            # Query robot position
            robot_prim = stage_utils.get_current_stage().GetPrimAtPath(self.config.robot_prim_path)
            if robot_prim and robot_prim.IsValid():
                xform = robot_prim.GetAttribute("xformOp:translate").Get()
                if xform is not None:
                    rx, ry = float(xform[0]), float(xform[1])
                    dist = math.sqrt((rx - goal_x) ** 2 + (ry - goal_y) ** 2)

                    # Record path for visualisation
                    self._nav_path.append((rx, ry))

                    if dist < goal_threshold:
                        reached_goal = True
                        logger.info("Goal reached at step %d (distance=%.3f m).", step, dist)
                        break

            if step % 100 == 0:
                logger.info("Step %d / %d ...", step, max_steps)

        elapsed = step * dt
        final_dist = dist if "dist" in dir() else float("inf")

        metrics = {
            "reached_goal": reached_goal,
            "steps": step,
            "elapsed_time": elapsed,
            "final_distance": final_dist,
        }
        logger.info("Episode complete: %s", metrics)

        # Draw the traversed path
        if self._nav_path:
            self.draw_navigation_path(self._nav_path)

        return metrics


# ---------------------------------------------------------------------------
# Scene loading
# ---------------------------------------------------------------------------


def load_scene(scene_path: str) -> None:
    """Open a USD scene inside Isaac Sim.

    Args:
        scene_path: Nucleus path or local file path to the USD scene.
    """
    import omni.usd  # type: ignore[import-untyped]

    logger.info("Loading scene: %s", scene_path)
    result, error = omni.usd.get_context().open_stage(scene_path)
    if not result:
        raise RuntimeError(f"Failed to load scene '{scene_path}': {error}")
    logger.info("Scene loaded successfully.")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Parsed :class:`argparse.Namespace`.
    """
    parser = argparse.ArgumentParser(
        description="Integrate trained models into Isaac Sim via OmniGraph.",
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
        "--scene",
        type=str,
        default="/Isaac/Environments/Simple_Warehouse/warehouse.usd",
        help="Nucleus path or local path to the USD scene.",
    )
    parser.add_argument("--goal-x", type=float, default=5.0, help="Goal X position (metres).")
    parser.add_argument("--goal-y", type=float, default=0.0, help="Goal Y position (metres).")
    parser.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Run in headless mode (no GUI).",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Entry-point: initialise Isaac Sim, build the pipeline, and run one episode."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    args = parse_args(argv)

    # -- validate model paths ------------------------------------------------
    if not args.perception_model.exists():
        logger.error("Perception model not found: %s", args.perception_model)
        sys.exit(1)
    if not args.navigation_policy.exists():
        logger.error("Navigation policy not found: %s", args.navigation_policy)
        sys.exit(1)

    # -- Isaac Sim launch ----------------------------------------------------
    if not _ISAAC_SIM_AVAILABLE:
        logger.error(
            "Isaac Sim is not available.  Please run via ./isaac-sim.sh or "
            "install the isaacsim Python package."
        )
        sys.exit(1)

    sim_app = SimulationApp({"headless": args.headless})

    try:
        # -- load scene ------------------------------------------------------
        load_scene(args.scene)

        # -- build OmniGraph pipeline ----------------------------------------
        config = PipelineConfig(
            perception_model=args.perception_model.resolve(),
            navigation_policy=args.navigation_policy.resolve(),
            scene=args.scene,
            goal_x=args.goal_x,
            goal_y=args.goal_y,
            headless=args.headless,
        )
        pipeline = OmniGraphPipeline(config)
        pipeline.build()

        # -- run single verification episode ---------------------------------
        metrics = pipeline.run_episode()

        if metrics["reached_goal"]:
            logger.info("Pipeline verification PASSED — goal reached.")
        else:
            logger.warning(
                "Pipeline verification INCOMPLETE — goal not reached within step limit."
            )

    except Exception:
        logger.exception("Fatal error during pipeline execution.")
        sys.exit(1)
    finally:
        sim_app.close()


if __name__ == "__main__":
    main()
