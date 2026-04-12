"""Automated sensor data collection using Isaac Sim Replicator.

Collects RGB, LiDAR, Depth, Bounding Box, and Odometry data from a
warehouse scene while applying Domain Randomization to lighting, obstacle
positions, and floor textures.  The robot follows randomly generated
waypoint paths so that each frame captures a different viewpoint.

Output directory structure::

    <output-dir>/
        rgb/          frame_00000.png  ...
        lidar/        frame_00000.npy  ...
        depth/        frame_00000.exr  ...
        bbox/         frame_00000.json ...
        odometry/     frame_00000.json ...

Usage inside the Isaac Sim container::

    ./isaac-sim.sh --exec lab/data/replicator_collect.py --num-frames 5000
    ./isaac-sim.sh --exec lab/data/replicator_collect.py \\
        --scene output/warehouse_scene.usd --num-frames 1000 --headless

Requirements:
    - NVIDIA Isaac Sim 2023.1+ with Replicator extension
    - A pre-built warehouse scene USD (see ``warehouse_scene.py``)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Isaac Sim bootstrap
from isaacsim import SimulationApp

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_SCENE = "output/warehouse_scene.usd"
DEFAULT_NUM_FRAMES = 5000
DEFAULT_OUTPUT_DIR = "output/dataset"
DEFAULT_SEED = 42

SUBDIRS = ("rgb", "lidar", "depth", "bbox", "odometry")

WAYPOINT_ARENA_X: Tuple[float, float] = (-8.0, 8.0)
WAYPOINT_ARENA_Y: Tuple[float, float] = (-8.0, 8.0)
WAYPOINTS_PER_PATH = 6


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ensure_output_dirs(base: Path) -> Dict[str, Path]:
    """Create the output sub-directories and return a name -> path mapping."""
    dirs: Dict[str, Path] = {}
    for name in SUBDIRS:
        d = base / name
        d.mkdir(parents=True, exist_ok=True)
        dirs[name] = d
    return dirs


def _generate_waypoints(
    rng: np.random.Generator,
    n_waypoints: int = WAYPOINTS_PER_PATH,
) -> List[Tuple[float, float, float]]:
    """Return a list of (x, y, z) waypoints for the robot path."""
    xs = rng.uniform(*WAYPOINT_ARENA_X, size=n_waypoints)
    ys = rng.uniform(*WAYPOINT_ARENA_Y, size=n_waypoints)
    return [(float(x), float(y), 0.0) for x, y in zip(xs, ys)]


def _interpolate_path(
    waypoints: List[Tuple[float, float, float]],
    num_frames: int,
) -> List[Tuple[float, float, float]]:
    """Linearly interpolate between waypoints to produce per-frame positions."""
    if len(waypoints) < 2:
        return waypoints * num_frames

    wp = np.array(waypoints)  # (N, 3)
    # Compute cumulative arc-length for parameterisation
    diffs = np.diff(wp, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    cum_lengths = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total_length = cum_lengths[-1]
    if total_length == 0:
        return [tuple(wp[0])] * num_frames  # type: ignore[arg-type]

    # Sample uniformly along arc length
    sample_dists = np.linspace(0, total_length, num_frames)
    positions: List[Tuple[float, float, float]] = []
    for d in sample_dists:
        seg_idx = int(np.searchsorted(cum_lengths, d, side="right") - 1)
        seg_idx = min(seg_idx, len(wp) - 2)
        t = (
            (d - cum_lengths[seg_idx]) / seg_lengths[seg_idx]
            if seg_lengths[seg_idx] > 0
            else 0.0
        )
        pos = wp[seg_idx] + t * diffs[seg_idx]
        positions.append((float(pos[0]), float(pos[1]), float(pos[2])))
    return positions


# ---------------------------------------------------------------------------
# Domain Randomization setup
# ---------------------------------------------------------------------------


def _configure_domain_randomization() -> None:
    """Set up Replicator Domain Randomization nodes.

    Randomises:
    - Light intensity and colour temperature
    - Obstacle positions (scatter)
    - Floor textures
    """
    import omni.replicator.core as rep  # noqa: E402

    # Light randomization
    lights = rep.get.prims(path_pattern="/World/Warehouse/Lights/.*")
    with lights:
        rep.randomizer.light(
            intensity=rep.distribution.uniform(500.0, 5000.0),
            color_temperature=rep.distribution.uniform(3000.0, 7500.0),
        )

    # Obstacle scatter
    obstacles = rep.get.prims(path_pattern="/World/Obstacles/.*")
    with obstacles:
        rep.randomizer.scatter(
            surface=rep.get.prims(path_pattern="/World/Warehouse/Floor"),
            check_for_collisions=True,
        )

    # Floor texture randomization
    floor = rep.get.prims(path_pattern="/World/Warehouse/Floor")
    with floor:
        rep.randomizer.texture(
            textures=[
                "omniverse://localhost/NVIDIA/Assets/Isaac/Materials/"
                "Textures/Concrete_Polished.mdl",
                "omniverse://localhost/NVIDIA/Assets/Isaac/Materials/"
                "Textures/Concrete_Worn.mdl",
                "omniverse://localhost/NVIDIA/Assets/Isaac/Materials/"
                "Textures/Epoxy_Grey.mdl",
                "omniverse://localhost/NVIDIA/Assets/Isaac/Materials/"
                "Textures/Industrial_Tile.mdl",
            ]
        )

    logger.info("Domain Randomization configured (light, scatter, texture).")


# ---------------------------------------------------------------------------
# Data capture
# ---------------------------------------------------------------------------


def _save_frame_data(
    dirs: Dict[str, Path],
    frame_id: int,
    rgb_data: np.ndarray,
    lidar_data: np.ndarray,
    depth_data: np.ndarray,
    bbox_data: List[Dict[str, Any]],
    odometry_data: Dict[str, Any],
) -> None:
    """Persist one frame of sensor data to disk.

    - RGB  -> PNG via PIL
    - LiDAR -> NPY (point cloud)
    - Depth -> EXR via OpenEXR (falls back to NPY if unavailable)
    - BBox  -> JSON
    - Odom  -> JSON
    """
    tag = f"frame_{frame_id:05d}"

    # RGB
    from PIL import Image  # noqa: E402

    Image.fromarray(rgb_data).save(dirs["rgb"] / f"{tag}.png")

    # LiDAR
    np.save(dirs["lidar"] / f"{tag}.npy", lidar_data)

    # Depth — try EXR, fall back to NPY
    try:
        import OpenEXR  # noqa: E402, F401
        import Imath

        exr_path = str(dirs["depth"] / f"{tag}.exr")
        header = OpenEXR.Header(depth_data.shape[1], depth_data.shape[0])
        half_chan = Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
        header["channels"] = {"Z": half_chan}
        out = OpenEXR.OutputFile(exr_path, header)
        out.writePixels({"Z": depth_data.astype(np.float32).tobytes()})
        out.close()
    except ImportError:
        np.save(dirs["depth"] / f"{tag}.npy", depth_data)

    # BBox
    (dirs["bbox"] / f"{tag}.json").write_text(json.dumps(bbox_data, indent=2))

    # Odometry
    (dirs["odometry"] / f"{tag}.json").write_text(
        json.dumps(odometry_data, indent=2)
    )


# ---------------------------------------------------------------------------
# Main collection loop
# ---------------------------------------------------------------------------


def collect_data(args: argparse.Namespace) -> None:
    """Run the Replicator data-collection pipeline.

    Parameters
    ----------
    args:
        Parsed CLI arguments.
    """
    simulation_app = SimulationApp({"headless": args.headless})

    # Deferred imports
    import omni.isaac.core.utils.stage as stage_utils  # noqa: E402
    import omni.replicator.core as rep  # noqa: E402
    from omni.isaac.core import World  # noqa: E402
    from omni.isaac.sensor import Camera, IMUSensor, LidarRtx  # noqa: E402

    world = World(stage_units_in_meters=1.0)

    # Load scene
    scene_path = args.scene
    if not Path(scene_path).exists():
        logger.error("Scene file not found: %s", scene_path)
        simulation_app.close()
        sys.exit(1)

    logger.info("Loading scene: %s", scene_path)
    stage_utils.add_reference_to_stage(usd_path=scene_path, prim_path="/World")

    # Sensor handles
    lidar = LidarRtx(prim_path="/World/Robot/Sensors/Lidar", name="lidar")
    rgb_cam = Camera(
        prim_path="/World/Robot/Sensors/RGBCamera",
        resolution=(640, 480),
        frequency=30,
    )
    depth_cam = Camera(
        prim_path="/World/Robot/Sensors/DepthCamera",
        resolution=(640, 480),
        frequency=30,
    )
    imu = IMUSensor(prim_path="/World/Robot/Sensors/IMU", name="imu")

    # Replicator writer
    output_dir = Path(args.output_dir)
    dirs = _ensure_output_dirs(output_dir)
    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(output_dir=str(output_dir), rgb=True, distance_to_image_plane=True)
    writer.attach([rgb_cam._render_product_path])  # type: ignore[attr-defined]

    # Domain randomization
    _configure_domain_randomization()

    # Generate robot path
    rng = np.random.default_rng(seed=args.seed)
    waypoints = _generate_waypoints(rng)
    positions = _interpolate_path(waypoints, args.num_frames)

    world.reset()
    logger.info("Starting data collection: %d frames ...", args.num_frames)

    try:
        from tqdm import tqdm

        frame_iter = tqdm(range(args.num_frames), desc="Collecting", unit="frame")
    except ImportError:
        logger.warning("tqdm not installed; progress bar disabled.")
        frame_iter = range(args.num_frames)

    for frame_id in frame_iter:
        # Move robot to next position
        robot_prim = world.stage.GetPrimAtPath("/World/Robot")
        if robot_prim.IsValid():
            from pxr import Gf  # noqa: E402

            pos = positions[frame_id]
            robot_prim.GetAttribute("xformOp:translate").Set(
                Gf.Vec3d(pos[0], pos[1], pos[2])
            )

        # Trigger domain randomization
        rep.orchestrator.step()

        # Step the simulation
        world.step(render=True)

        # Capture sensor data
        rgb_data = rgb_cam.get_rgba()[:, :, :3]  # drop alpha
        lidar_data = lidar.get_point_cloud()
        depth_data = depth_cam.get_depth()

        # Bounding boxes from Replicator annotations
        bbox_data: List[Dict[str, Any]] = []
        try:
            annot = rep.AnnotatorRegistry.get_annotator("bounding_box_2d_tight")
            annot.attach([rgb_cam._render_product_path])  # type: ignore[attr-defined]
            bb_raw = annot.get_data()
            if bb_raw is not None:
                for bb in bb_raw.get("data", []):
                    bbox_data.append(
                        {
                            "class": bb.get("semanticLabel", "unknown"),
                            "x_min": int(bb["x_min"]),
                            "y_min": int(bb["y_min"]),
                            "x_max": int(bb["x_max"]),
                            "y_max": int(bb["y_max"]),
                        }
                    )
        except Exception:
            logger.debug("BBox annotation unavailable for frame %d", frame_id)

        # Odometry from IMU
        imu_reading = imu.get_sensor_reading()
        odometry_data: Dict[str, Any] = {
            "frame": frame_id,
            "position": list(positions[frame_id]),
            "linear_acceleration": (
                imu_reading.lin_acc.tolist()
                if hasattr(imu_reading, "lin_acc")
                else [0.0, 0.0, 0.0]
            ),
            "angular_velocity": (
                imu_reading.ang_vel.tolist()
                if hasattr(imu_reading, "ang_vel")
                else [0.0, 0.0, 0.0]
            ),
        }

        _save_frame_data(
            dirs, frame_id, rgb_data, lidar_data, depth_data, bbox_data, odometry_data
        )

    logger.info("Collection complete — %d frames saved to %s", args.num_frames, output_dir)
    simulation_app.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Collect sensor data with Isaac Sim Replicator and Domain Randomization",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=DEFAULT_SCENE,
        help="Path to the warehouse scene USD file.",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=DEFAULT_NUM_FRAMES,
        help="Number of frames to capture.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Root directory for captured data.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without a visible GUI.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for path generation and DR.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    collect_data(parse_args())
