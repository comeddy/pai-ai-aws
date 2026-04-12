"""Isaac Sim Warehouse Scene Builder for Physical AI Workshop.

Creates a warehouse environment with randomized obstacles and a Nova Carter
robot equipped with LiDAR, RGB camera, Depth camera, and IMU sensors.

The scene is constructed programmatically so that workshop participants can
experiment with different obstacle counts, seeds, and sensor configurations
before collecting training data with ``replicator_collect.py``.

Usage inside the Isaac Sim container::

    ./isaac-sim.sh --exec lab/data/warehouse_scene.py
    ./isaac-sim.sh --exec lab/data/warehouse_scene.py --headless --num-obstacles 30 --seed 7

Requirements:
    - NVIDIA Isaac Sim 2023.1+ container
    - Omniverse Nucleus with default asset library mounted
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Isaac Sim bootstrap — must happen before any other Omniverse import
# ---------------------------------------------------------------------------
from isaacsim import SimulationApp

logger = logging.getLogger(__name__)

# -- Asset catalog ---------------------------------------------------------

WAREHOUSE_USD = (
    "omniverse://localhost/NVIDIA/Assets/Isaac/Environments/"
    "Warehouse/full_warehouse.usd"
)

NOVA_CARTER_USD = (
    "omniverse://localhost/NVIDIA/Assets/Isaac/Robots/Carter/nova_carter.usd"
)

OBSTACLE_ASSETS: Dict[str, str] = {
    "shelf": (
        "omniverse://localhost/NVIDIA/Assets/Isaac/Environments/"
        "Warehouse/Props/Shelf.usd"
    ),
    "box": (
        "omniverse://localhost/NVIDIA/Assets/Isaac/Environments/"
        "Warehouse/Props/Box.usd"
    ),
    "pallet": (
        "omniverse://localhost/NVIDIA/Assets/Isaac/Environments/"
        "Warehouse/Props/Pallet.usd"
    ),
}

# -- Defaults ---------------------------------------------------------------

DEFAULT_NUM_OBSTACLES = 15
DEFAULT_SEED = 42
DEFAULT_OUTPUT = "output/warehouse_scene.usd"

ARENA_X_RANGE: Tuple[float, float] = (-10.0, 10.0)
ARENA_Y_RANGE: Tuple[float, float] = (-10.0, 10.0)

CAMERA_RESOLUTION: Tuple[int, int] = (640, 480)
CAMERA_FREQUENCY: int = 30


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _euler_z_to_quaternion(angle_deg: float) -> Tuple[float, float, float, float]:
    """Convert a yaw-only Euler angle (degrees) to a (w, x, y, z) quaternion."""
    half = np.radians(angle_deg) / 2.0
    return (float(np.cos(half)), 0.0, 0.0, float(np.sin(half)))


def _place_obstacles(
    num_obstacles: int,
    seed: int,
    *,
    x_range: Tuple[float, float] = ARENA_X_RANGE,
    y_range: Tuple[float, float] = ARENA_Y_RANGE,
) -> List[Dict]:
    """Generate randomised obstacle placements.

    Returns a list of dicts with keys ``prim_path``, ``usd_path``,
    ``translation``, and ``orientation`` ready for ``create_prim``.
    """
    rng = np.random.default_rng(seed=seed)
    obstacle_keys = list(OBSTACLE_ASSETS.keys())
    placements: List[Dict] = []

    for i in range(num_obstacles):
        obs_type = str(rng.choice(obstacle_keys))
        x = float(rng.uniform(*x_range))
        y = float(rng.uniform(*y_range))
        yaw = float(rng.uniform(0.0, 360.0))
        placements.append(
            {
                "prim_path": f"/World/Obstacles/{obs_type}_{i}",
                "usd_path": OBSTACLE_ASSETS[obs_type],
                "translation": (x, y, 0.0),
                "orientation": _euler_z_to_quaternion(yaw),
            }
        )

    return placements


# ---------------------------------------------------------------------------
# Main scene builder
# ---------------------------------------------------------------------------


def create_warehouse_scene(args: argparse.Namespace) -> None:
    """Build a warehouse scene with obstacles and a sensor-equipped robot.

    Parameters
    ----------
    args:
        Parsed CLI arguments containing ``headless``, ``num_obstacles``,
        ``seed``, and ``output``.
    """
    # 1. Launch the SimulationApp -------------------------------------------
    logger.info("Launching SimulationApp (headless=%s) ...", args.headless)
    simulation_app = SimulationApp({"headless": args.headless})

    # Deferred Omniverse imports (only available after SimulationApp init)
    import omni.usd  # noqa: E402
    import omni.isaac.core.utils.stage as stage_utils  # noqa: E402
    from omni.isaac.core import World  # noqa: E402
    from omni.isaac.core.utils.prims import create_prim  # noqa: E402
    from omni.isaac.sensor import Camera, IMUSensor, LidarRtx  # noqa: E402

    world = World(stage_units_in_meters=1.0)
    logger.info("World created (stage units = metres).")

    # 2. Load warehouse environment -----------------------------------------
    logger.info("Loading warehouse environment USD ...")
    stage_utils.add_reference_to_stage(
        usd_path=WAREHOUSE_USD,
        prim_path="/World/Warehouse",
    )

    # 3. Place random obstacles ---------------------------------------------
    placements = _place_obstacles(args.num_obstacles, args.seed)
    logger.info("Placing %d obstacles (seed=%d) ...", len(placements), args.seed)
    for p in placements:
        create_prim(
            prim_path=p["prim_path"],
            usd_path=p["usd_path"],
            translation=p["translation"],
            orientation=p["orientation"],
        )

    # 4. Add Nova Carter robot ----------------------------------------------
    logger.info("Adding Nova Carter robot ...")
    stage_utils.add_reference_to_stage(
        usd_path=NOVA_CARTER_USD,
        prim_path="/World/Robot",
    )

    # 5. Attach sensors to the robot ----------------------------------------
    logger.info("Attaching sensors (LiDAR, RGB, Depth, IMU) ...")

    _lidar = LidarRtx(
        prim_path="/World/Robot/Sensors/Lidar",
        name="lidar",
    )

    _rgb_camera = Camera(
        prim_path="/World/Robot/Sensors/RGBCamera",
        resolution=CAMERA_RESOLUTION,
        frequency=CAMERA_FREQUENCY,
    )

    _depth_camera = Camera(
        prim_path="/World/Robot/Sensors/DepthCamera",
        resolution=CAMERA_RESOLUTION,
        frequency=CAMERA_FREQUENCY,
    )

    _imu = IMUSensor(
        prim_path="/World/Robot/Sensors/IMU",
        name="imu",
    )

    # 6. Export scene to USD ------------------------------------------------
    output_path = args.output or DEFAULT_OUTPUT
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        logger.error("Failed to obtain USD stage; cannot export.")
        simulation_app.close()
        sys.exit(1)

    stage.Export(output_path)
    logger.info("Scene exported to %s", output_path)

    # 7. Optionally keep the viewer open ------------------------------------
    if not args.headless:
        logger.info("Entering interactive loop — close the window to exit.")
        while simulation_app.is_running():
            world.step(render=True)

    simulation_app.close()
    logger.info("SimulationApp closed.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build a warehouse scene for the Physical AI Workshop",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without a visible GUI (for CI / cloud).",
    )
    parser.add_argument(
        "--num-obstacles",
        type=int,
        default=DEFAULT_NUM_OBSTACLES,
        help="Number of random obstacles to place in the scene.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for reproducible obstacle layouts.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path for the exported USD scene file.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    create_warehouse_scene(parse_args())
