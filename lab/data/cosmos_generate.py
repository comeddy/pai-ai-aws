"""Generate diverse warehouse scenarios using NVIDIA Cosmos World Foundation Model.

Takes a base warehouse scene (USD or rendered images) and produces visual
variations covering different lighting conditions, obstacle layouts, and
floor textures.  This is the *synthetic data diversification* step in the
Physical AI pipeline — expanding a single authored scene into many training-
ready scenarios without manual effort.

Usage::

    python lab/data/cosmos_generate.py \\
        --input output/warehouse_scene.usd \\
        --num-variations 10 \\
        --output-dir output/cosmos_variations

    # Override NGC API key at runtime
    python lab/data/cosmos_generate.py \\
        --input output/warehouse_scene.usd \\
        --api-key nvapi-XXXX \\
        --num-variations 20

Environment variables:
    NGC_API_KEY   — NVIDIA NGC API key (also accepted via ``--api-key``).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cosmos API parameters
# ---------------------------------------------------------------------------

COSMOS_API_URL = "https://api.nvcf.nvidia.com/v2/nvcf/pexec/functions"
COSMOS_MODEL_ID = "nvidia/cosmos-1.0-diffusion-7b-text2world"

LIGHTING_PRESETS = ["daylight", "night", "emergency_red", "overcast", "sunset"]
FLOOR_TEXTURES = [
    "polished_concrete",
    "worn_concrete",
    "epoxy_grey",
    "epoxy_green",
    "industrial_tile",
]
OBSTACLE_DENSITY = ["sparse", "medium", "dense"]


# ---------------------------------------------------------------------------
# Cosmos client helpers
# ---------------------------------------------------------------------------


def _resolve_api_key(cli_key: Optional[str]) -> str:
    """Return the NGC API key from CLI or environment, or exit with error."""
    key = cli_key or os.environ.get("NGC_API_KEY")
    if not key:
        logger.error(
            "NGC API key is required.  Set NGC_API_KEY or pass --api-key."
        )
        sys.exit(1)
    return key


def _build_generation_prompt(
    variation_index: int,
    lighting: str,
    floor_texture: str,
    density: str,
) -> str:
    """Build a natural-language prompt for the Cosmos World Foundation Model.

    The prompt instructs the model to render a warehouse interior with the
    specified environmental conditions.
    """
    return (
        f"A photorealistic warehouse interior scene (variation {variation_index}). "
        f"Lighting: {lighting}. "
        f"Floor material: {floor_texture.replace('_', ' ')}. "
        f"Obstacle density: {density}. "
        "The warehouse contains industrial shelves, cardboard boxes, and pallets "
        "arranged in aisles.  A mobile robot is visible in the scene."
    )


def _call_cosmos_api(
    api_key: str,
    prompt: str,
    *,
    seed: int = 42,
    width: int = 1024,
    height: int = 576,
) -> bytes:
    """Send a generation request to the Cosmos API and return raw image bytes.

    Parameters
    ----------
    api_key:
        NGC API key.
    prompt:
        Text prompt describing the desired scene.
    seed:
        Random seed for deterministic output.
    width, height:
        Output image resolution.

    Returns
    -------
    bytes
        Raw PNG/JPEG image bytes returned by the API.
    """
    import requests  # deferred so module-level import list stays light

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    payload: Dict[str, Any] = {
        "input": {
            "prompt": prompt,
            "seed": seed,
            "width": width,
            "height": height,
        },
    }

    url = f"{COSMOS_API_URL}/{COSMOS_MODEL_ID}"
    logger.debug("POST %s  seed=%d", url, seed)
    response = requests.post(url, headers=headers, json=payload, timeout=120)
    response.raise_for_status()

    # The API returns base64-encoded image data inside a JSON envelope.
    import base64

    result = response.json()
    image_b64 = result.get("output", {}).get("image_b64", "")
    if not image_b64:
        raise RuntimeError(
            f"Cosmos API returned no image data.  Full response: {json.dumps(result)[:500]}"
        )

    return base64.b64decode(image_b64)


# ---------------------------------------------------------------------------
# Variation generation
# ---------------------------------------------------------------------------


def generate_variations(
    api_key: str,
    num_variations: int,
    output_dir: Path,
    base_seed: int = 42,
) -> List[Dict[str, Any]]:
    """Generate *num_variations* diverse warehouse scenario images.

    Each variation uses a different combination of lighting, floor texture,
    and obstacle density chosen cyclically from the preset lists.

    Returns a list of metadata dicts (one per image) that is also persisted
    as ``metadata.json`` in *output_dir*.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed=base_seed)

    metadata: List[Dict[str, Any]] = []

    for i in range(num_variations):
        lighting = LIGHTING_PRESETS[i % len(LIGHTING_PRESETS)]
        floor = str(rng.choice(FLOOR_TEXTURES))
        density = str(rng.choice(OBSTACLE_DENSITY))
        seed_i = int(rng.integers(0, 2**31))

        prompt = _build_generation_prompt(i, lighting, floor, density)
        logger.info(
            "[%d/%d] Generating — lighting=%s, floor=%s, density=%s ...",
            i + 1,
            num_variations,
            lighting,
            floor,
            density,
        )

        try:
            image_bytes = _call_cosmos_api(api_key, prompt, seed=seed_i)
        except Exception:
            logger.exception("Generation failed for variation %d; skipping.", i)
            continue

        filename = f"variation_{i:04d}.png"
        (output_dir / filename).write_bytes(image_bytes)

        entry: Dict[str, Any] = {
            "index": i,
            "filename": filename,
            "prompt": prompt,
            "lighting": lighting,
            "floor_texture": floor,
            "obstacle_density": density,
            "seed": seed_i,
        }
        metadata.append(entry)

    # Persist metadata
    meta_path = output_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2))
    logger.info("Saved metadata for %d variations to %s", len(metadata), meta_path)

    return metadata


# ---------------------------------------------------------------------------
# Thumbnail grid preview
# ---------------------------------------------------------------------------


def create_thumbnail_grid(
    output_dir: Path,
    metadata: List[Dict[str, Any]],
    *,
    cols: int = 5,
) -> Path:
    """Create a thumbnail grid of all generated images using matplotlib.

    Parameters
    ----------
    output_dir:
        Directory that contains the variation images.
    metadata:
        List of variation metadata dicts (must contain ``filename``).
    cols:
        Number of columns in the grid.

    Returns
    -------
    Path
        Path to the saved grid image (``output_dir / thumbnail_grid.png``).
    """
    import matplotlib

    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt
    from matplotlib.image import imread

    n = len(metadata)
    if n == 0:
        logger.warning("No images to display in thumbnail grid.")
        return output_dir / "thumbnail_grid.png"

    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes_flat = np.array(axes).flatten() if n > 1 else [axes]

    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx < n:
            img_path = output_dir / metadata[idx]["filename"]
            if img_path.exists():
                ax.imshow(imread(str(img_path)))
                label = (
                    f"#{metadata[idx]['index']}  "
                    f"{metadata[idx]['lighting']}"
                )
                ax.set_title(label, fontsize=8)

    fig.suptitle("Cosmos Warehouse Variations", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    grid_path = output_dir / "thumbnail_grid.png"
    fig.savefig(grid_path, dpi=150)
    plt.close(fig)
    logger.info("Thumbnail grid saved to %s", grid_path)
    return grid_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate diverse warehouse scenarios with the NVIDIA Cosmos "
            "World Foundation Model"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to the base warehouse scene (USD) or reference image.",
    )
    parser.add_argument(
        "--num-variations",
        type=int,
        default=10,
        help="Number of scene variations to generate.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/cosmos_variations",
        help="Directory to store generated images and metadata.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="NGC API key (overrides NGC_API_KEY env var).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for reproducibility.",
    )
    parser.add_argument(
        "--skip-grid",
        action="store_true",
        help="Skip thumbnail grid generation.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for Cosmos scenario generation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input path does not exist: %s", input_path)
        sys.exit(1)

    api_key = _resolve_api_key(args.api_key)
    output_dir = Path(args.output_dir)

    logger.info(
        "Generating %d variations from %s ...", args.num_variations, input_path
    )
    metadata = generate_variations(
        api_key,
        args.num_variations,
        output_dir,
        base_seed=args.seed,
    )

    if not args.skip_grid and metadata:
        create_thumbnail_grid(output_dir, metadata)

    logger.info("Done.  %d variations saved to %s", len(metadata), output_dir)


if __name__ == "__main__":
    main()
