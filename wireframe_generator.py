"""
wireframe_generator.py — Auto-generate pose wireframe overlays from reference photos.

Pipeline:
  1. Download reference image from URL (Unsplash)
  2. OpenCV GrabCut to roughly isolate the person (centre-weighted rect)
  3. Apply segmentation mask
  4. Convert to grayscale
  5. GaussianBlur for noise reduction
  6. Canny edge detection
  7. Morphological dilation for thicker lines
  8. Create transparent RGBA PNG (white edges on transparent background)
"""

from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Self-contained pose database (mirrors the Flutter app's pose list)
# ---------------------------------------------------------------------------
POSE_DATABASE: list[dict] = []



class WireframeGenerator:
    """Generates stylised wireframe overlays from reference photos.

    Wireframes are cached on disk so they only need to be generated once.
    """

    def __init__(self, cache_dir: str | Path = "wireframe_cache") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._generated: dict[str, str] = {}  # pose_id → filepath

        # Pre-populate with any wireframes that already exist on disk.
        for pose in POSE_DATABASE:
            path = self.cache_dir / f"{pose['id']}.png"
            if path.exists():
                self._generated[pose["id"]] = str(path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_all(self, poses: list[dict] | None = None) -> dict[str, str]:
        """Generate wireframes for every pose in *poses* (defaults to the
        full ``POSE_DATABASE``).  Returns ``{pose_id: filepath}``."""

        poses = poses or POSE_DATABASE
        results: dict[str, str] = {}
        for pose in poses:
            try:
                path = self.generate_one(pose["id"], pose["image_url"])
                if path:
                    results[pose["id"]] = path
            except Exception:
                logger.exception("Failed to generate wireframe for %s", pose["id"])
        return results

    def generate_one(self, pose_id: str, image_url: str) -> str | None:
        """Generate a single wireframe and return its file path, or *None*
        on failure.  Skips generation if the wireframe is already cached."""

        # Return cached version if available.
        cached = self.get_wireframe_path(pose_id)
        if cached:
            return cached

        logger.info("Generating wireframe for pose '%s' …", pose_id)

        # 1. Download the reference image.
        image = self._download_image(image_url)
        if image is None:
            return None

        # 2-8. Run the vision pipeline.
        wireframe = self._process_image(image)
        if wireframe is None:
            return None

        # 9. Save as PNG.
        out_path = self.cache_dir / f"{pose_id}.png"
        wireframe.save(str(out_path), "PNG")
        self._generated[pose_id] = str(out_path)
        logger.info("Wireframe saved → %s", out_path)
        return str(out_path)

    def get_wireframe_path(self, pose_id: str) -> str | None:
        """Return the cached file path for *pose_id*, or *None*."""
        return self._generated.get(pose_id)

    @property
    def all_ready(self) -> bool:
        """True when wireframes have been generated for every pose."""
        return len(self._generated) >= len(POSE_DATABASE)

    @property
    def status(self) -> dict[str, bool]:
        """Per-pose generation status."""
        return {p["id"]: p["id"] in self._generated for p in POSE_DATABASE}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _download_image(url: str, timeout: int = 30) -> np.ndarray | None:
        """Download an image from *url* and return it as a BGR NumPy array."""
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            pil_img = Image.open(BytesIO(resp.content)).convert("RGB")
            # Convert PIL → OpenCV BGR.
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            logger.exception("Image download failed: %s", url)
            return None

    @staticmethod
    def _grabcut_mask(bgr_image: np.ndarray) -> np.ndarray:
        """Use GrabCut to build a rough person/foreground mask.

        Returns a uint8 binary mask (255 = foreground, 0 = background).
        """
        h, w = bgr_image.shape[:2]

        # Centre-weighted rectangle — assumes the subject fills most of the frame.
        margin_x = max(5, int(w * 0.05))
        margin_y = max(5, int(h * 0.05))
        rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        mask_gc = np.zeros((h, w), np.uint8)

        try:
            cv2.grabCut(bgr_image, mask_gc, rect, bgd_model, fgd_model, 5,
                        cv2.GC_INIT_WITH_RECT)
        except cv2.error:
            # Fall back to a full-frame mask if GrabCut fails.
            return np.full((h, w), 255, dtype=np.uint8)

        # Pixels marked as (probable) foreground.
        fg_mask = np.where((mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD),
                           255, 0).astype(np.uint8)

        # Morphological clean-up to fill small holes.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        return fg_mask

    def _process_image(self, bgr_image: np.ndarray) -> Image.Image | None:
        """Run the full segmentation → edge-detection pipeline.

        Returns a PIL RGBA ``Image`` (white edges on transparent bg).
        """
        try:
            h, w = bgr_image.shape[:2]

            # ── Step 2: GrabCut person isolation ──
            binary_mask = self._grabcut_mask(bgr_image)

            # ── Step 3: Apply mask to isolate the person ──
            masked = cv2.bitwise_and(bgr_image, bgr_image, mask=binary_mask)

            # ── Step 4: Grayscale ──
            gray = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)

            # ── Step 5: Gaussian blur (3×3) ──
            blurred = cv2.GaussianBlur(gray, (3, 3), 0)

            # ── Step 6: Canny edge detection (30, 100) ──
            edges = cv2.Canny(blurred, 30, 100)

            # Only keep edges inside the person mask.
            edges = cv2.bitwise_and(edges, edges, mask=binary_mask)

            # ── Step 7: Morphological dilation (2×2 kernel, 1 iteration) ──
            kernel = np.ones((2, 2), np.uint8)
            edges = cv2.dilate(edges, kernel, iterations=1)

            # ── Step 8: Build RGBA image ──
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            edge_pixels = edges > 0
            rgba[edge_pixels] = [255, 255, 255, 255]  # white, fully opaque

            return Image.fromarray(rgba, "RGBA")

        except Exception:
            logger.exception("Image processing pipeline failed")
            return None
