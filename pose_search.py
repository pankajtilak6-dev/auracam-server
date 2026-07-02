"""
pose_search.py — Search and download pose images using Bing Images (via icrawler),
then auto-generate wireframe overlays using the existing WireframeGenerator pipeline.

This module provides:
  - PoseSearcher.search(query, max_results) → list[SearchedPose]
  - SearchedPose dataclass: id, name, image_path, wireframe_path
"""

from __future__ import annotations

import hashlib
import logging
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from icrawler.builtin import BingImageCrawler

from wireframe_generator import WireframeGenerator

logger = logging.getLogger(__name__)


@dataclass
class SearchedPose:
    id: str
    name: str
    image_path: str
    wireframe_path: str | None = None
    thumbnail_url: str = field(default="")


class PoseSearcher:
    """Searches for pose images using Bing Images and generates wireframes."""

    def __init__(
        self,
        search_cache_dir: str | Path = "search_cache",
        wireframe_generator: WireframeGenerator | None = None,
    ) -> None:
        self.search_cache_dir = Path(search_cache_dir)
        self.search_cache_dir.mkdir(parents=True, exist_ok=True)
        self._wf_gen = wireframe_generator or WireframeGenerator(
            cache_dir=self.search_cache_dir / "wireframes"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(self, query: str, max_results: int = 8) -> list[SearchedPose]:
        """Search Bing Images for *query* and return up to *max_results* poses
        with auto-generated wireframe overlays.

        Parameters
        ----------
        query : str
            Search term, e.g. "aesthetic couple poses pinterest".
        max_results : int
            How many images to download (default 8, max 20).
        """
        max_results = min(max_results, 20)
        query_slug = self._slug(query)
        download_dir = self.search_cache_dir / query_slug
        download_dir.mkdir(parents=True, exist_ok=True)

        # Download images if not already cached
        existing = list(download_dir.glob("*.jpg")) + list(download_dir.glob("*.png")) + list(download_dir.glob("*.jpeg"))
        if len(existing) < max_results:
            logger.info("Searching Bing Images for: %s", query)
            try:
                crawler = BingImageCrawler(
                    storage={"root_dir": str(download_dir)},
                    log_level=logging.WARNING,
                )
                crawler.crawl(
                    keyword=f"{query} pose aesthetic",
                    max_num=max_results,
                    filters={"type": "photo", "size": "medium"},
                )
            except Exception:
                logger.exception("Image crawl failed for query: %s", query)

        # Re-scan after download
        image_files = sorted(
            list(download_dir.glob("*.jpg"))
            + list(download_dir.glob("*.jpeg"))
            + list(download_dir.glob("*.png"))
        )[:max_results]

        if not image_files:
            logger.warning("No images found for query: %s", query)
            return []

        # Build pose objects and generate wireframes
        results: list[SearchedPose] = []
        for idx, img_path in enumerate(image_files):
            pose_id = f"search_{query_slug}_{idx}"
            name = self._humanize(query, idx)

            # Generate wireframe from local image path
            wf_path = self._generate_wireframe_from_file(pose_id, img_path)

            results.append(
                SearchedPose(
                    id=pose_id,
                    name=name,
                    image_path=str(img_path),
                    wireframe_path=wf_path,
                )
            )
            logger.info("Pose %s ready (wireframe: %s)", pose_id, wf_path or "N/A")

        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _generate_wireframe_from_file(
        self, pose_id: str, image_path: Path
    ) -> str | None:
        """Generate a wireframe PNG from a *local* image file."""
        import cv2

        cached = self._wf_gen.get_wireframe_path(pose_id)
        if cached:
            return cached

        bgr = cv2.imread(str(image_path))
        if bgr is None:
            logger.warning("Could not read image: %s", image_path)
            return None

        wireframe_pil = self._wf_gen._process_image(bgr)
        if wireframe_pil is None:
            return None

        out_path = self._wf_gen.cache_dir / f"{pose_id}.png"
        wireframe_pil.save(str(out_path), "PNG")
        self._wf_gen._generated[pose_id] = str(out_path)
        return str(out_path)

    @staticmethod
    def _slug(text: str) -> str:
        """Convert query to a safe directory name."""
        slug = re.sub(r"[^\w\s-]", "", text.lower())
        slug = re.sub(r"[\s_-]+", "_", slug).strip("_")
        return slug[:50] or "search"

    @staticmethod
    def _humanize(query: str, idx: int) -> str:
        """Create a human-readable pose name from the query."""
        words = query.replace("pinterest", "").replace("aesthetic", "").strip().title()
        return f"{words} #{idx + 1}"
