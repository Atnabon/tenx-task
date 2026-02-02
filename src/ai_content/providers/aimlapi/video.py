"""
AIMLAPI Video provider.

Supports video generation via the AIMLAPI gateway (Kling, Wan).
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

from ai_content.core.registry import ProviderRegistry
from ai_content.core.result import GenerationResult
from ai_content.providers.aimlapi.client import AIMLAPIClient
from ai_content.config import get_settings

logger = logging.getLogger(__name__)


@ProviderRegistry.register_video("aimlapi")
class AIMLAPIVideoProvider:
    """
    Video provider using the AIMLAPI gateway.

    Supports models like KlingAI and Alibaba Wan via a unified interface.
    """

    name = "aimlapi"
    supports_image_to_video = False  # To be implemented
    max_duration_seconds = 10

    def __init__(self):
        self.settings = get_settings().aimlapi
        self.client = AIMLAPIClient()

    async def generate(
        self,
        prompt: str,
        *,
        aspect_ratio: str = "16:9",
        duration_seconds: int = 5,
        first_frame_url: str | None = None,
        output_path: str | None = None,
        **kwargs,
    ) -> GenerationResult:
        """
        Generate video using AIMLAPI.
        """
        logger.info(f"🎬 AIMLAPI: Generating video")
        logger.debug(f"   Prompt: {prompt[:50]}...")

        try:
            # Build payload
            payload = {
                "model": "kling-video/v1/standard/text-to-video",
                "prompt": prompt,
            }

            if aspect_ratio:
                payload["aspect_ratio"] = aspect_ratio
            if duration_seconds:
                payload["duration"] = duration_seconds

            # Submit generation
            result = await self.client.submit_generation(
                "/v2/video/generations",
                payload,
            )

            # Standard AIML v2 pattern
            generation_id = result.get("id") or result.get("generation_id")
            
            if not generation_id:
                return GenerationResult(
                    success=False,
                    provider=self.name,
                    content_type="video",
                    error=f"No generation ID in response: {result}",
                )

            # Poll for completion
            status = await self.client.wait_for_completion(
                "/v2/video/generations",
                generation_id,
            )

            # Extract video URL
            video_url = self._extract_video_url(status)
            if not video_url:
                return GenerationResult(
                    success=False,
                    provider=self.name,
                    content_type="video",
                    error="No video URL in response",
                    generation_id=generation_id,
                )

            # Download
            video_data = await self.client.download_file(video_url)

            # Save
            if output_path:
                file_path = Path(output_path)
            else:
                output_dir = get_settings().output_dir
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                file_path = output_dir / f"aiml_video_{timestamp}.mp4"

            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_bytes(video_data)

            logger.info(f"✅ AIMLAPI: Saved to {file_path}")

            return GenerationResult(
                success=True,
                provider=self.name,
                content_type="video",
                file_path=file_path,
                data=video_data,
                generation_id=generation_id,
                metadata={
                    "prompt": prompt,
                    "model": self.settings.kling_model,
                },
            )

        except Exception as e:
            logger.error(f"AIMLAPI video generation failed: {e}")
            return GenerationResult(
                success=False,
                provider=self.name,
                content_type="video",
                error=str(e),
            )

    def _extract_video_url(self, status: dict) -> str | None:
        """Extract video URL from status response."""
        data = status.get("data", {})
        if isinstance(data, dict):
            task_result = data.get("task_result", {})
            if isinstance(task_result, dict):
                videos = task_result.get("videos", [])
                if videos and isinstance(videos, list):
                    return videos[0].get("url")
        
        # Fallback patterns
        for key in ["video_url", "url", "output"]:
            if key in status:
                val = status[key]
                if isinstance(val, str) and val.startswith("http"):
                    return val
                if isinstance(val, dict):
                    return val.get("url") or val.get("video_url")
        return None
