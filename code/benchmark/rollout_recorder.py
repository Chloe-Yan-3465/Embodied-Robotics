from __future__ import annotations

from pathlib import Path
from typing import Any

import imageio
import numpy as np


class RolloutRecorder:
    """Optional in-memory recorder for policy-observation RGB frames."""

    def __init__(self) -> None:
        self._frames: list[np.ndarray] = []
        self._frame_shape: tuple[int, int, int] | None = None

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    @property
    def resolution(self) -> tuple[int, int]:
        if self._frame_shape is None:
            raise RuntimeError("Recorder has no frames")
        return (self._frame_shape[1], self._frame_shape[0])

    @property
    def first_frame(self) -> np.ndarray:
        if not self._frames:
            raise RuntimeError("Recorder has no frames")
        return self._frames[0].copy()

    @property
    def last_frame(self) -> np.ndarray:
        if not self._frames:
            raise RuntimeError("Recorder has no frames")
        return self._frames[-1].copy()

    def add_frame(self, base_rgb: np.ndarray) -> None:
        frame = np.asarray(base_rgb)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                f"Expected uint8 RGB frame shaped [height,width,3], got "
                f"dtype={frame.dtype}, shape={frame.shape}"
            )
        if self._frame_shape is None:
            self._frame_shape = frame.shape
        elif frame.shape != self._frame_shape:
            raise ValueError(
                f"Frame shape changed from {self._frame_shape} to {frame.shape}"
            )
        self._frames.append(np.ascontiguousarray(frame).copy())

    def save_mp4(self, path: str | Path, *, fps: float = 20.0) -> dict[str, Any]:
        if not self._frames:
            raise RuntimeError("Cannot save an empty rollout")
        if not np.isfinite(fps) or fps <= 0.0:
            raise ValueError("FPS must be finite and positive")
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(
            output_path,
            format="FFMPEG",
            mode="I",
            fps=float(fps),
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=None,
            ffmpeg_log_level="error",
        )
        try:
            for frame in self._frames:
                writer.append_data(frame)
        finally:
            writer.close()
        if not output_path.is_file() or output_path.stat().st_size <= 0:
            raise RuntimeError(f"Video encoder did not create a valid file: {output_path}")

        reader = imageio.get_reader(output_path, format="FFMPEG")
        try:
            metadata = reader.get_meta_data()
            encoded_frame_count = int(reader.count_frames())
            decoded_first = np.asarray(reader.get_data(0), dtype=np.uint8)
            decoded_last = np.asarray(
                reader.get_data(encoded_frame_count - 1), dtype=np.uint8
            )
        finally:
            reader.close()
        encoded_fps = float(metadata["fps"])
        encoded_size = tuple(int(value) for value in metadata["size"])
        first_frame_mae = float(
            np.mean(
                np.abs(
                    decoded_first.astype(np.int16)
                    - self._frames[0].astype(np.int16)
                )
            )
        )
        last_frame_mae = float(
            np.mean(
                np.abs(
                    decoded_last.astype(np.int16)
                    - self._frames[-1].astype(np.int16)
                )
            )
        )
        return {
            "path": str(output_path.resolve()),
            "format": "mp4",
            "codec": "libx264",
            "source_frame_count": self.frame_count,
            "encoded_frame_count": encoded_frame_count,
            "fps": encoded_fps,
            "duration_seconds": encoded_frame_count / encoded_fps,
            "resolution": list(encoded_size),
            "file_size_bytes": output_path.stat().st_size,
            "first_frame_decode_mae": first_frame_mae,
            "last_frame_decode_mae": last_frame_mae,
            "visualization_resize": None,
        }
