from __future__ import annotations

from pathlib import Path

import cv2


def cut_video(input_path: str, output_path: str, start_time: float, end_time: float | None = None) -> None:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open input video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = int(start_time * fps)
    end_frame = total_frames if end_time is None else min(int(end_time * fps), total_frames)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    for _ in range(start_frame, end_frame):
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)

    cap.release()
    out.release()
    print(f"Video clipping complete. Saved to: {output_path}")


if __name__ == "__main__":
    sample_dir = Path(__file__).resolve().parent.parent / "samples"
    cut_video(
        input_path=str(sample_dir / "normal_monitoring_sample.mp4"),
        output_path=str(sample_dir / "clipped_sample.mp4"),
        start_time=2.0,
        end_time=8.0,
    )
