from __future__ import annotations

from pathlib import Path

import cv2


def append_image_frames(video_path: str, output_path: str, insert_frames_dir: str) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open source video: {video_path}")

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width_video = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height_video = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames_original = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    insert_dir = Path(insert_frames_dir)
    insert_images = []
    min_width, min_height = width_video, height_video

    insert_files = sorted(
        path
        for path in insert_dir.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    )
    for path in insert_files:
        img = cv2.imread(str(path))
        if img is not None:
            height, width = img.shape[:2]
            min_width = min(min_width, width)
            min_height = min(min_height, height)
            insert_images.append((path.name, img))

    if not insert_images:
        raise ValueError("No insertable image frames were found.")

    target_width = min_width
    target_height = min_height
    print(f"Resizing video and images to: {target_width}x{target_height}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (target_width, target_height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_resized = cv2.resize(frame, (target_width, target_height))
        out.write(frame_resized)

    actual_insert_positions = []
    for idx, (name, img) in enumerate(insert_images):
        img_resized = cv2.resize(img, (target_width, target_height))
        out.write(img_resized)
        actual_insert_positions.append((name, total_frames_original + idx))

    cap.release()
    out.release()
    print(f"Insertion complete. Output saved to: {output_path}")

    print("\nInserted frame positions in the final video:")
    for name, final_frame in actual_insert_positions:
        final_time = final_frame / fps
        print(f" - Image '{name}' is at frame {final_frame} ({final_time:.2f} seconds)")


if __name__ == "__main__":
    sample_dir = Path(__file__).resolve().parent.parent / "samples"
    append_image_frames(
        video_path=str(sample_dir / "normal_monitoring_sample.mp4"),
        output_path=str(sample_dir / "augmented_monitoring_sample.mp4"),
        insert_frames_dir=str(sample_dir),
    )
