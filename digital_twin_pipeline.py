import os
import time
import cv2
import numpy as np

from twintrack.physics.engine import PhysicsEngine, ObjectParams, ObjectState, ObjectShape
from twintrack.physics.coordinate_transform import CoordinateTransform
from twintrack.vision.detector import MultiObjectDetector
from twintrack.fusion.adaptive_fusion import AdaptiveFusionController, TrackingMode
from twintrack.visualization.renderer import DigitalTwinRenderer
from twintrack.evaluation.metrics import TrackingMetrics


def process_video_stream(input_path, output_path, mode_type="real2sim", max_frames=500):
    print(f"Processing {mode_type.upper()} pipeline: {input_path} -> {output_path}")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Could not open input video {input_path}")
        return False

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 0:
        fps = 30.0

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (1920, 540))

    coords = CoordinateTransform(image_width=width, image_height=height)
    physics = PhysicsEngine(use_gui=False)
    detector = MultiObjectDetector(noise_std=2.0)
    fusion = AdaptiveFusionController(physics_engine=physics, coord_transform=coords, dt=1.0/fps)
    renderer = DigitalTwinRenderer(width=width, height=height)
    metrics = TrackingMetrics()

    init_pos = coords.pixel_to_3d(width / 2.0, height / 2.0)
    physics.spawn_object("target", ObjectParams(shape=ObjectShape.SPHERE, mass=1.0, radius=0.15), ObjectState(position=init_pos))

    frame_idx = 0
    start_time = time.time()

    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        if mode_type == "sim2real" and 60 <= (frame_idx % 180) <= 120:
            vision_res = {"valid": False, "center": None, "bbox": None, "confidence": 0.0}
            is_occluded = True
        else:
            raw_res = detector.detect_single(frame)
            vision_res = raw_res
            is_occluded = not vision_res.get("valid", False)

        fusion_dict = fusion.update({"target": vision_res})
        res = fusion_dict.get("target", {})

        center = res.get("center", (width / 2.0, height / 2.0))
        sim_center = res.get("sim_center", center)
        mode = res.get("mode", TrackingMode.INITIALIZING)
        mode_str = mode.value if hasattr(mode, "value") else str(mode)

        gt_pos = center if vision_res.get("valid") else sim_center

        metrics.record_frame(
            frame_idx=frame_idx,
            gt_pos=gt_pos,
            vision_pos=vision_res.get("center") if vision_res.get("valid") else None,
            fused_pos=center,
            physics_pos=sim_center,
            is_occluded=is_occluded,
            mode=mode_str,
            confidence=res.get("confidence", 0.0)
        )

        display = renderer.create_side_by_side(frame, vision_res, res, gt_pos, frame_idx)
        writer.write(display)

        if frame_idx % 50 == 0:
            print(f"  Frame {frame_idx:03d} | Mode: {mode_str:<18} | Pos: ({center[0]:.1f}, {center[1]:.1f})")

    cap.release()
    writer.release()
    physics.close()

    elapsed = time.time() - start_time
    print(f"Completed {mode_type.upper()} in {elapsed:.2f}s ({frame_idx / max(elapsed, 0.001):.1f} FPS)\n")
    return True


def main():
    print("=" * 60)
    print("    Sim2Real & Real2Sim Closed-Loop Digital Twin Pipeline")
    print("=" * 60 + "\n")

    input_real2sim = "input_real2sim.mp4"
    input_sim2real = "input_sim2real.mp4"
    output_real2sim = "output_real2sim.mp4"
    output_sim2real = "output_sim2real.mp4"

    if os.path.exists(input_real2sim):
        process_video_stream(input_real2sim, output_real2sim, mode_type="real2sim", max_frames=500)
    else:
        print(f"Warning: {input_real2sim} not found.")

    if os.path.exists(input_sim2real):
        process_video_stream(input_sim2real, output_sim2real, mode_type="sim2real", max_frames=500)
    else:
        print(f"Warning: {input_sim2real} not found.")

    print("=" * 60)
    print("Pipeline Complete! Generated Output Videos:")
    if os.path.exists(output_real2sim):
        print(f" - {output_real2sim}")
    if os.path.exists(output_sim2real):
        print(f" - {output_sim2real}")
    print("=" * 60)


if __name__ == "__main__":
    main()
