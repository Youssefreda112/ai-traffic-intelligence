# Command-line runner for the AI Traffic Intelligence vision pipeline
import argparse
import time
import cv2
from src.utils.video_utils import VideoReader, VideoWriter
from src.vision import TrafficVisionPipeline


# Runs the traffic intelligence pipeline on a video file with live progress tracking
def main():
    parser = argparse.ArgumentParser(description="AI Traffic Intelligence Video Processor")
    parser.add_argument("--source", default="data/raw_videos/Test Video.mp4", help="Path to input video")
    parser.add_argument("--output", default="data/processed_videos/output.mp4", help="Path to output video")
    parser.add_argument("--show", action="store_true", help="Display live video window during processing")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of frames to process (e.g. 300 for quick test)")
    parser.add_argument("--line-ratio", type=float, default=0.55, help="Vertical position ratio of counting line (0.0 - 1.0)")
    args = parser.parse_args()

    print("==================================================")
    print("       AI TRAFFIC INTELLIGENCE SYSTEM             ")
    print("==================================================")
    print(f"[*] Input Video    : {args.source}")
    print(f"[*] Output Video   : {args.output}")
    print(f"[*] Counting Line  : {args.line_ratio * 100:.0f}% of frame height")
    if args.limit:
        print(f"[*] Frame Limit    : First {args.limit} frames")
    print(f"[*] Live Preview   : {'Enabled (press Q to quit)' if args.show else 'Disabled'}")
    print("--------------------------------------------------")

    pipeline = TrafficVisionPipeline(line_y_ratio=args.line_ratio)

    with VideoReader(args.source) as reader:
        meta = reader.metadata
        total_frames = args.limit if args.limit and args.limit < meta.total_frames else meta.total_frames
        print(f"[*] Source Info    : {meta.width}x{meta.height} @ {meta.fps:.1f} FPS ({meta.total_frames} total frames)")
        print("[*] Processing started...\n")

        with VideoWriter(args.output, meta) as writer:
            start_time = time.time()

            for frame_idx, frame in reader:
                if args.limit and frame_idx >= args.limit:
                    break

                step = pipeline.process_frame(frame)
                annotated = step["annotated_frame"]
                counts = step["counts"]
                active_count = step["active_count"]

                writer.write(annotated)

                # Show live window if requested
                if args.show:
                    # Resize preview if resolution is too large for display
                    display_frame = cv2.resize(annotated, (960, 540)) if meta.width > 1280 else annotated
                    cv2.imshow("AI Traffic Intelligence - Developer 1 Preview", display_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("\n[!] User stopped processing early.")
                        break

                # Print terminal progress update every 15 frames
                if frame_idx % 15 == 0 or (frame_idx + 1) == total_frames:
                    elapsed = time.time() - start_time
                    fps_rate = (frame_idx + 1) / elapsed if elapsed > 0 else 0
                    pct = ((frame_idx + 1) / total_frames) * 100 if total_frames > 0 else 0
                    stats = f"Active: {active_count} | IN: {counts['in_count']} | OUT: {counts['out_count']} | Total: {counts['total_count']}"
                    print(f"\rProgress: [{frame_idx + 1:4d}/{total_frames}] ({pct:5.1f}%) | {stats} | {fps_rate:4.1f} FPS", end="", flush=True)

        if args.show:
            cv2.destroyAllWindows()

    print("\n\n--------------------------------------------------")
    print("[+] Processing Complete!")
    print(f"[+] Output saved to : {args.output}")
    print(f"[+] Final Counts    : Total: {counts['total_count']} (IN: {counts['in_count']}, OUT: {counts['out_count']})")
    print(f"[+] Class Breakdown : {counts['class_counts']}")
    print("==================================================")


if __name__ == "__main__":
    main()
