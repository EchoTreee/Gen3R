from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import glob, os, time

LOG_DIR = "output/geo_adapter_iggt/lightning_logs"

watch_tags = [
    "train/loss",
    "train/recon_loss",
    "train/image_token_loss",
    "train/camera_token_loss",
    "train/camera_loss",
    "train/depth_loss",
    "train/point_loss",
    "train/part_feat_loss",
    "train/align_loss",
    "lr-AdamW",
]

while True:
    files = glob.glob(f"{LOG_DIR}/version_*/events.out.tfevents*")
    if not files:
        print("No event files found.")
        time.sleep(10)
        continue

    event_file = sorted(files, key=os.path.getmtime, reverse=True)[0]

    try:
        ea = EventAccumulator(event_file)
        ea.Reload()
        tags = ea.Tags().get("scalars", [])

        os.system("clear")
        print("Using:", event_file)
        print("=" * 90)

        for tag in watch_tags:
            if tag not in tags:
                continue
            vals = ea.Scalars(tag)
            if not vals:
                continue
            v = vals[-1]
            print(f"{tag:30s} step={v.step:<8d} value={v.value:.6f}")

        print("=" * 90)
        print("刷新间隔：20 秒；按 Ctrl+C 退出监控，不会停止训练。")

    except Exception as e:
        print("Read event failed:", e)

    time.sleep(20)
