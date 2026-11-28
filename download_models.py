from pathlib import Path
from urllib.request import urlretrieve

FILES = {
    "yolov3.cfg": "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg",
    "yolov3.weights": "https://pjreddie.com/media/files/yolov3.weights",
    "coco.names": "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names",
}

for filename, url in FILES.items():
    path = Path(filename)
    if path.exists() and path.stat().st_size > 0:
        print(f"[SKIP] {filename} already exists.")
        continue
    print(f"[DOWNLOAD] {filename}")
    urlretrieve(url, path)
    print(f"[DONE] {filename}")

print("All YOLO model files are ready.")
