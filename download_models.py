"""
Download the two required Dlib model .dat files.
Run once before starting the backend:
  python download_models.py
"""
import os
import sys
import urllib.request

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

FILES = {
    "shape_predictor_68_face_landmarks.dat": {
        "url": "https://github.com/davisking/dlib-models/raw/master/shape_predictor_68_face_landmarks.dat.bz2",
        "compressed": True,
    },
    "dlib_face_recognition_resnet_model_v1.dat": {
        "url": "https://github.com/davisking/dlib-models/raw/master/dlib_face_recognition_resnet_model_v1.dat.bz2",
        "compressed": True,
    },
}


def download_with_progress(url: str, dest: str):
    def reporthook(count, block_size, total_size):
        if total_size > 0:
            pct = count * block_size * 100 // total_size
            bar = "#" * (pct // 2)
            sys.stdout.write(f"\r  [{bar:<50}] {pct}%")
            sys.stdout.flush()
    urllib.request.urlretrieve(url, dest, reporthook)
    print()


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    for filename, info in FILES.items():
        target = os.path.join(MODELS_DIR, filename)
        if os.path.exists(target):
            print(f"[SKIP] {filename} already exists.")
            continue

        print(f"[DOWNLOAD] {filename}")
        bz2_path = target + ".bz2"
        download_with_progress(info["url"], bz2_path)

        if info.get("compressed"):
            import bz2
            print(f"[DECOMPRESS] {filename}...")
            with bz2.open(bz2_path, "rb") as f_in, open(target, "wb") as f_out:
                f_out.write(f_in.read())
            os.remove(bz2_path)

        print(f"[OK] {filename} saved to {MODELS_DIR}")

    print("\n[DONE] All models ready. You can now start the backend.")


if __name__ == "__main__":
    main()
