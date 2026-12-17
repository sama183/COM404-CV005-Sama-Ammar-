import os
import tarfile
import urllib.request

DATA_URL = "https://www.csc.kth.se/cvap/databases/kth-tips/kth_tips_grey_200x200.tar.gz"
ARCHIVE_PATH = "kth_tips_grey_200x200.tar.gz"
EXTRACT_DIR = "data/kth_tips"

def download_and_extract():
    if os.path.exists(EXTRACT_DIR) and len(os.listdir(EXTRACT_DIR)) > 0:
        print(f"[INFO] Dataset already exists at {EXTRACT_DIR}")
        return
    os.makedirs(EXTRACT_DIR, exist_ok=True)
    print("[INFO] Downloading KTH-TIPS dataset...")
    os.system(f"wget --no-check-certificate -q -O {ARCHIVE_PATH} {DATA_URL}")
    print("[INFO] Extracting dataset...")
    with tarfile.open(ARCHIVE_PATH, "r:gz") as tar:
        tar.extractall(path=EXTRACT_DIR)
    if os.path.exists(ARCHIVE_PATH):
        os.remove(ARCHIVE_PATH)
    print("[INFO] Dataset ready!")

if __name__ == "__main__":
    download_and_extract()
