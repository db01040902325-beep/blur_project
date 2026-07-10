import os, shutil, random
from pathlib import Path

random.seed(42)  # 재현 가능하도록 고정

RAW = Path.home() / "raw_extract"
OUT = Path.home() / "dataset"
VAL_RATIO = 0.2  # val 비율 20%

IMG_EXT = {".jpg", ".jpeg", ".png"}

# 출력 폴더 준비
for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)

# 모든 set에서 이미지 수집
all_images = []  # (이미지경로, 라벨경로 또는 None)
for setdir in sorted(RAW.glob("set*")):
    img_dir = setdir / "images" / "train"
    lbl_dir = setdir / "labels" / "train"
    if not img_dir.exists():
        continue
    for img in img_dir.iterdir():
        if img.suffix.lower() not in IMG_EXT:
            continue
        lbl = lbl_dir / (img.stem + ".txt")
        all_images.append((img, lbl if lbl.exists() else None))

print(f"총 이미지: {len(all_images)}장")
print(f"  라벨 있음: {sum(1 for _, l in all_images if l)}")
print(f"  배경(라벨 없음): {sum(1 for _, l in all_images if not l)}")

# 파일명 중복 방지를 위해 set별 접두어 부여
random.shuffle(all_images)
n_val = int(len(all_images) * VAL_RATIO)
val_set = set(range(n_val))

copied = {"train": 0, "val": 0}
for idx, (img, lbl) in enumerate(all_images):
    split = "val" if idx in val_set else "train"
    # 고유 파일명 생성 (충돌 방지)
    stem = f"{idx:05d}_{img.stem}".replace(" ", "_")
    ext = img.suffix.lower()

    shutil.copy(img, OUT / "images" / split / f"{stem}{ext}")
    if lbl:
        shutil.copy(lbl, OUT / "labels" / split / f"{stem}.txt")
    copied[split] += 1

print(f"\n완료!")
print(f"  train: {copied['train']}장")
print(f"  val:   {copied['val']}장")
