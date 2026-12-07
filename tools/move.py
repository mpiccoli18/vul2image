from pathlib import Path
from PIL import Image
import shutil

src_dir = Path("/home/marco.piccoli/vul2image/output/plot_output")
dst_dir = Path("/home/marco.piccoli/dfgnn-deepfake-detection/output/vul2image_real")
#dst_dir.mkdir(parents=True, exist_ok=True)

move_files = True  # Set to True to move instead of copy

print("Current working directory:", Path.cwd())
print("Script file directory:    ", Path(__file__).resolve().parent)
"""
for path in sorted(src_dir.iterdir()):
    if path.is_file() and path.name.endswith("_0.png"):
        target = dst_dir / path.name
        if move_files:
            shutil.move(str(path), str(target))
        else:
            shutil.copy2(path, target)
"""

sample_dir = Path("/home/marco.piccoli/dfgnn-deepfake-detection/output/vul2image_fake")  # or your real/fake folder
files = sorted(list(sample_dir.glob("*.png")))

for p in files[:5]:
    with Image.open(p) as im:
        print(p.name, im.mode, im.size)  # size is (width, height)