from pathlib import Path
from PIL import Image

for path in Path(".").rglob("*.png"):
    with Image.open(path) as img:
        img.resize((200, 200)).save(path)

    print(f"Resized {path}")
