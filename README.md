# Photo Enhancer

เครื่องมือ CLI สำหรับฟื้นฟูรูปภาพเก่าด้วย AI รองรับการ denoise, upscale, colorize และ restore ใบหน้า

## Requirements

- Python 3.9+
- pip
- (แนะนำ) NVIDIA GPU + CUDA สำหรับประมวลผลเร็วขึ้น — ถ้าไม่มีก็ใช้ CPU ได้

---

## Setup

### 1. Clone และสร้าง virtual environment

```bash
git clone <repo-url>
cd photo-enhancer

python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows
```

### 2. ติดตั้ง dependencies

```bash
pip install -r requirements.txt
```

> ติดตั้ง `torch` + `basicsr` + `realesrgan` + `gfpgan` ซึ่งอาจใช้เวลาสักครู่

### 3. ทดสอบ

```bash
python app.py --help
```

ถ้าเห็น usage message แสดงว่า setup สำเร็จ  
**โมเดลจะดาวน์โหลดอัตโนมัติครั้งแรกที่รัน** ไปที่ `~/.cache/photo-enhancer/`

---

## การใช้งาน

```bash
# Enhance รูปพร้อมทุก feature (ยกเว้น colorize)
python app.py old_photo.jpg

# ระบุ output path
python app.py old_photo.jpg -o result.jpg

# เพิ่ม colorization (สำหรับรูปขาวดำ)
python app.py old_photo.jpg --colorize

# Upscale 2x แทน 4x (เร็วกว่า / ไฟล์เล็กกว่า)
python app.py old_photo.jpg --scale 2

# เฉพาะ denoise อย่างเดียว (ไม่โหลดโมเดล AI)
python app.py old_photo.jpg --no-upscale --no-face-restore
```

---

## Build เป็น Package / Binary

### วิธีที่ 1 — Python Wheel (แนะนำ)

สร้างไฟล์ `.whl` ที่ติดตั้งได้ด้วย pip:

```bash
make build
# หรือ
pip install build && python -m build
```

ผลลัพธ์อยู่ใน `dist/`:
```
dist/
  photo_enhancer-0.1.0-py3-none-any.whl   ← แจกจ่ายให้คนอื่น pip install ได้
  photo_enhancer-0.1.0.tar.gz              ← source distribution
```

ติดตั้งจาก wheel:
```bash
pip install dist/photo_enhancer-0.1.0-py3-none-any.whl
photo-enhancer old_photo.jpg              # ใช้ได้เป็น global command ทันที
```

> หลัง install แล้ว `photo-enhancer` จะเป็น command ใช้ได้เลยโดยไม่ต้องเรียก `python app.py`

---

### วิธีที่ 2 — Standalone Binary (PyInstaller)

สร้าง executable ไฟล์เดียวที่รันได้โดยไม่ต้องติดตั้ง Python:

```bash
make binary
# หรือ
pip install pyinstaller
pyinstaller app.py --name photo-enhancer --onefile \
    --hidden-import=basicsr \
    --hidden-import=realesrgan \
    --hidden-import=gfpgan \
    --hidden-import=colorizers \
    --collect-all basicsr \
    --collect-all realesrgan \
    --collect-all gfpgan \
    --collect-all colorizers
```

ผลลัพธ์อยู่ที่ `dist/photo-enhancer` (Linux/macOS) หรือ `dist/photo-enhancer.exe` (Windows):

```bash
./dist/photo-enhancer old_photo.jpg
```

> **หมายเหตุ:** binary จะมีขนาดใหญ่ (~1–3 GB) เพราะรวม PyTorch ไว้ด้วย  
> โมเดล AI ยังคงดาวน์โหลดแยกตอนรันครั้งแรกเหมือนเดิม (ไม่ได้ bundle อยู่ใน binary)

---

### Makefile shortcuts

```bash
make install       # pip install . (ติดตั้งจาก source)
make install-dev   # pip install -e . (editable สำหรับ dev)
make build         # สร้าง wheel + sdist → dist/
make binary        # สร้าง standalone binary → dist/photo-enhancer
make install-wheel # ติดตั้งจาก wheel ที่ build แล้ว (smoke test)
make clean         # ลบ dist/, build/, cache
```

---

## Setup สำหรับ Debugging

### 1. ติดตั้ง dev dependencies

```bash
pip install pytest ruff debugpy
```

### 2. รัน tests

```bash
# รัน tests ทั้งหมด (ยกเว้น tests ที่ต้องโหลดโมเดล)
pytest tests/ -v

# รวม tests ที่โหลดโมเดล (ใช้เวลานาน)
pytest tests/ -v -m slow
```

### 3. Debug ด้วย VS Code

สร้างไฟล์ `.vscode/launch.json`:

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Enhance photo",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/app.py",
      "args": ["${input:inputPath}", "--no-upscale", "--no-face-restore"],
      "console": "integratedTerminal",
      "python": "${workspaceFolder}/.venv/bin/python"
    },
    {
      "name": "Run pytest",
      "type": "debugpy",
      "request": "launch",
      "module": "pytest",
      "args": ["tests/", "-v"],
      "console": "integratedTerminal",
      "python": "${workspaceFolder}/.venv/bin/python"
    }
  ],
  "inputs": [
    {
      "id": "inputPath",
      "type": "promptString",
      "description": "Path to input photo"
    }
  ]
}
```

### 4. Debug แต่ละ module โดยตรง

แต่ละ module ใน `enhancer/` รันแยกได้เพื่อ isolate ปัญหา:

```bash
# ทดสอบ denoiser อย่างเดียว (ไม่ต้องโหลด GPU model)
python -c "
from PIL import Image
from enhancer.denoiser import denoise
img = Image.open('photo.jpg')
result = denoise(img)
result.save('debug_denoise.jpg')
print('size:', result.size, 'mode:', result.mode)
"

# ทดสอบ upscaler
python -c "
from PIL import Image
from enhancer.upscaler import upscale
img = Image.open('photo.jpg')
result = upscale(img, scale=2)
result.save('debug_upscale.jpg')
print('size:', result.size)
"
```

### 5. ตรวจสอบ GPU / CUDA

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### 6. ลบ cache โมเดล (ถ้าโมเดลเสียหรือดาวน์โหลดไม่สมบูรณ์)

```bash
rm -rf ~/.cache/photo-enhancer/
# โมเดลจะดาวน์โหลดใหม่ครั้งถัดไปที่รัน
```

---

## Troubleshooting

| ปัญหา | สาเหตุ | วิธีแก้ |
|-------|--------|---------|
| `ModuleNotFoundError: basicsr` | ยังไม่ได้ติดตั้ง dependencies | `pip install -r requirements.txt` |
| `CUDA out of memory` | VRAM ไม่พอ | ลด `tile` size ใน `enhancer/upscaler.py` หรือใช้ CPU |
| โมเดลดาวน์โหลดช้า / ค้าง | network หรือ rate limit | ลองใหม่ หรือดาวน์โหลดไฟล์ `.pth` เองแล้ววางใน `~/.cache/photo-enhancer/` |
| `HTTP Error 403` ตอน colorize | URL เก่าชี้ไปที่ Berkeley server (ปิดแล้ว) | ลบ `~/.cache/photo-enhancer/colorization_*.pth` แล้วรันใหม่ — จะโหลดจาก S3 แทน |
| ผลลัพธ์ใบหน้าเบลอ | ไม่พบใบหน้าในภาพ | ปกติ — GFPGAN จะ skip ถ้าไม่เจอใบหน้า |
| `ImportError` ตอนรัน `--help` | import อยู่ระดับ module | heavy imports ทำงานใน function ไม่ใช่ top-level — ตรวจสอบ `enhancer/*.py` |
