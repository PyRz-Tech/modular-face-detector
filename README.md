```markdown
# Modular Face Detector

**Real-time face detection + facial landmarks** using **OpenCV, YOLOv9-tiny-face, and MediaPipe** — written **modular and OOP from day one**.

---

### Why this way?
- **Model loads only once** (`ConfigModel`) → no repeated I/O or memory waste  
- **Image shared, never copied** → keeps FPS high in real-time  
- **Clean separation**: detection, features, rendering → easy to scale or replace  

Goal: Plug in **my own trained model later** to stress-test and optimize the pipeline.

---

### Run

```bash
pip install -r requirements.txt
python3 run.py
```

> Press `q` to exit.

---

*Webcam required. Tested on Python 3*

---
---
### GitHub Description
```
Modular real-time face detection & landmarks using OpenCV + YOLO + MediaPipe. One-time model load, zero image copy, built for performance and extensibility.
```


