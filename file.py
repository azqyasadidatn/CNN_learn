'''Tanggal : 2026-01-11
Deskripsi:
Kode ini mendeteksi papan Tic-Tac-Toe menggunakan YOLO untuk deteksi "love" (papan),
kemudian menggunakan CNN (roi_cnn3.pth) untuk klasifikasi setiap cell.

Flow:
1. YOLO mendeteksi "love" (papan) dan mengunci posisi grid
2. Setelah LOCKED, setiap cell di-crop dan diklasifikasi oleh CNN
3. CNN mengklasifikasi: empty, red, blue

State Machine (sama seperti detection.py):
- UNLOCKED  : Belum ada grid, sedang mencari posisi stabil "love" (butuh 10 frame)
- LOCKED    : Grid sudah terkunci, CNN aktif mengklasifikasi setiap cell
- RELOCKING : Drift terdeteksi, sedang mencari posisi stabil baru (butuh 5 frame)

Output: Matrix 3x3 yang merepresentasikan state papan Tic-Tac-Toe.
- "0" = empty
- "R" = red  
- "B" = blue
'''
from ultralytics import YOLO
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

class RoiCNN(nn.Module):
    """CNN untuk klasifikasi cell: empty, red, blue
    Arsitektur: Conv2d(3->16->32) + MaxPool + FC(128->3)
    Input: 64x64 RGB image
    """
    def __init__(self):
        super(RoiCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)

        # Hitung otomatis flatten size
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 64, 64)
            dummy = self.pool(self.conv1(dummy))
            dummy = self.pool2(self.conv2(dummy))
            flatten_size = dummy.view(1, -1).shape[1]

        self.fc1 = nn.Linear(flatten_size, 128)
        self.fc2 = nn.Linear(128, 3)  # 3 kelas: blue, empty, red

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x



yolo_model = YOLO(r"/home/azqya/Documents/BANDHA26/ROI_Learn/best (7).pt")

# CNN untuk klasifikasi cell
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cnn_model = RoiCNN()
cnn_model.load_state_dict(torch.load(
    r"/home/azqya/Documents/BANDHA26/ROI_Learn/roi_cnn3.pth",
    map_location=device,
    weights_only=True
))
cnn_model.to(device)
cnn_model.eval()

# Label mapping dari training: {0: "blue", 1: "empty", 2: "red"}
IDX_TO_CLASS = {0: "blue", 1: "empty", 2: "red"}
CLASS_TO_GRID = {"empty": "0", "red": "R", "blue": "B"}

# Transform untuk CNN input
cnn_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])


# ============== CAMERA SETUP ==============
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)


# ============== CONFIGURATION ==============
CONF_THRESH = 0.3           
STABILITY_FRAMES = 10       
RELOCK_FRAMES = 5           
STABILITY_THRESHOLD = 20    
DRIFT_THRESHOLD = 30
MIN_CONFIDENCE = 0.5
CNN_CONF_THRESHOLD = 0.6    # Minimum confidence untuk CNN prediction


frame_count = 0

# Lock State Machine
lock_state = "UNLOCKED"

# Auto-lock
GRID_BOUNDS = None
CELL_W = 0
CELL_H = 0
love_box_history = []
current_love_box = None

# Cache
last_grid = [["0"] * 3 for _ in range(3)]
last_cell_predictions = [[None] * 3 for _ in range(3)]  # Cache CNN predictions


def is_bbox_stable(history, threshold, required_frames):
    """Cek apakah bbox stabil selama N frame"""
    if len(history) < required_frames:
        return False
    
    recent = history[-required_frames:]
    x1s, y1s, x2s, y2s = zip(*recent)
    
    return (max(x1s) - min(x1s) < threshold and
            max(y1s) - min(y1s) < threshold and
            max(x2s) - min(x2s) < threshold and
            max(y2s) - min(y2s) < threshold)


def get_average_bbox(history, num_frames):
    """Hitung rata-rata posisi bbox dari history"""
    recent = history[-num_frames:]
    x1 = int(np.mean([b[0] for b in recent]))
    y1 = int(np.mean([b[1] for b in recent]))
    x2 = int(np.mean([b[2] for b in recent]))
    y2 = int(np.mean([b[3] for b in recent]))
    return (x1, y1, x2, y2)


def calculate_drift(current_box, locked_bounds):
    """Hitung seberapa jauh posisi saat ini dari grid yang di-lock"""
    if current_box is None or locked_bounds is None:
        return float('inf')
    
    cx1, cy1, cx2, cy2 = current_box
    lx1, ly1, lx2, ly2 = locked_bounds
    
    drift_x1 = abs(cx1 - lx1)
    drift_y1 = abs(cy1 - ly1)
    drift_x2 = abs(cx2 - lx2)
    drift_y2 = abs(cy2 - ly2)
    
    return max(drift_x1, drift_y1, drift_x2, drift_y2)


def classify_cell(frame, row, col):
    if GRID_BOUNDS is None or CELL_W == 0 or CELL_H == 0:
        return None, 0
    
    lx1, ly1, _, _ = GRID_BOUNDS
    
    # Hitung koordinat cell
    cell_x1 = lx1 + col * CELL_W
    cell_y1 = ly1 + row * CELL_H
    cell_x2 = cell_x1 + CELL_W
    cell_y2 = cell_y1 + CELL_H
    
    # Pastikan dalam bounds frame
    h, w = frame.shape[:2]
    cell_x1 = max(0, cell_x1)
    cell_y1 = max(0, cell_y1)
    cell_x2 = min(w, cell_x2)
    cell_y2 = min(h, cell_y2)
    
    # Crop cell
    cell_img = frame[cell_y1:cell_y2, cell_x1:cell_x2]
    
    if cell_img.size == 0:
        return None, 0
    
    # Convert BGR to RGB untuk CNN
    cell_rgb = cv2.cvtColor(cell_img, cv2.COLOR_BGR2RGB)
    
    # Transform dan predict
    try:
        input_tensor = cnn_transform(cell_rgb).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = cnn_model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
            
            class_name = IDX_TO_CLASS[predicted_idx.item()]
            conf = confidence.item()
            
            return class_name, conf
    except Exception as e:
        print(f"CNN Error: {e}")
        return None, 0


def classify_all_cells(frame):
    """Klasifikasi semua 9 cell menggunakan CNN
    
    Returns:
        grid: 3x3 list dengan nilai "0", "R", atau "B"
        predictions: 3x3 list dengan (class_name, confidence)
    """
    grid = [["0"] * 3 for _ in range(3)]
    predictions = [[None] * 3 for _ in range(3)]
    
    for row in range(3):
        for col in range(3):
            class_name, conf = classify_cell(frame, row, col)
            predictions[row][col] = (class_name, conf)
            
            if class_name and conf >= CNN_CONF_THRESHOLD:
                grid[row][col] = CLASS_TO_GRID.get(class_name, "0")
    
    return grid, predictions


print("=" * 60)
print("VISION NODE - Tic-Tac-Toe (YOLO + CNN)")
print("=" * 60)
print(f"Device: {device}")
print(f"Initial lock: {STABILITY_FRAMES} frame stabil")
print(f"Re-lock: {RELOCK_FRAMES} frame (faster)")
print(f"Drift threshold: {DRIFT_THRESHOLD}px")
print(f"CNN confidence threshold: {CNN_CONF_THRESHOLD}")
print("Tekan 'r' untuk reset, ESC untuk keluar")
print("=" * 60)

while cap.isOpened():
    ret, frame = cap.read()
    frame_count += 1
    if not ret:
        break

    # --- YOLO DETECTION (setiap 3 frame) ---
    if frame_count % 3 == 0:
        results = yolo_model(frame, conf=CONF_THRESH, stream=True, verbose=False)
        
        temp_love_box = None
        temp_love_conf = 0

        for r in results:
            for box in r.boxes:
                cls_name = yolo_model.names[int(box.cls[0])].lower()
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Hanya proses "love" (papan)
                if cls_name == "love":
                    temp_love_box = (x1, y1, x2, y2)
                    temp_love_conf = conf

        current_love_box = temp_love_box

        # === LOCK STATE MACHINE ===
        
        if lock_state == "UNLOCKED":
            if temp_love_box and temp_love_conf >= MIN_CONFIDENCE:
                love_box_history.append(temp_love_box)
                if len(love_box_history) > STABILITY_FRAMES * 2:
                    love_box_history.pop(0)
                
                if is_bbox_stable(love_box_history, STABILITY_THRESHOLD, STABILITY_FRAMES):
                    GRID_BOUNDS = get_average_bbox(love_box_history, STABILITY_FRAMES)
                    lx1, ly1, lx2, ly2 = GRID_BOUNDS
                    CELL_W = (lx2 - lx1) // 3
                    CELL_H = (ly2 - ly1) // 3
                    lock_state = "LOCKED"
                    love_box_history.clear()
                    print("=" * 60)
                    print("✅ AUTO-LOCKED! Grid locked.")
                    print(f"   Bounds: {GRID_BOUNDS}")
                    print(f"   Cell: {CELL_W} x {CELL_H}")
                    print("   CNN classification active!")
                    print("=" * 60)
            else:
                love_box_history.clear()
        
        elif lock_state == "LOCKED":
            if temp_love_box and temp_love_conf >= MIN_CONFIDENCE:
                drift = calculate_drift(temp_love_box, GRID_BOUNDS)
                
                if drift > DRIFT_THRESHOLD:
                    lock_state = "RELOCKING"
                    love_box_history.clear()
                    love_box_history.append(temp_love_box)
                    print(f"⚠️  Drift detected ({drift:.0f}px)! Re-locking...")
        
        elif lock_state == "RELOCKING":
            if temp_love_box and temp_love_conf >= MIN_CONFIDENCE:
                love_box_history.append(temp_love_box)
                if len(love_box_history) > RELOCK_FRAMES * 2:
                    love_box_history.pop(0)
                
                if is_bbox_stable(love_box_history, STABILITY_THRESHOLD, RELOCK_FRAMES):
                    GRID_BOUNDS = get_average_bbox(love_box_history, RELOCK_FRAMES)
                    lx1, ly1, lx2, ly2 = GRID_BOUNDS
                    CELL_W = (lx2 - lx1) // 3
                    CELL_H = (ly2 - ly1) // 3
                    lock_state = "LOCKED"
                    love_box_history.clear()
                    print("=" * 60)
                    print("✅ RE-LOCKED! Grid updated.")
                    print(f"   New Bounds: {GRID_BOUNDS}")
                    print(f"   Cell: {CELL_W} x {CELL_H}")
                    print("=" * 60)
            else:
                love_box_history.clear()
                lock_state = "UNLOCKED"
                print("❌ Love lost during re-lock. Reset to unlocked.")

    # --- GRID LOGIC (CNN Classification) ---
    grid = [["0"] * 3 for _ in range(3)]

    if lock_state == "LOCKED" and GRID_BOUNDS:
        # Klasifikasi semua cell dengan CNN
        grid, last_cell_predictions = classify_all_cells(frame)

    # --- VISUALISASI ---
    
    # Draw current love detection (kuning)
    if current_love_box:
        x1, y1, x2, y2 = current_love_box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 1)

    if lock_state == "LOCKED" and GRID_BOUNDS:
        lx1, ly1, lx2, ly2 = GRID_BOUNDS
        
        # Draw locked grid (hijau)
        cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (0, 255, 0), 3)
        for i in range(1, 3):
            cv2.line(frame, (lx1 + i * CELL_W, ly1), (lx1 + i * CELL_W, ly2), (0, 255, 0), 2)
            cv2.line(frame, (lx1, ly1 + i * CELL_H), (lx2, ly1 + i * CELL_H), (0, 255, 0), 2)

        # Draw cell labels dan confidence
        for r in range(3):
            for c in range(3):
                text = grid[r][c]
                px = lx1 + c * CELL_W + CELL_W // 2 - 10
                py = ly1 + r * CELL_H + CELL_H // 2 + 10
                
                # Warna berdasarkan klasifikasi
                if text == "R":
                    color = (0, 0, 255)  # Red
                elif text == "B":
                    color = (255, 0, 0)  # Blue
                else:
                    color = (128, 128, 128)  # Gray for empty
                
                cv2.putText(frame, text, (px, py),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
                
                # Show confidence (kecil di pojok cell)
                if last_cell_predictions[r][c]:
                    cls_name, conf = last_cell_predictions[r][c]
                    if cls_name:
                        conf_px = lx1 + c * CELL_W + 5
                        conf_py = ly1 + r * CELL_H + 15
                        cv2.putText(frame, f"{conf:.2f}", (conf_px, conf_py),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # Show drift info
        if current_love_box:
            drift = calculate_drift(current_love_box, GRID_BOUNDS)
            drift_color = (0, 255, 0) if drift < DRIFT_THRESHOLD else (0, 0, 255)
            cv2.putText(frame, f"LOCKED (CNN) | Drift: {drift:.0f}px", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, drift_color, 2)
        else:
            cv2.putText(frame, "LOCKED (CNN) | Love not visible", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
    
    elif lock_state == "RELOCKING":
        progress = min(len(love_box_history) / RELOCK_FRAMES * 100, 100)
        cv2.putText(frame, f"RE-LOCKING... {progress:.0f}%", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        bar_w = 200
        filled = int(bar_w * progress / 100)
        cv2.rectangle(frame, (10, 40), (10 + bar_w, 60), (100, 100, 100), -1)
        cv2.rectangle(frame, (10, 40), (10 + filled, 60), (0, 165, 255), -1)
        
        if GRID_BOUNDS:
            lx1, ly1, lx2, ly2 = GRID_BOUNDS
            cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (0, 165, 255), 1)
    
    else:  # UNLOCKED
        progress = min(len(love_box_history) / STABILITY_FRAMES * 100, 100)
        cv2.putText(frame, f"Locking... {progress:.0f}%", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        bar_w = 200
        filled = int(bar_w * progress / 100)
        cv2.rectangle(frame, (10, 40), (10 + bar_w, 60), (100, 100, 100), -1)
        cv2.rectangle(frame, (10, 40), (10 + filled, 60), (0, 255, 0), -1)

    # --- OUTPUT: ALWAYS SEND ---
    if grid != last_grid:
        print(grid)
        last_grid = [row[:] for row in grid]

    cv2.imshow("YOLO + CNN Grid - Vision Node", frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    elif cv2.getWindowProperty("YOLO + CNN Grid - Vision Node", cv2.WND_PROP_VISIBLE) < 1:
        break
    elif key == ord('r'):
        lock_state = "UNLOCKED"
        GRID_BOUNDS = None
        CELL_W = CELL_H = 0
        love_box_history.clear()
        last_cell_predictions = [[None] * 3 for _ in range(3)]
        print("Reset lock")

cap.release()
cv2.destroyAllWindows()
