from flask import Flask, request, jsonify, Response
import cv2
import numpy as np
import torch
import time
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

app = Flask(__name__)

# --- CONFIGURATION ---
OBB_MODEL_PATH = "C:/D Drive/DEEP-Learning/Final-year-project/SmartSight_OOD_Project/v1_final_train2/weights/best.pt"
STD_TARGET_CLASSES = [0, 1, 2, 3, 5, 7] 
OBB_CLASSES = {0: "SpeedBreaker", 1: "Uneven Surface", 2: "Pothole"}
DEPTH_WARNING_THRESHOLD = 500
COOLDOWN_SECONDS = 4

# --- GLOBAL VARIABLES ---
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(f"Loading AI Models on {device}...")

midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
midas.to(device)
midas.eval()
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms").small_transform

model_obb = YOLO(OBB_MODEL_PATH)
model_obb.to(device)
model_std = YOLO("yolov8n.pt") 
model_std.to(device)

tracker = DeepSort(max_age=30, n_init=3, nms_max_overlap=1.0)
last_spoken = {} 

print("System Ready.")

# --- THE WEB APP UI ---
@app.route('/', methods=['GET'])
def index():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>SmartSight Mobile</title>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <style>
            body { background: #000; color: white; text-align: center; font-family: sans-serif; margin: 0; overflow: hidden;}
            video { width: 100%; height: 100vh; object-fit: cover; }
            #status { position: absolute; top: 10px; left: 10px; background: rgba(0,0,0,0.5); padding: 5px; color: #ffeb3b; z-index: 2; }
            
            /* The Start Button Overlay */
            #startOverlay {
                position: absolute; top: 0; left: 0; width: 100%; height: 100%;
                background: rgba(0,0,0,0.8);
                display: flex; flex-direction: column; justify-content: center; align-items: center;
                z-index: 10;
            }
            button {
                padding: 20px 40px; font-size: 24px; background: #0f0; border: none; border-radius: 10px; cursor: pointer;
            }
        </style>
    </head>
    <body>
        <div id="status">Waiting for user...</div>
        
        <video id="video" autoplay playsinline muted></video>

        <div id="startOverlay">
            <h1>SmartSight 👁️</h1>
            <p>Tap below to enable Audio</p>
            <button onclick="startSystem()">START SYSTEM</button>
        </div>
        
        <script>
            const video = document.getElementById('video');
            const status = document.getElementById('status');
            const overlay = document.getElementById('startOverlay');
            const synth = window.speechSynthesis;
            let audioEnabled = false;

            // 1. User MUST click this to unlock iOS Audio
            function startSystem() {
                overlay.style.display = 'none';
                
                // Play a dummy sound to unlock the engine
                const u = new SpeechSynthesisUtterance("System Active");
                synth.speak(u);
                audioEnabled = true;

                startCamera();
            }

            // 2. Start Camera
            async function startCamera() {
                try {
                    // 'environment' forces the back camera
                    const stream = await navigator.mediaDevices.getUserMedia({ 
                        video: { facingMode: 'environment' } 
                    });
                    video.srcObject = stream;
                    status.innerText = "Scanning...";
                    
                    // Send frames every 500ms
                    setInterval(sendFrame, 500); 
                } catch (err) {
                    status.innerText = "Camera Error: " + err;
                }
            }

            // 3. Send Frame to Python
            function sendFrame() {
                const canvas = document.createElement('canvas');
                canvas.width = video.videoWidth;
                canvas.height = video.videoHeight;
                canvas.getContext('2d').drawImage(video, 0, 0);
                
                canvas.toBlob(blob => {
                    const formData = new FormData();
                    formData.append('image', blob);

                    fetch('/process_frame', { method: 'POST', body: formData })
                        .then(response => response.json())
                        .then(data => {
                            if (data.command) {
                                status.innerText = "WARNING: " + data.command;
                                speak(data.command);
                            } else {
                                status.innerText = "Scanning...";
                            }
                        })
                        .catch(err => console.error(err));
                }, 'image/jpeg');
            }

            // 4. Speak Function (Optimized for iOS)
            function speak(text) {
                if (!audioEnabled || synth.speaking) return;
                
                const utterance = new SpeechSynthesisUtterance(text);
                utterance.rate = 1.0; 
                synth.speak(utterance);
            }
        </script>
    </body>
    </html>
    """

@app.route('/process_frame', methods=['POST'])
def process_frame():
    global last_spoken
    try:
        file = request.files['image']
        img_bytes = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    except:
        return jsonify({"status": "error"}), 400

    img_h, img_w = frame.shape[:2]
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    voice_command = "" 

    # --- AI LOGIC (Simplified for Speed) ---
    # 1. Depth
    input_batch = midas_transforms(img_rgb).to(device)
    with torch.no_grad():
        pred = midas(input_batch)
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=(img_h, img_w),
            mode="bicubic", align_corners=False
        ).squeeze()
    depth_map = pred.cpu().numpy()

    # 2. Objects (Standard)
    results = model_std.predict(img_rgb, classes=STD_TARGET_CLASSES, verbose=False, device=device)
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            cls_id = int(box.cls[0])
            name = r.names[cls_id]
            
            # Check Depth
            d_val = np.mean(depth_map[y1:y2, x1:x2])
            if d_val > DEPTH_WARNING_THRESHOLD:
                key = f"{name}_{time.time() // 5}" # Simple 5s cooldown
                if key not in last_spoken:
                    voice_command = f"{name} ahead"
                    last_spoken[key] = True

    # 3. Potholes (OBB)
    results_obb = model_obb.predict(img_rgb, task='obb', verbose=False, device=device)
    for r in results_obb:
        if r.obb is None: continue
        for obb in r.obb:
            cls_id = int(obb.cls[0])
            name = OBB_CLASSES.get(cls_id, "Hazard")
            
            # Check Depth (Approximate)
            d_val = np.mean(depth_map) # Using full frame avg for speed in OBB
            if d_val > DEPTH_WARNING_THRESHOLD:
                key = f"{name}_{time.time() // 5}"
                if key not in last_spoken:
                    voice_command = f"{name} ahead"
                    last_spoken[key] = True

    return jsonify({"status": "success", "command": voice_command})

if __name__ == '__main__':
    # REPLACE WITH YOUR IP!
    app.run(host='0.0.0.0', port=5000)
    