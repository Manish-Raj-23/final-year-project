import cv2
import torch
import numpy as np
import sys
import time
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# --- IMPORT YOUR NEW MODULE ---
import tts_engine 

def run_video_depth_test():
    print("--- SmartSight Video Test (Modular Version) ---")
    
    # --- 1. CONFIGURATION ---
    # REPLACE THIS with the actual path to your video file
    VIDEO_PATH = "C:/Users/DELL/Downloads/TEST-1.mp4"
    
    # Update this path to your best.pt file
    OBB_MODEL_PATH = "C:/D Drive/DEEP-Learning/Final-year-project/SmartSight_OOD_Project/v1_final_train2/weights/best.pt"
    
    # Standard classes you want to track (e.g., person, bicycle, car, motorcycle, bus, truck in COCO)
    STD_TARGET_CLASSES = [0, 1, 2, 3, 5, 7] 
    
    OBB_CLASSES = {
        0: "SpeedBreaker",
        1: "Uneven Surface", 
        2: "Pothole"        
    }
    
    DEPTH_WARNING_THRESHOLD = 500

    try:
        # --- 2. Load Models ---
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        print(f"Loading models onto {device}...")

        # A. Depth (MiDaS)
        midas_type = "MiDaS_small" 
        midas = torch.hub.load("intel-isl/MiDaS", midas_type)
        midas.to(device)
        midas.eval()
        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms").small_transform

        # B. Detectors
        model_obb = YOLO(OBB_MODEL_PATH) 
        model_obb.to(device)
        
        model_std = YOLO("yolov8n.pt") 
        model_std.to(device)

        # C. Tracker
        tracker = DeepSort(max_age=30, n_init=3, nms_max_overlap=1.0)
        
        # --- INITIAL VOICE CHECK ---
        tts_engine.speak("Smart Sight System Initialized. Processing Video.")
        
        print(f"Processing video: {VIDEO_PATH}")

        # --- 3. Video Capture ---
        # NOTE: This correctly uses VideoCapture for video files, avoiding the imread() error.
        cap = cv2.VideoCapture(VIDEO_PATH)

        if not cap.isOpened(): 
            raise IOError(f"Cannot open video file at: {VIDEO_PATH}")

        # Variables
        prev_time = 0
        depth_map_raw = None
        depth_map_color = None
        frame_count = 0

        while True:
            ret, frame = cap.read()
            
            # --- LOOP LOGIC: If video ends, restart it ---
            if not ret:
                print("Video ended. Restarting...")
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            
            frame_count += 1
            img_h, img_w = frame.shape[:2]
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # --- 4. DEPTH ESTIMATION (Every 2nd Frame) ---
            if frame_count % 2 == 0 or depth_map_raw is None:
                input_batch = midas_transforms(img_rgb).to(device)
                with torch.no_grad():
                    prediction = midas(input_batch)
                    prediction = torch.nn.functional.interpolate(
                        prediction.unsqueeze(1),
                        size=(img_h, img_w),
                        mode="bicubic",
                        align_corners=False,
                    ).squeeze()
                depth_map_raw = prediction.cpu().numpy()
                
                # Visualization
                depth_map_norm = cv2.normalize(depth_map_raw, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                depth_map_color = cv2.applyColorMap(depth_map_norm, cv2.COLORMAP_INFERNO)

            # --- 5. TRACKING (DeepSORT with Standard YOLO) ---
            results_std = model_std.predict(img_rgb, classes=STD_TARGET_CLASSES, verbose=False, device=device)
            deepsort_inputs = []
            
            for r in results_std:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    name = r.names[cls_id]
                    w, h = x2 - x1, y2 - y1
                    deepsort_inputs.append(([x1, y1, w, h], conf, name))
            
            tracks = tracker.update_tracks(deepsort_inputs, frame=frame)

            for track in tracks:
                if not track.is_confirmed(): continue
                
                track_id = track.track_id
                t_cls = track.get_det_class()
                ltrb = track.to_ltrb()
                x1, y1, x2, y2 = int(ltrb[0]), int(ltrb[1]), int(ltrb[2]), int(ltrb[3])
                
                # Logic: Center and Depth
                center_x = int((x1 + x2) / 2)
                
                # Clamp coordinates to frame boundaries to prevent crashing
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(img_w, x2), min(img_h, y2)
                
                if depth_map_raw is not None:
                    obj_slice = depth_map_raw[y1:y2, x1:x2]
                    d_val = np.mean(obj_slice) if obj_slice.size > 0 else 0
                else:
                    d_val = 0

                # --- TTS LOGIC for Standard Objects ---
                if d_val > DEPTH_WARNING_THRESHOLD:
                    if center_x < img_w / 3:
                        msg = "on Left, Move right."
                    elif center_x > 2 * (img_w / 3):
                        msg = "on Right, Move left."
                    else:
                        msg = "Ahead, Move left or right carefully."
                    
                    tts_engine.smart_warning(track_id, t_cls, msg)

                # Draw Standard Boxes
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(frame, f"{t_cls} | D:{int(d_val)}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

            # --- 6. DETECTIONS (YOLO-OBB) ---
            results_obb = model_obb.predict(img_rgb, task='obb', verbose=False, device=device)
            
            for r in results_obb:
                if r.obb is None: continue
                for obb in r.obb:
                    cls_id = int(obb.cls[0])
                    name = OBB_CLASSES.get(cls_id, "Hazard")
                    corners = obb.xyxyxyxy[0].cpu().numpy().astype(int)

                    x_min, x_max = np.min(corners[:, 0]), np.max(corners[:, 0])
                    y_min, y_max = np.min(corners[:, 1]), np.max(corners[:, 1])
                    
                    # Clamp coordinates to frame boundaries
                    x_min, y_min = max(0, x_min), max(0, y_min)
                    x_max, y_max = min(img_w, x_max), min(img_h, y_max)
                    
                    center_x = int((x_min + x_max) / 2)
                    
                    if depth_map_raw is not None:
                        obj_slice = depth_map_raw[y_min:y_max, x_min:x_max]
                        d_val = np.mean(obj_slice) if obj_slice.size > 0 else 0
                    else:
                        d_val = 0

                    # --- TTS LOGIC for OBB Hazards ---
                    if d_val > DEPTH_WARNING_THRESHOLD:
                        if center_x < img_w / 3:
                            msg = "on Left"
                        elif center_x > 2 * (img_w / 3):
                            msg = "on Right"
                        else:
                            msg = "Ahead"
                        
                        spatial_id = f"static_{int(center_x/100)}"
                        tts_engine.smart_warning(spatial_id, name, msg)

                    # Draw OBB Polygons
                    cv2.polylines(frame, [corners], isClosed=True, color=(0, 255, 0), thickness=2)
                    cv2.putText(frame, f"{name} | D:{int(d_val)}", (corners[0][0], corners[0][1]-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # --- 7. FPS Counter ---
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time)
            prev_time = curr_time
            cv2.putText(frame, f"FPS: {int(fps)}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # --- 8. DISPLAY SIDE-BY-SIDE ---
            if depth_map_color is None:
                depth_map_color = np.zeros_like(frame)

            combined_display = np.hstack((frame, depth_map_color))
            
            # Optional: Resize window if it's too big for your screen
            # combined_display = cv2.resize(combined_display, (1280, 480))
            
            cv2.imshow('SmartSight Video Test (Press 1 to Stop)', combined_display)

            if cv2.waitKey(1) & 0xFF == ord('1'):
                break

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if 'cap' in locals() and cap.isOpened(): cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    run_video_depth_test()