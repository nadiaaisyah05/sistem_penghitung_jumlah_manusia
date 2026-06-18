# yolo_live.py - People Counter GUI (Garis Horizontal + Fix Miss di Video Lambat)

import cv2
import numpy as np
from tkinter import Tk, Label, Button, Canvas, NW
from PIL import Image, ImageTk
import winsound

# Global variables
running = False
people_count = 0
in_count = 0
out_count = 0
alert_active = False
cap = None
net = None
classes = []
output_layers = []
colors = None

# Untuk tracking crossing akurat (toleransi lebih tinggi untuk video lambat)
object_tracks = {}  # id: {"prev_cx": x, "prev_cy": y, "counted_in": False, "counted_out": False}
next_object_id = 0
max_distance = 100  # Naikkan untuk video lambat (gerakan kecil antar frame)

def load_yolo():
    global net, classes, output_layers, colors
    try:
        net = cv2.dnn.readNet("weights/yolov3.weights", "cfg/yolov3.cfg")
        with open("coco.names", "r") as f:
            classes = [line.strip() for line in f.readlines()]
        layer_names = net.getLayerNames()
        output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
        colors = np.random.uniform(0, 255, size=(len(classes), 3))
    except Exception as e:
        print(f"Error load YOLO: {e}")

def process_frame(frame):
    global people_count, in_count, out_count, alert_active, next_object_id

    height, width = frame.shape[:2]
    line_y = height // 2  # Garis horizontal tengah

    # Gambar garis horizontal
    cv2.line(frame, (0, line_y), (width, line_y), (255, 0, 0), 3)
    cv2.putText(frame, "GARIS HORIZONTAL", (width//2 - 100, line_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    boxes = []
    confidences = []
    class_ids = []
    centroids = []

    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5 and classes[class_id] == "person":
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)
                centroids.append((center_x, center_y))

    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    people_count = 0
    current_centroids = []

    if len(indexes) > 0:
        indexes = indexes.flatten() if isinstance(indexes, np.ndarray) else [idx[0] for idx in indexes]

        for i in indexes:
            cx = centroids[i][0]
            cy = centroids[i][1]
            current_centroids.append((cx, cy, i))

            x, y, w, h = boxes[i]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"Person {confidences[i]:.2f}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            people_count += 1

        # Matching & counting crossing (ATAS → BAWAH = MASUK) - FIX VIDEO LAMBAT
        used_current = set()
        for obj_id, track in list(object_tracks.items()):
            if not current_centroids:
                break
            distances = [np.linalg.norm(np.array((cx, cy)) - np.array((track["prev_cx"], track["prev_cy"])))
                         for cx, cy, _ in current_centroids]
            min_dist_idx = np.argmin(distances)
            min_dist = distances[min_dist_idx]

            if min_dist < max_distance and min_dist_idx not in used_current:
                cx, cy, _ = current_centroids[min_dist_idx]
                prev_cy = track["prev_cy"]

                # Threshold lebih kecil (10 piksel) + akumulasi gerakan kecil
                delta_y = cy - prev_cy
                if delta_y > 10 and not track.get("counted_in", False):
                    # Akumulasi gerakan kecil untuk video lambat
                    track["accum_in"] = track.get("accum_in", 0) + delta_y
                    if track["accum_in"] > 30:  # Total gerakan >30 piksel = crossing
                        in_count += 1
                        track["counted_in"] = True
                        track["counted_out"] = False
                        track["accum_in"] = 0
                elif delta_y < -10 and not track.get("counted_out", False):
                    track["accum_out"] = track.get("accum_out", 0) - delta_y
                    if track["accum_out"] > 30:
                        out_count += 1
                        track["counted_out"] = True
                        track["counted_in"] = False
                        track["accum_out"] = 0
                else:
                    # Reset akumulasi kalau gerakan berlawanan
                    track["accum_in"] = 0
                    track["accum_out"] = 0

                track["prev_cx"] = cx
                track["prev_cy"] = cy

                used_current.add(min_dist_idx)

        # Tambah objek baru
        for idx, (cx, cy, _) in enumerate(current_centroids):
            if idx not in used_current:
                object_tracks[next_object_id] = {
                    "prev_cx": cx,
                    "prev_cy": cy,
                    "counted_in": False,
                    "counted_out": False,
                    "accum_in": 0,
                    "accum_out": 0
                }
                next_object_id += 1

    # Info di video
    cv2.putText(frame, f"Total Orang: {people_count}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 4)
    cv2.putText(frame, f"Masuk: {in_count}", (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
    cv2.putText(frame, f"Keluar: {out_count}", (10, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    # Alert overcrowding
    threshold = 5
    if people_count > threshold:
        cv2.putText(frame, "PERINGATAN: KERUMUNAN TINGGI!!!", (10, height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 6)
        if not alert_active:
            winsound.Beep(1500, 1200)
            alert_active = True
    else:
        alert_active = False

    return frame

def show_frame():
    if running and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
            if not ret:
                return

        frame = process_frame(frame)

        total_label.config(text=f"Total Orang: {people_count}")
        in_label.config(text=f"Masuk: {in_count}")
        out_label.config(text=f"Keluar: {out_count}")

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img = img.resize((640, 480), Image.LANCZOS)
        imgtk = ImageTk.PhotoImage(image=img)
        canvas.imgtk = imgtk
        canvas.create_image(0, 0, anchor=NW, image=imgtk)

        root.after(10, show_frame)

def start_counting():
    global running, cap
    if not running:
        cap = cv2.VideoCapture("pic/vid.mp4")
        if cap.isOpened():
            running = True
            show_frame()
            start_btn.config(text="Stop Counting", bg="red")
            status_label.config(text="Status: Running", fg="green")
        else:
            status_label.config(text="Error: Video tidak bisa dibuka!", fg="red")

def stop_counting():
    global running
    running = False
    start_btn.config(text="Start Counting", bg="green")
    status_label.config(text="Status: Stopped", fg="orange")

def on_closing():
    global running, cap
    running = False
    if cap:
        cap.release()
    root.destroy()

# GUI Setup
root = Tk()
root.title("Advanced People Counter System - YOLOv3")
root.geometry("800x900")
root.resizable(True, True)

canvas = Canvas(root, width=640, height=480, bg="black")
canvas.pack(pady=5)

total_label = Label(root, text="Total Orang: 0", font=("Helvetica", 16, "bold"))
total_label.pack(pady=2)

in_label = Label(root, text="Masuk: 0", font=("Helvetica", 14), fg="green")
in_label.pack(pady=1)

out_label = Label(root, text="Keluar: 0", font=("Helvetica", 14), fg="red")
out_label.pack(pady=1)

status_label = Label(root, text="Status: Ready", font=("Helvetica", 12))
status_label.pack(pady=3)

start_btn = Button(root, text="Start Counting", font=("Helvetica", 16, "bold"),
                   command=lambda: start_counting() if not running else stop_counting(),
                   bg="green", fg="white", width=20, height=2)
start_btn.pack(pady=3)

info_label = Label(root, text="Klik Start untuk mulai | Threshold: 5 orang", fg="gray")
info_label.pack(pady=3)

root.protocol("WM_DELETE_WINDOW", on_closing)

if __name__ == "__main__":
    load_yolo()
    root.mainloop()