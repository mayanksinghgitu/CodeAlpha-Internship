import cv2
import torch
import numpy as np
import time

DEVELOPER_NAME = "Mayank Singh (Developer)"
STUDENT_ID = "CA/DE1/3358"
INTERNSHIP = "Artificial Intelligence Internship"
SPONSOR = "Code Alpha"

WINDOW_NAME = "Task 4 - Object Detection & Tracking"


class SimpleTracker:
    def __init__(self, max_lost=10, iou_threshold=0.3):
        self.next_track_id = 0
        self.tracks = {} 
        self.max_lost = max_lost
        self.iou_threshold = iou_threshold

    @staticmethod
    def iou(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interW = max(0, xB - xA)
        interH = max(0, yB - yA)
        interArea = interW * interH

        if interArea == 0:
            return 0.0

        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

        return interArea / float(boxAArea + boxBArea - interArea)

    def update(self, detections):
        """
        detections: list of dicts:
            {'bbox': [x1,y1,x2,y2], 'label': str, 'score': float}
        """
        updated_tracks = {}
        used_det_idx = set()

        # Match detections to existing tracks
        for track_id, track in self.tracks.items():
            best_iou = 0.0
            best_det_idx = -1

            for i, det in enumerate(detections):
                if i in used_det_idx:
                    continue
                iou_val = self.iou(track['bbox'], det['bbox'])
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_det_idx = i

            if best_iou >= self.iou_threshold and best_det_idx != -1:
                updated_tracks[track_id] = {
                    'bbox': detections[best_det_idx]['bbox'],
                    'label': detections[best_det_idx]['label'],
                    'missed': 0
                }
                used_det_idx.add(best_det_idx)
            else:
                track['missed'] += 1
                if track['missed'] <= self.max_lost:
                    updated_tracks[track_id] = track

        # Create new tracks for unmatched detections
        for i, det in enumerate(detections):
            if i in used_det_idx:
                continue
            updated_tracks[self.next_track_id] = {
                'bbox': det['bbox'],
                'label': det['label'],
                'missed': 0
            }
            self.next_track_id += 1

        self.tracks = updated_tracks

        output = []
        for track_id, track in self.tracks.items():
            output.append({
                'id': track_id,
                'bbox': track['bbox'],
                'label': track['label']
            })
        return output


def load_yolo_model():
    # Download and load YOLOv5s from ultralytics
    model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
    model.conf = 0.4  # confidence threshold
    model.iou = 0.45  # NMS IoU threshold
    return model


def detect_objects(model, frame):
    """
    Runs YOLO on a single frame and returns detections as:
    [{'bbox': [x1,y1,x2,y2], 'label': 'person', 'score': 0.87}, ...]
    """
    results = model(frame)
    detections = []

    # YOLOv5 results
    for *xyxy, conf, cls in results.xyxy[0]:
        x1, y1, x2, y2 = map(float, xyxy)
        label = model.names[int(cls)]
        score = float(conf)
        detections.append({
            'bbox': [x1, y1, x2, y2],
            'label': label,
            'score': score
        })

    return detections


def draw_tracks(frame, tracked_objects):
    for obj in tracked_objects:
        x1, y1, x2, y2 = obj['bbox']
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        label = obj['label']
        track_id = obj['id']

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Label + ID
        text = f"ID {track_id}: {label}"
        cv2.putText(frame, text, (x1, max(15, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


def draw_overlay_info(frame, fps):
    h, w, _ = frame.shape

    info_lines = [
        f"Developer: {DEVELOPER_NAME}",
        f"ID: {STUDENT_ID} | {INTERNSHIP}",
        f"Sponsor: {SPONSOR}",
        f"FPS: {fps:.1f}"
    ]

    y = 20
    for line in info_lines:
        cv2.putText(frame, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)  # BLUE TEXT
        y += 18


def main():
    print("===============================================")
    print(" TASK 4: Object Detection & Tracking (YOLOv5) ")
    print("===============================================")
    print(f"Developer : {DEVELOPER_NAME}")
    print(f"Student ID: {STUDENT_ID}")
    print(f"Internship: {INTERNSHIP}")
    print(f"Sponsor   : {SPONSOR}")
    print("Press 'q' to quit the window.")
    print("===============================================")

    model = load_yolo_model()
    tracker = SimpleTracker(max_lost=10, iou_threshold=0.3)

    # 0 = default webcam; or replace with video file path like "video.mp4"
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam/video.")
        return

    # Create window once and fix its size to 420x420
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1910,1060)

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Object detection
        detections = detect_objects(model, frame)

        # Tracking
        tracked_objects = tracker.update(detections)

        # FPS calculation
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time + 1e-8)
        prev_time = curr_time

        # Draw bounding boxes + IDs
        draw_tracks(frame, tracked_objects)

        # Draw overlay info
        draw_overlay_info(frame, fps)

        # ----------- FIXED 420x420 WINDOW ------------
        frame_resized = cv2.resize(frame, (1920, 1600))

        cv2.imshow(WINDOW_NAME, frame_resized)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
