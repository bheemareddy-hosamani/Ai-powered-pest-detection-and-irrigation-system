import cv2
import serial
import time
from ultralytics import YOLO

model = YOLO("best.pt")

ser = serial.Serial("COM14", 115200, timeout=1)

class_to_code = {
    "moth": "1",
    "weevil": "2",
    "grasshopper": "3",
    "snail": "4"
}

last_sent_pest = None
pest_present = False

# NEW VARIABLES
current_pest = None
pest_start_time = None
DETECTION_DURATION = 2   # seconds

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Camera not found.")
    exit()

print("Camera started...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False, conf=0.8)

    detected_pest = None
    pest_detected_in_frame = False

    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            class_name = model.names[cls_id]

            if class_name in class_to_code:
                detected_pest = class_name
                pest_detected_in_frame = True

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{class_name} {conf:.2f}",
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (0, 255, 0), 2)

    if pest_detected_in_frame:
        if detected_pest != current_pest:
            # New pest: reset timer
            current_pest = detected_pest
            pest_start_time = time.time()
        else:
            # Same pest: check duration
            elapsed = time.time() - pest_start_time
            if elapsed >= DETECTION_DURATION:
                if current_pest != last_sent_pest:
                    code_to_send = class_to_code[current_pest]
                    ser.write(code_to_send.encode())
                    print(f"Sent: {code_to_send} ({current_pest})")
                    last_sent_pest = current_pest
    else:
        # No pest in frame → reset everything
        current_pest = None
        pest_start_time = None
        last_sent_pest = None

    # -----------------------------------------------------

    cv2.imshow("Pest Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
ser.close()
