import torch
import cv2
import numpy as np
from pyzbar import pyzbar

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model = torch.hub.load('ultralytics/yolov5', 'custom', path='model.pt').to(device)
saved_data = {}
cap = cv2.VideoCapture(0)
saved_barcodes = {}  # key: barcode data string, value: data string (optional here)

while cap.isOpened():
    _, frame = cap.read()
    results = model(frame)
    detections = results.pandas().xyxy[0]

    barcodes = pyzbar.decode(frame)  # Decode barcodes on the full frame instead of cropped image

    # For each detection, find if any barcode lies within its bbox, then display its data
    for i, detection in detections.iterrows():
        x1, y1, x2, y2 = detection[['xmin', 'ymin', 'xmax', 'ymax']].astype(int)
        confidence = detection['confidence']

        # Find matching barcode inside this bounding box
        matched_data = ""
        for barcode in barcodes:
            bx, by, bw, bh = barcode.rect
            # Check if barcode center is inside bbox (or overlaps)
            barcode_cx, barcode_cy = bx + bw / 2, by + bh / 2
            if x1 <= barcode_cx <= x2 and y1 <= barcode_cy <= y2:
                matched_data = barcode.data.decode("utf-8")
                saved_barcodes[matched_data] = matched_data
                break  # Only one barcode per detection assumed here

        # Draw bounding box and label
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        label = f'Barcode {confidence:.2f}'
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        # Draw barcode data text below bbox if available
        if matched_data:
            cv2.putText(frame, matched_data, (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    cv2.imshow('Result', frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()