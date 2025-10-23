    import torch
import cv2
import numpy as np
from pyzbar import pyzbar
import threading, requests


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model = torch.hub.load('ultralytics/yolov5', 'custom', path='model.pt').to(device)
saved_data = {}
product_cache = {}
pending_barcodes = set()

def draw_multiline_text(img, text, pos, font, font_scale, font_color, bg_color, line_type):
    lines = text.split('|')
    x, y = pos
    line_height = int(30 * font_scale)  # Increased from 20 to 30 for more spacing

    for i, line in enumerate(lines):
        line = line.strip()
        (text_width, text_height), baseline = cv2.getTextSize(line, font, font_scale, 1)
        y_line = y + 2 * i * line_height

        # Draw background rectangle with padding
        padding = 4
        cv2.rectangle(img, (x - padding, y_line - text_height - baseline - padding),
                      (x + text_width + padding, y_line + baseline + padding), bg_color, cv2.FILLED)

        # Draw black text over the green background
        cv2.putText(img, line, (x, y_line), font, font_scale, font_color, line_type)

def fetch_product_data(code):
    try:
        url = f"https://world.openfoodfacts.org/api/v0/product/{code}.json"
        response = requests.get(url)
        if response.json()["status"] != 1:
            url = f"https://world.openproductsfacts.org/api/v3/product/{code}.json"
            response = requests.get(url)
        data = response.json()

        if data["status"] == 1:
            product_cache[code] = data
        else:
            product_cache[code] = {'status': 0}
    except Exception as e:
        print(f"Error fetching {code}: {e}")
    finally:
        pending_barcodes.discard(code)  # mark as done


def request_barcode_data(code):
    """Start background fetch if not already fetched or in progress."""
    if code not in product_cache and code not in pending_barcodes:
        pending_barcodes.add(code)
        threading.Thread(target=fetch_product_data, args=(code,), daemon=True).start()



cap = cv2.VideoCapture(0)

while cap.isOpened():
    _, frame = cap.read()
    results = model(frame)
    detections = results.pandas().xyxy[0]

    raw_image = frame
    cv2.imshow('Baseline', raw_image)

    # Extract the coordinates, class id, and confidence for each detection
    for i, detection in detections.iterrows():
        x1, y1, x2, y2 = detection[['xmin', 'ymin', 'xmax', 'ymax']]
        x1, y1, x2, y2 = [round(num) for num in [x1, y1, x2, y2]]

        class_id = detection['class']
        confidence = detection['confidence']
        # print(f'Detection {i}: class {class_id}, confidence {confidence}, bbox [{x1}, {y1}, {x2}, {y2}]')

        # Crop image to bounding box of first detected object
        cropped_img = frame[y1:y2, x1:x2]
        raw_image_cut = cropped_img
        gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)

        sharp = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_LANCZOS4)

        barcodes = pyzbar.decode(sharp)
        cv2.imshow('model', raw_image_cut)
        cv2.imshow('barcodes', sharp)
        print(barcodes)

        # Draw bounding box on input image
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Put label text on bounding box
        label = f'{"Barcode"} {confidence:.2f} {i}'
        label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1), (x1 + label_size[0], y1 - label_size[1] - baseline), (0, 255, 0), cv2.FILLED)
        cv2.putText(frame, label, (x1, y1 - baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        for barcode in barcodes:
            data = barcode.data.decode("utf-8")

            if data is not None:
                saved_data[i] = data

        for k in range(len(saved_data)):
            if (len(saved_data) is not None) & (len(saved_data) > i):

                #check if it's saved in cache, if not look it up in the food category otherwise check the general product, otherwise return None
                if saved_data[i] not in product_cache:
                    request_barcode_data(saved_data[i])

                #check if the product is founc, if so show the info if not, show code with no product found message
                data_json = product_cache.get(saved_data[i])
                print(product_cache)
                if saved_data[i] in product_cache:
                    if data_json['status'] == 1 or data_json['status'] == "success":
                        product = data_json['product']
                        product_info = ("Code: " + str(saved_data[i]) +
                                        "| Product Name:" + product.get('product_name', 'N/A') +
                                        "| Brand:" + product.get('brands', 'N/A') +
                                        "| Category:" + product.get('categories', 'N/A') +
                                        "| Country of Origin:" + product.get('countries', 'N/A'))

                    else:
                        product_info = ("Code: " + saved_data[i] +
                                        "| product not found. please try another product"
                                        )

                        print("Product not found.")
                elif saved_data[i] in pending_barcodes:
                    product_info = "Loading...."
                else:
                    product_info = "Queued"

                draw_multiline_text(frame, product_info, (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0),
                                        (0, 255, 0), 1)
            else:
                data_size, baseline = cv2.getTextSize("", cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y2), (x1 + data_size[0], y2 + data_size[1]), (0, 255, 0), cv2.FILLED)
                cv2.putText(frame, "", (x1, y2 + data_size[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # Display annotated image
    cv2.imshow('Result', frame)
    # Create a pure white image (screen-sized)
    white_screen = np.ones((1080, 1920, 3), dtype=np.uint8) * 255  # adjust resolution to your monitor

    # Create a window
    cv2.namedWindow("WhiteLight", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("WhiteLight", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # Show the white image
    cv2.imshow("WhiteLight", white_screen)
    if cv2.waitKey(1) & 0XFF == 27:
        cv2.destroyAllWindows()
        break
