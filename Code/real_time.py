import cv2
import torch
import torchvision
from torchvision import transforms
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


# CONFIG

MODEL_PATH = "helmet_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


CLASSES = ["background", "Helmet", "No Helmet"]


# LOAD MODEL

def load_model():
    print("Loading model...")

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 3)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully")
    return model


model = load_model()


# START WEBCAM

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print(" Webcam not opening")
    exit()

print(" Webcam started")

transform = transforms.ToTensor()


# REAL-TIME LOOP

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame not received")
        break

    # Convert BGR → RGB
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_tensor = transform(img).to(DEVICE)

    # Prediction
    with torch.no_grad():
        outputs = model([img_tensor])

    # Extract predictions
    boxes = outputs[0]['boxes'].cpu().numpy()
    scores = outputs[0]['scores'].cpu().numpy()
    labels = outputs[0]['labels'].cpu().numpy()

    # DEBUG (remove later if not needed)
    print("Scores:", scores[:5])
    print("Labels:", labels[:5])

    # Draw results
    for i in range(len(boxes)):
        if scores[i] > 0.3:   # 🔥 LOWER threshold (IMPORTANT)
            x1, y1, x2, y2 = map(int, boxes[i])

            label_idx = labels[i]

            # Safety check
            if label_idx >= len(CLASSES):
                continue

            label_name = CLASSES[label_idx]

            # Color coding
            if label_name == "Helmet":
                color = (0, 255, 0)
            elif label_name == "No Helmet":
                color = (0, 0, 255)
            else:
                color = (255, 255, 0)

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Put label text
            cv2.putText(
                frame,
                f"{label_name} {scores[i]:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    # Show frame
    cv2.imshow("Helmet Detection (Press Q to Quit)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# CLEANUP

cap.release()
cv2.destroyAllWindows