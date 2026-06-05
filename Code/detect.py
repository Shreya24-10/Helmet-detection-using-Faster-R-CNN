import os
import torch
import torchvision
from PIL import Image, ImageDraw
from torchvision import transforms
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

#  CONFIG 
MODEL_PATH = r"C:\Users\Chia\Desktop\Helmet Detection using Faster R- CNN\helmet_model.pth"
IMAGE_TO_TEST = "test.jpg"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = {1: "Helmet", 2: "No Helmet"}


#  LOAD MODEL 
def load_model():
    print("Loading model...")

    # Use SAME structure as training
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 3)

    # Check file exists
    if not os.path.exists(MODEL_PATH):
        print(f" Model not found: {MODEL_PATH}")
        print(" Available files:", os.listdir())
        exit()

    print(" Model file found")

    # Load weights safely
    try:
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict)
        print(" Model loaded successfully")
    except Exception as e:
        print(" Error loading model:", e)
        print(" Possible reasons:")
        print("- Wrong file")
        print("- Corrupted file")
        exit()

    model.to(DEVICE)
    model.eval()
    return model


# DETECTION
def run_detection():
    model = load_model()

    if not os.path.exists(IMAGE_TO_TEST):
        print(f" Image not found: {IMAGE_TO_TEST}")
        return

    img = Image.open(IMAGE_TO_TEST).convert("RGB")
    transform = transforms.Compose([transforms.ToTensor()])
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    print(f" Analyzing {IMAGE_TO_TEST}...")

    with torch.no_grad():
        predictions = model(img_tensor)[0]

    draw = ImageDraw.Draw(img)

    MIN_CONFIDENCE = 0.5   # slightly lower for better detection
    detections_found = 0

    for box, label, score in zip(
        predictions["boxes"],
        predictions["labels"],
        predictions["scores"]
    ):
        if score > MIN_CONFIDENCE:
            detections_found += 1

            lbl_id = label.item()
            name = CLASS_NAMES.get(lbl_id, "Unknown")

            color = "green" if lbl_id == 1 else "red"

            coords = box.cpu().numpy().tolist()

            draw.rectangle(coords, outline=color, width=4)

            draw.text(
                (coords[0], max(0, coords[1] - 12)),
                f"{name} {int(score * 100)}%",
                fill=color
            )

            print(f" Detected: {name} ({int(score * 100)}%)")

    if detections_found > 0:
        output_name = "test_result.jpg"
        img.save(output_name)
        img.show()
        print(f" Result saved as {output_name}")
    else:
        print(" No detections found. Try lowering confidence.")


#  MAIN
if __name__ == "__main__":
    run_detection()