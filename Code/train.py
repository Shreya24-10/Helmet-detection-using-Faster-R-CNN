import os
import torch
import torchvision
from PIL import Image
import xml.etree.ElementTree as ET
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader


# LABEL MAP

label_map = {
    "helmet": 1,
    "no_helmet": 2
}


# DATASET CLASS

class HelmetDataset(Dataset):
    def __init__(self, img_dir, ann_dir, transform=None):
        self.img_dir = img_dir
        self.ann_dir = ann_dir
        self.transform = transform
        self.images = []

        for img in os.listdir(img_dir):
            xml_path = os.path.join(ann_dir, os.path.splitext(img)[0] + ".xml")
            if os.path.exists(xml_path):
                self.images.append(img)

        print(f"Total images found: {len(self.images)}")

    def __getitem__(self, idx):
        img_name = self.images[idx]

        img_path = os.path.join(self.img_dir, img_name)
        ann_path = os.path.join(self.ann_dir, os.path.splitext(img_name)[0] + ".xml")

        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        boxes = []
        labels = []

        tree = ET.parse(ann_path)
        root = tree.getroot()

        for obj in root.findall("object"):
            raw_label = obj.find("name").text.strip().lower()

            if raw_label in ["helmet", "with helmet"]:
                label = 1
            elif raw_label in ["no helmet", "without helmet", "no_helmet"]:
                label = 2
            else:
                continue

            bbox = obj.find("bndbox")

            xmin = int(bbox.find("xmin").text)
            ymin = int(bbox.find("ymin").text)
            xmax = int(bbox.find("xmax").text)
            ymax = int(bbox.find("ymax").text)

            # Clamp values
            xmin, ymin = max(0, xmin), max(0, ymin)
            xmax, ymax = min(w, xmax), min(h, ymax)

            if xmax <= xmin or ymax <= ymin:
                continue

            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(label)

        # Convert to tensors
        if len(boxes) > 0:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0]) if len(boxes) > 0 else torch.zeros((0,))
        iscrowd = torch.zeros((len(labels),), dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "area": area,
            "iscrowd": iscrowd
        }

        if self.transform:
            img = self.transform(img)

        return img, target

    def __len__(self):
        return len(self.images)

# TRANSFORMS

transform = transforms.ToTensor()


# DATA LOADER

dataset = HelmetDataset(
    "Dataset/train/images",
    "Dataset/train/annotations",
    transform
)

data_loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True,
    collate_fn=lambda x: tuple(zip(*x))
)


# MODEL

model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")

num_classes = 3  # background + helmet + no_helmet

in_features = model.roi_heads.box_predictor.cls_score.in_features

model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
    in_features,
    num_classes
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)


# OPTIMIZER

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.001,
    momentum=0.9,
    weight_decay=0.0005
)


# TRAINING LOOP

epochs = 5

for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}/{epochs}")
    model.train()

    total_loss = 0

    for i, (images, targets) in enumerate(data_loader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        loss = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        print(f"Batch {i+1} Loss: {loss.item():.4f}")

    print(f"Epoch {epoch+1} Total Loss: {total_loss:.4f}")


# SAVE MODEL

torch.save(model.state_dict(), "helmet_model.pth")
print("Model saved successfully!")