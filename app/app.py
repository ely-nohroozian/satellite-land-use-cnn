# Small app to test the model with your own image

import os
import json

import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms

from shiny.express import input, render, ui


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.05),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.20)
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.40),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        x = self.cnn(x)
        x = self.fc(x)
        return x


class_names = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
]

app_folder = os.path.dirname(__file__)
model_path = os.path.join(app_folder, "best_model.pth")
normalization_path = os.path.join(app_folder, "normalization_values.json")

with open(normalization_path, "r", encoding="utf-8") as file:
    normalization_values = json.load(file)

mean_values = normalization_values["mean"]
std_values = normalization_values["std"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SimpleCNN()
state_dict = torch.load(model_path, map_location=device)
_ = model.load_state_dict(state_dict)
model = model.to(device)
_ = model.eval()

image_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=mean_values,
        std=std_values
    )
])

ui.page_opts(title="Satellite Image Classifier")

ui.h2("Satellite Image Classifier")
ui.input_file("image_file", "Upload image", accept=[".jpg", ".jpeg", ".png"])


@render.image
def show_image():
    file = input.image_file()

    if file is None:
        return None

    return {"src": file[0]["datapath"], "width": "300px"}


@render.text
def result():
    file = input.image_file()

    if file is None:
        return "Upload an image first."

    image = Image.open(file[0]["datapath"]).convert("RGB")
    image = image_transform(image)
    image = image.unsqueeze(0)
    image = image.to(device)

    with torch.no_grad():
        output = model(image)
        probabilities = torch.softmax(output, dim=1)[0]
        prediction = torch.argmax(probabilities).item()

    confidence = probabilities[prediction].item() * 100

    return "Predicted class: " + class_names[prediction] + " | Confidence: " + str(round(confidence, 2)) + "%"


@render.table
def probabilities():
    file = input.image_file()

    if file is None:
        return pd.DataFrame({"Class": [], "Probability": []})

    image = Image.open(file[0]["datapath"]).convert("RGB")
    image = image_transform(image)
    image = image.unsqueeze(0)
    image = image.to(device)

    with torch.no_grad():
        output = model(image)
        probabilities = torch.softmax(output, dim=1)[0].cpu().numpy()

    rows = []

    for index in range(10):
        rows.append({
            "Class": class_names[index],
            "Probability": round(float(probabilities[index]) * 100, 2)
        })

    result_df = pd.DataFrame(rows)
    return result_df.sort_values("Probability", ascending=False)
