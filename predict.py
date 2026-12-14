
import os
import sys
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from resmamba import ResMamba

# =====================================
# CONFIGURATION
# =====================================

MODEL_PATH = "checkpoints/best_resmamba.pth"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Loading ResMamba model...", flush=True)

# =====================================
# LOAD TRAINED MODEL
# =====================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model checkpoint not found: {MODEL_PATH}"
    )

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

class_names = checkpoint["class_names"]

model = ResMamba(
    num_classes=len(class_names),
    pretrained=False
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("ResMamba model loaded successfully!", flush=True)

# =====================================
# IMAGE TRANSFORMATION
# =====================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =====================================
# PREDICTION FUNCTION
# =====================================

def predict_image(image_path):

    if not os.path.isfile(image_path):
        print("ERROR: Image file not found:", image_path)
        return

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as error:
        print("ERROR opening image:", error)
        return

    image_tensor = transform(image).unsqueeze(0).to(device)

    print("\nAnalyzing leaf image...", flush=True)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = F.softmax(outputs, dim=1)

        top_probabilities, top_indices = torch.topk(
            probabilities,
            k=3,
            dim=1
        )

    predicted_index = top_indices[0][0].item()
    predicted_class = class_names[predicted_index]

    confidence = top_probabilities[0][0].item() * 100

    # =================================
    # HEALTHY OR DISEASED RESULT
    # =================================

    print("\n======================================")
    print("       RESMAMBA PREDICTION RESULT")
    print("======================================")

    if "healthy" in predicted_class.lower():

        print("PLANT STATUS: HEALTHY")

    else:

        print("PLANT STATUS: DISEASED")
        print("DETECTED DISEASE:", predicted_class)

    print(f"CONFIDENCE: {confidence:.2f}%")

    # =================================
    # TOP 3 PREDICTIONS
    # =================================

    print("\nTOP 3 PREDICTIONS:")

    for rank, (index, probability) in enumerate(
        zip(
            top_indices[0].cpu().tolist(),
            top_probabilities[0].cpu().tolist()
        ),
        start=1
    ):

        print(
            f"{rank}. {class_names[index]} "
            f"- {probability * 100:.2f}%"
        )

    print("\n======================================")
    print("Prediction completed successfully!")
    print("======================================")


# =====================================
# MAIN PROGRAM
# =====================================

if __name__ == "__main__":

    print("Starting prediction...", flush=True)

    if len(sys.argv) < 2:

        print("\nPlease provide an image path.")
        print(
            'Example: python predict.py "C:\\Users\\YourName\\Downloads\\leaf.jpg"'
        )

    else:

        image_path = sys.argv[1]
        predict_image(image_path)
