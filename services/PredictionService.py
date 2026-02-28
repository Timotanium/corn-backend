import io
import torch
import torch.nn as nn
from PIL import Image
from typing import TypedDict, cast
from torchvision import models, os
from torchvision.transforms import v2

class EnvironmentInput(TypedDict):
    min_temp: float
    max_temp: float
    min_hr: float
    max_hr: float
    storage_time: int

class PredictionInput(EnvironmentInput):
    image: bytes

class PredictionService:
    # Weights for the weighted combined risk score
    ENV_WEIGHT: float = 0.5
    IMG_WEIGHT: float = 0.5

    # For the days remaining calculation
    MAX_STORAGE_DAYS: int = 100

    def __init__(self) -> None:
        self.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # environment model
        self.environment_model = nn.Sequential(
            nn.Linear(5, 64),
            nn.ReLU(),

            nn.Linear(64, 64),
            nn.ReLU(),

            nn.Linear(64, 1)
        )

        self.environment_model.load_state_dict(
            torch.load("src/models/environment_model.pth")
        )

        self.environment_model = self.environment_model.to(self.DEVICE)
        self.environment_model.eval()

        # image model
        self.image_model = models.mobilenet_v2(pretrained=False)
        self.image_model.classifier[1] = nn.Linear(
            self.image_model.last_channel,
            2
        )


        self.image_model.load_state_dict(torch.load("src/models/image_model.pth"))
        self.image_model = self.image_model.to(self.DEVICE)
        self.image_model.eval()

    def predict(self, input: PredictionInput):
        env_prediction = self._get_environment_prediction(input)
        image_prediction = self._get_image_prediction(input["image"])

        combined_risk_score = (self.ENV_WEIGHT * env_prediction) + (self.IMG_WEIGHT * (100 - image_prediction))

        remaining_days = self.MAX_STORAGE_DAYS * (1 - combined_risk_score / 100)
        remaining_days = max(0, round(remaining_days))
        
        return [
            env_prediction,
            image_prediction,
            combined_risk_score,
            remaining_days
        ]

    def _get_image_prediction(self, image_bytes: bytes, output_prob=True):
        transform = v2.Compose([
            v2.Resize((224, 224)),
            v2.ToTensor()
        ])

        image_stream = io.BytesIO(image_bytes)
        image = Image.open(image_stream).convert("RGB")
        image = transform(image).unsqueeze(0).to(self.DEVICE)

        with torch.no_grad():
            output = self.image_model(image)

            if output_prob:
                # [0, 1 <- Were getting the probability of a GOOD kernel]
                return torch.softmax(output, dim=1)[0, 1].item() * 100
            else:
                # keeping it here just in case (returns 0 or 1)
                _, pred = torch.max(output, 1)
                return pred.item()

    def _get_environment_prediction(self, env_input: EnvironmentInput):
        features = torch.tensor(
            [
                env_input["min_temp"],
                env_input["max_temp"],
                env_input["min_hr"],
                env_input["max_hr"],
                env_input["storage_time"]
            ],
            dtype=torch.float32
        ).unsqueeze(0).to(self.DEVICE)

        with torch.no_grad():
            output = self.environment_model(features)

        return output.item()
