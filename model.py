
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from google.colab import files
from PIL import Image, ImageOps
import io

# Use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Load a small dataset
data = torchvision.datasets.MNIST(
    "./data",
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

data = Subset(data, range(3000))
loader = DataLoader(data, batch_size=256, shuffle=True)

# CNN
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(1352, 10)
        )

    def forward(self, x):
        return self.net(x)

model = CNN().to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

# Train
model.train()

for images, labels in loader:
    images = images.to(device)
    labels = labels.to(device)

    optimizer.zero_grad()
    loss = loss_fn(model(images), labels)
    loss.backward()
    optimizer.step()

print("Training complete!")

# Upload image
uploaded = files.upload()

for filename, content in uploaded.items():
    img = Image.open(io.BytesIO(content)).convert("L")
    img = ImageOps.autocontrast(img)
    img = ImageOps.invert(img)
    img = img.resize((28, 28))

    x = transforms.ToTensor()(img).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        result = model(x).argmax(1).item()

    display(img)
    print("Predicted digit:", result)
