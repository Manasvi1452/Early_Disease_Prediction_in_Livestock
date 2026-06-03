import torch, numpy as np
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

device = torch.device("cpu")

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

dataset = datasets.ImageFolder("../thermal_3class", transform=transform)
loader = DataLoader(dataset, batch_size=16)

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = torch.nn.Identity()
model.eval()

features, labels = [], []

with torch.no_grad():
    for imgs, lbls in loader:
        out = model(imgs)
        features.append(out.numpy())
        labels.append(lbls.numpy())

features = np.vstack(features)
labels = np.concatenate(labels)

np.save("../thermal_features.npy", features)
np.save("../thermal_labels.npy", labels)

print("Thermal features:", features.shape)