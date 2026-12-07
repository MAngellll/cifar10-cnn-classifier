import torch
from PIL import Image
from torchvision import transforms
from model import Net

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

my_nn = Net().to(device)
my_nn.load_state_dict(torch.load("cifar10_cnn.pth", map_location=device, weights_only=True))
my_nn.eval()

transform = transforms.Compose([
    transforms.Resize((38, 38)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),

])

img = Image.open("my_image.png")
img_tensor = transform(img).unsqueeze(0).to(device)

with torch.no_grad():
    output = my_nn(img_tensor)
    probs = output.exp()             # ⚠️ solo si tu forward termina en log_softmax
    pred = probs.argmax(dim=1).item()
    confianza = probs.max().item()

# Traducir índice → nombre
if pred == 0:
    nombre = "airplane"
elif pred == 1:
    nombre = "car"
elif pred == 2:
    nombre = "bird"
elif pred == 3:
    nombre = "cat"
elif pred == 4:
    nombre = "deer"
elif pred == 5:
    nombre = "dog"
elif pred == 6:
    nombre = "frog"
elif pred == 7:
    nombre = "horse"
elif pred == 8:
    nombre = "boat"
elif pred == 9:
    nombre = "truck"
else:
    nombre = "unknown"

print(f"Prediction: {nombre}  (trust: {confianza*100:.2f}%)")