from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

train_dataset = datasets.ImageFolder(root='../HAM10000_dataset/Train', transform=transform)
val_dataset = datasets.ImageFolder(root='../HAM10000_dataset/Test', transform=transform)

print("Classes:", train_dataset.classes)
print("Train samples:", len(train_dataset))
print("Test samples:", len(val_dataset))
