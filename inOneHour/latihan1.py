'''
Docstring for inOneHour.latihan1
Date: 11 Januari 2026
Deskripsi :
Percobaan cnn untuk klasifikasi gambar (aku dah pusing polll)

'''

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder


transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])


#IDX_TO_CLASS = {0: "blue", 1: "empty", 2: "red"}
train_dataset = ImageFolder(root="./dataset/train", transform=transform)
val_dataset = ImageFolder(root="./dataset/val", transform=transform)

train_loader = DataLoader(
    train_dataset, batch_size=16, shuffle=True
)
val_loader = DataLoader(
    val_dataset, batch_size=16, shuffle=False
)
images, labels = next(iter(train_loader))

'''
Image batch shape: torch.Size([16, 3, 64, 64])
Label batch shape: tensor([0, 2, 2, 0, 2, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 2])
'''
class RoiCNN(nn.Module):
    def __init__(self):
        super(RoiCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1) # 3 ini input channel karena gambarnya rgb, 16 itu output channelnya dia belajar 16 fitur berbeda, karnel size 3x3,padding=1 biar ukurannya gak mengecil 
        self.pool = nn.MaxPool2d(2, 2) #artinya ambil kotak 2×2 lalu geser 2 pixel. pooling tidak mengubah channel, tapi membagi dua ukuran
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1) #layaer 2 dengan nilai yg lebih besar, agar mempelajari fitur yg lebih kompleks
        self.pool2 = nn.MaxPool2d(2, 2)

        # Hitung otomatis pake dummy input
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 64, 64)
            dummy = self.pool(self.conv1(dummy))
            dummy = self.pool2(self.conv2(dummy))
            flatten_size = dummy.view(1, -1).shape[1]

        self.fc1 = nn.Linear(flatten_size, 128) #hasil nyata dari output CNN terakhir yang diratakan (flatten). channel* height * width
        self.fc2 = nn.Linear(128, 3)  # 3 kelas: blue, empty, red

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1) # flatten tanpa ini linear akan error
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)

        return x
    
def main():
    model = RoiCNN()
    criterion = nn.CrossEntropyLoss() #karena ini klasifikasi multi kelas
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001) #optimizer adam lebih stabil dan cocok
    num_epochs = 10
    best_accuracy = 0.0
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad() #reset gradien dulu

            outputs = model(images) #forward pass
            loss = criterion(outputs, labels) #hitung seberapa salah model

            loss.backward() #hitung gradien
            optimizer.step() #update bobotnya

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        accuracy = 100 * correct / total
        print(f"Validation Accuracy: {accuracy:.2f}%")

        if accuracy >= best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), "roi_cnn3.pth")
            print(" 💾 Model saved with accuracy: {:.2f}%".format(best_accuracy))
    

if __name__ == "__main__":
    main()