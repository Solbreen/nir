"""dlpr3: A Flower / PyTorch app."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from flwr_datasets.partitioner import Partitioner
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner, ExponentialPartitioner, LinearPartitioner
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor, Resize, RandomHorizontalFlip, RandomRotation, ColorJitter, RandomAffine, RandomGrayscale
#from torchvision.models import efficientnet_b0
from torchvision.models import resnet18
from sklearn.metrics import f1_score
import numpy as np
"""    
class Net(nn.Module):
   

    def __init__(self, num_classes=10):
        super(Net, self).__init__()
        # Загружаем предобученную EfficientNet-B0
        self.model = efficientnet_b0(weights=None)
        
        # Заменяем последний слой для 10 классов CIFAR-10 вместо 1000 ImageNet
        self.model.classifier[1] = nn.Linear(
            self.model.classifier[1].in_features, 
            num_classes
        )

    def forward(self, x):
        return self.model(x)
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
"""
class Net(nn.Module):
   

    def __init__(self, num_classes=10):
        super(Net, self).__init__()
        # Загружаем предобученную EfficientNet-B0
        self.model = resnet18(weights=None)
        
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.model.maxpool == nn.Identity()
        self.model.fc == nn.Linear(
            self.model.fc.in_features,
            num_classes
        )

    def forward(self, x):
        return self.model(x)
    
fds = None  # Cache FederatedDataset
tds = None

# Обновляем трансформы для EfficientNet (размер 224x224)
pytorch_transforms = Compose([
    #Resize((224, 224)),  # EfficientNet ожидает 224x224
    ToTensor(),
    Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])  # ImageNet нормализация
])

val_test_transforms = Compose([
    #Resize((224, 224)),
    ToTensor(),
    Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])
])
train_transforms = Compose([
    #Resize((224, 224)),
    RandomHorizontalFlip(p=0.5),  # Случайное отражение по горизонтали
    RandomRotation(degrees=10),   # Случайный поворот на ±10 градусов
    ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # Изменение цветов
    RandomAffine(degrees=0, translate=(0.1, 0.1)),  # Случайный сдвиг
    RandomGrayscale(p=0.1),  # Случайное обесцвечивание
    ToTensor(),
    Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])
])

def apply_transforms(batch, is_training=True):
    """Apply transforms to the partition from FederatedDataset."""
    if is_training:
        batch["img"] = [train_transforms(img) for img in batch["img"]]
    else:
        batch["img"] = [val_test_transforms(img) for img in batch["img"]]
    return batch


def load_data(partition_id: int, num_partitions: int, ifTest: bool = False):
    testloader = None
    trainloader = None
    valloader = None
    
    if ifTest != True:
        """Load partition CIFAR10 data."""
        global fds
        if fds is None:
            #partitioner = IidPartitioner(num_partitions=num_partitions)
            #partitioner = ExponentialPartitioner(num_partitions=num_partitions)
            partitioner = LinearPartitioner(num_partitions=num_partitions)
            fds = FederatedDataset(
                dataset="uoft-cs/cifar10",
                partitioners={"train": partitioner},
            )
        partition = fds.load_partition(partition_id)
        
        # Шаг 3: ДЕЛИМ ДАННЫЕ на 80% train, 10% validation, 10% test
        partition_split = partition.train_test_split(
            test_size=0.1, 
            seed=42,
            stratify_by_column="label"
        )
        
        # Применяем разные трансформы для train и val
        def apply_train_transforms(batch):
            return apply_transforms(batch, is_training=True)
            
        def apply_val_transforms(batch):
            return apply_transforms(batch, is_training=False)
        
        partition_split["train"] = partition_split["train"].with_transform(apply_train_transforms)
        partition_split["test"] = partition_split["test"].with_transform(apply_val_transforms)
        
        trainloader = DataLoader(partition_split["train"], batch_size=16, shuffle=True)
        valloader = DataLoader(partition_split["test"], batch_size=16, shuffle=False)
        
        # Проверяем что данные не пустые
        train_size = len(partition_split["train"])
        val_size = len(partition_split["test"])
        print("Мой id: ", partition_id, ", а данных во мне: ", train_size)
        if train_size == 0 or val_size == 0:
            raise ValueError(f"❌ Клиент {partition_id}: нет данных после фильтрации!")
        
    else:
        global tds
        if tds is None:
            tds = FederatedDataset(
                dataset="uoft-cs/cifar10",
                partitioners={"test": 1},
            )
        
        partition = tds.load_partition(0)
        
        def apply_test_transforms(batch):
            return apply_transforms(batch, is_training=False)
        
        test_dataset = partition.with_transform(apply_test_transforms)
        
        test_size = len(test_dataset)
        
        if test_size == 0:
            raise ValueError(f"❌ Клиент {partition_id}: нет данных после фильтрации!")
        
        #print(f"✅ Скачали тест: {test_size} test примеров")
        
        testloader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    return trainloader, valloader, testloader


def train(net, trainloader, epochs, lr, device):
    """Train the model on the training set."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss().to(device)
    #print("я тренирую столько эпох:", epochs)
    # Используем разные learning rates для разных частей сети
    # Замороженные слои - маленький lr, новые слои - большой lr
    optimizer = torch.optim.Adam(
        net.parameters(),  # Все параметры модели
        lr=lr,
        weight_decay=1e-5
    )
    
    net.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for batch_idx, batch in enumerate(trainloader):
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            
            optimizer.zero_grad()
            outputs = net(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # Логирование каждые 100 батчей
            if batch_idx % 1000 == 0:
                #print(f'Epoch: {epoch+1}, Batch: {batch_idx}, Loss: {loss.item():.4f}')
                pass
    
    avg_trainloss = running_loss / len(trainloader)
    return avg_trainloss


def test(net, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    correct, total, loss = 0, 0, 0.0
    all_predictions = []
    all_labels = []
    net.eval()
    with torch.no_grad():
        for batch in testloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    f1 = f1_score(all_labels, all_predictions, average='macro', zero_division=0)
    accuracy = correct / total
    loss = loss / len(testloader)
    return loss, accuracy, f1

def uz(net, testloader, device):
    net.to(device)
    all_predictions = []
    all_labels = []
    net.eval()
    with torch.no_grad():
        for batch in testloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            outputs = net(images)
            
            _, predicted = torch.max(outputs.data, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    f1 = f1_score(all_labels, all_predictions, average='macro', zero_division=0)
    
    return f1