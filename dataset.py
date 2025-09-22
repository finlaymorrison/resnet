from pathlib import Path
import random
from xml.etree import ElementTree

from torch.utils.data import Dataset
from tqdm import tqdm
import cv2
import albumentations as A

class ImageNet(Dataset):
    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        label = self.labels[idx]
        img = cv2.imread(str(label["path"]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.transform(image=img)["image"], label["class"]

class ImageNetTrain(ImageNet):
    def __init__(self, img_path: Path, classes=1000):
        self.transform = A.Compose([
            A.SmallestMaxSize([256, 480]),
            A.HorizontalFlip(p=0.5),
            A.RandomCrop(height=224, width=224),
            A.FancyPCA(alpha=0.1),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0
            ),
            A.pytorch.ToTensorV2()
        ])

        self.load_images(img_path, classes=classes)

    def load_images(self, img_path: Path, classes: int=1000):
        img_dirs = list(img_path.iterdir())

        random.shuffle(img_dirs)
        img_dirs = img_dirs[:classes]

        self.classes = []
        self.labels = []
        for img_dir in tqdm(img_dirs, desc="Loading Labels"):
            if img_dir.name not in self.classes:
                self.classes.append(img_dir.name)
            cls = self.classes.index(img_dir.name)
            for img in img_dir.iterdir():
                self.labels.append({
                    "class": cls,
                    "path": img
                })

class ImageNetVal(ImageNet):
    def __init__(self, img_path: Path, bbox_path: Path, classes=list[str]):
        self.transform = A.Compose([
            A.SmallestMaxSize(256),
            A.CenterCrop(height=224, width=224),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0
            ),
            A.pytorch.ToTensorV2()
        ])

        self.load_images(img_path, bbox_path, classes=classes)

    def load_images(self, img_path: Path, bbox_path: Path, classes: list[str]):
        self.labels = []
        for file in tqdm(list(bbox_path.iterdir())):
            root = ElementTree.parse(file).getroot()
            cls = root.find("object/name").text

            if cls in classes:
                self.labels.append({
                    "class": classes.index(cls),
                    "path": img_path / file.with_suffix(".JPEG").name
                })
