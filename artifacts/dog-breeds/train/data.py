"""Image loading, transforms and loaders for the Dog Breeds data."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SIZE = 224


def load_rgb(path_or_file):
    """Open an image, apply EXIF orientation, return RGB with alpha on white."""
    img = Image.open(path_or_file)
    img = ImageOps.exif_transpose(img)
    if img.mode in ("I", "I;16", "I;16L", "I;16B"):  # 16-bit greyscale: scale to 8 bits (convert would clip)
        img = Image.fromarray(np.clip(np.round(np.asarray(img, dtype=np.float64) / 257), 0, 255).astype(np.uint8))
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    return img.convert("RGB")


def eval_transform():
    """Whole photo resized to 224x224 (bilinear, no crop), then normalised."""
    return T.Compose([
        T.Resize((SIZE, SIZE), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def train_transform():
    return T.Compose([
        T.RandomResizedCrop(SIZE, scale=(0.6, 1)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.2, 0.2, 0.2),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def make_loaders(root, batch_size, workers):
    """Return (train, valid, test, classes) loaders over root/Train|Valid|Test."""
    root = Path(root)
    sets = {
        name: ImageFolder(root / name, transform=tf, loader=load_rgb)
        for name, tf in [("Train", train_transform()), ("Valid", eval_transform()), ("Test", eval_transform())]
    }
    for name in ("Valid", "Test"):
        if sets[name].classes != sets["Train"].classes:
            have, want = set(sets[name].classes), set(sets["Train"].classes)
            raise ValueError(
                f"{name}/ has different breed folders than Train/ (class indices would shift). "
                f"Missing from {name}: {sorted(want - have)}; extra in {name}: {sorted(have - want)}")
    kw = dict(batch_size=batch_size, num_workers=workers)
    train = DataLoader(sets["Train"], shuffle=True, **kw)
    valid = DataLoader(sets["Valid"], **kw)
    test = DataLoader(sets["Test"], **kw)
    return train, valid, test, sets["Train"].classes
