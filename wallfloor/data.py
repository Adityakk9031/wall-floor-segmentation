"""ADE20K (SceneParsing 2016) -> 3-class indoor problem: 0 other, 1 wall, 2 floor, 255 ignore."""
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IGNORE = 255
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# Scene names are matched exactly against sceneCategories.txt.
INDOOR = """bedroom living_room kitchen bathroom dining_room hotel_room office corridor childs_room
attic home_office waiting_room lobby conference_room classroom dorm_room basement
playroom game_room art_gallery art_studio reception staircase poolroom_home utility_room
kitchenette nursery closet dinette_home laundromat library_indoor museum_indoor wet_bar
restaurant bar coffee_shop hospital_room youth_hostel bow_window_indoor computer_room
library dentists_office shower television_room parlor
entrance_hall hallway pantry sewing_room garage_indoor gymnasium_indoor
ballroom warehouse_indoor alcove workroom artists_loft home_theater window_seat doorway_indoor
kindergarden_classroom day_care_center lecture_room reading_room hotel_breakfast_area bedchamber
sunroom recreation_room breakroom elevator_lobby inn_indoor banquet_hall dining_hall cafeteria
restroom_indoor beauty_salon""".split()


def label_lut():
    """ADE ids: 0 unlabelled, 1 wall, 4 floor, 29 rug. A rug counts as floor: for tasks such as
    replacing the flooring, the floor region is everything one walks on, minus furniture."""
    lut = np.zeros(256, np.uint8)
    lut[0], lut[1], lut[4], lut[29] = IGNORE, 1, 2, 2
    return lut


def list_indoor(root, split):
    """split: 'training' | 'validation'. Returns [(image, annotation, scene)] sorted by name."""
    root = Path(root)
    keep, out = set(INDOOR), []
    for line in (root / "sceneCategories.txt").read_text().splitlines():
        name, scene = line.split()[:2]
        part = "training" if "_train_" in name else "validation"
        if part == split and scene in keep:
            out.append((root / "images" / split / f"{name}.jpg",
                        root / "annotations" / split / f"{name}.png", scene))
    return sorted(out)


def splits(root, n_dev=250, seed=0):
    """train / dev are disjoint parts of ADE training; test is the official validation set.
    All tuning (epochs, thresholds, classical parameters) uses dev only."""
    items = list_indoor(root, "training")
    random.Random(seed).shuffle(items)
    return items[n_dev:], items[:n_dev], list_indoor(root, "validation")


def read(item):
    img = cv2.cvtColor(cv2.imread(str(item[0])), cv2.COLOR_BGR2RGB)
    return img, label_lut()[cv2.imread(str(item[1]), cv2.IMREAD_GRAYSCALE)]


def to_tensor(img):
    return torch.from_numpy(((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())


class Rooms(Dataset):
    """Random-resized crops and photometric jitter for training. Vertical flips are excluded:
    'floor is below wall' is a real cue that we want the model to keep."""

    def __init__(self, items, size, train):
        self.items, self.size, self.train = items, size, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, lab = read(self.items[i])
        S = self.size
        if self.train:
            h, w = lab.shape
            s = random.uniform(0.45, 1.0)
            ch = max(32, int(h * s))
            cw = min(w, max(32, int(w * s * random.uniform(0.8, 1.25))))
            y, x = random.randint(0, h - ch), random.randint(0, w - cw)
            img, lab = img[y:y + ch, x:x + cw], lab[y:y + ch, x:x + cw]
            if random.random() < 0.5:
                img, lab = img[:, ::-1], lab[:, ::-1]
        img = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
        lab = cv2.resize(lab, (S, S), interpolation=cv2.INTER_NEAREST)
        if self.train:
            f = img.astype(np.float32)
            f *= random.uniform(0.6, 1.4)                                   # exposure
            f *= np.array([random.uniform(0.88, 1.12) for _ in range(3)])   # white balance
            f = (f - f.mean()) * random.uniform(0.7, 1.3) + f.mean()        # contrast
            if random.random() < 0.15:
                f = np.repeat(f.mean(2, keepdims=True), 3, 2)
            img = np.clip(f, 0, 255)
        return to_tensor(img), torch.from_numpy(lab.astype(np.int64))
