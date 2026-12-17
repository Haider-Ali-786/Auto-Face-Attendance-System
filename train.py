"""Build face_encodings.pkl from Dataset/<person name>/<photos>.

    python train.py           train; people already in the model who have no
                              Dataset folder are kept
    python train.py --prune   train; remove people who have no Dataset folder
"""

import argparse
import os
import pickle
import sys
from collections import Counter

import face_recognition
import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from attendance_core import DATASET_PATH, ENCODINGS_PATH, load_model

EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
MAX_SIDE = 1600  # larger photos only make training slower


def load_image(path):
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        return np.array(img)


def encode_dataset(dataset_path):
    encodings, names, warnings = [], [], []
    photos = [
        (person, os.path.join(dataset_path, person, file))
        for person in sorted(os.listdir(dataset_path))
        if os.path.isdir(os.path.join(dataset_path, person))
        for file in sorted(os.listdir(os.path.join(dataset_path, person)))
        if file.lower().endswith(EXTENSIONS)
    ]
    for person, path in tqdm(photos, desc="Processing"):
        try:
            image = load_image(path)
        except OSError as e:
            warnings.append(f"Could not read {path}: {e}")
            continue
        locations = face_recognition.face_locations(image)
        if len(locations) != 1:
            # With several faces we cannot know which one is this person.
            warnings.append(f"Skipped, {len(locations)} faces found: {path}")
            continue
        encodings.append(face_recognition.face_encodings(image, locations)[0])
        names.append(person)
    return encodings, names, warnings


def main():
    parser = argparse.ArgumentParser(description="Train the face model")
    parser.add_argument("--prune", action="store_true",
                        help="remove people who have no Dataset folder")
    args = parser.parse_args()

    if not os.path.isdir(DATASET_PATH):
        sys.exit(f"Error: '{DATASET_PATH}' not found. Create it with one folder per person.")

    encodings, names, warnings = encode_dataset(DATASET_PATH)
    for w in warnings:
        print("Warning:", w)
    if not encodings:
        sys.exit("No faces were encoded, so the model was not changed. Check the photos.")

    if not args.prune and os.path.exists(ENCODINGS_PATH):
        for encoding, name in zip(*load_model()):
            if not os.path.isdir(os.path.join(DATASET_PATH, name)):
                encodings.append(encoding)
                names.append(name)

    # Write to a temporary file first so a crash cannot damage the old model.
    temp_path = ENCODINGS_PATH + ".tmp"
    with open(temp_path, "wb") as f:
        pickle.dump({"encodings": encodings, "names": names}, f)
    os.replace(temp_path, ENCODINGS_PATH)

    print("Model saved:", ENCODINGS_PATH)
    for name, count in sorted(Counter(names).items()):
        note = "" if os.path.isdir(os.path.join(DATASET_PATH, name)) \
            else "  (kept from the old model, no Dataset folder)"
        print(f"  {name}: {count} photos{note}")


if __name__ == "__main__":
    main()
