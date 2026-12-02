from pathlib import Path

import cv2
import numpy as np


def save_image_arrays(image_files_dir, image_arrays_dir=None):
    """Save JPGs as RGB .npy files while preserving the source folder structure."""
    image_files_dir = Path(image_files_dir).resolve()
    if not image_files_dir.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {image_files_dir}")

    if image_arrays_dir is None:
        image_arrays_dir = image_files_dir.parent / "imageArrays"
    image_arrays_dir = Path(image_arrays_dir).resolve()

    image_paths = sorted(
        path
        for path in image_files_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No JPG images found under {image_files_dir}")

    image_arrays_dir.mkdir(parents=True, exist_ok=True)
    for directory in image_files_dir.rglob("*"):
        if directory.is_dir():
            relative_dir = directory.relative_to(image_files_dir)
            (image_arrays_dir / relative_dir).mkdir(parents=True, exist_ok=True)

    saved_paths = []
    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        relative_path = image_path.relative_to(image_files_dir)
        array_path = (image_arrays_dir / relative_path).with_suffix(".npy")
        np.save(array_path, image)
        saved_paths.append(array_path)

    return saved_paths


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent / "data"
    saved_paths = save_image_arrays(data_dir / "imageFiles")
    print(f"Saved {len(saved_paths)} image arrays under {data_dir / 'imageArrays'}")
