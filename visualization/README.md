# Optional visualization

- `amass_viewer.py` and `amass_viewer.html`: self-contained offline mesh/joint player.
- `amass_gallery.py`: collection-wide linked recording pages.
- `hdm05/`: historical HDM05 visualization and its legacy 14-landmark exporter.
- `../notebooks/amass_exploration.ipynb`: interactive 22-joint exploration and model
  shape checks, with an optional derived 14-landmark view.

Run collection browsing from the repository root:

```sh
python -m visualization.amass_gallery --data-dir data/amass/HumanEva
```

These tools produce local previews; they do not replace the canonical training
pipeline. See [the pipeline instructions](../README.md#creating-the-splits) for training-data preparation.
