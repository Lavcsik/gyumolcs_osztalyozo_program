"""Csomagok telepítése"""

!pip install -q datasets pillow tensorflow

from datasets import load_dataset
import numpy as np
from collections import defaultdict
from PIL import Image

remote_dataset = load_dataset(
    "PedroSampaio/fruits-360",
    split="train",
    streaming=True
)

print(remote_dataset.features)