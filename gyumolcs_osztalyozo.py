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

def categorize(label):
    name = label.lower()

    if "pineapple" in name:
        return "pineapple"
    elif "granny smith" in name:
        return "green_apple"
    elif "apple" in name:
        return "apple"
    elif "banana" in name:
        return "banana"
    elif "orange" in name:
        return "orange"
    elif "lemon" in name:
        return "lemon"
    elif "lime" in name:
        return "lime"
    elif "strawberry" in name:
        return "strawberry"
    elif "grape" in name:
        return "grapes"
    elif "watermelon" in name:
        return "watermelon"
    elif "mango" in name:
        return "mango"
    elif "peach" in name:
        return "peach"
    elif "cherry" in name:
        return "cherries"
    elif "pear" in name:
        return "pear"
    elif "kiwi" in name:
        return "kiwi"
    elif "cocos" in name or "coconut" in name:
        return "coconut"
    elif "blueberry" in name:
        return "blueberries"
    elif "melon" in name or "cantaloupe" in name:
        return "melon"
    else:
        return None