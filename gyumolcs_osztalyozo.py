"""Csomagok telepítése"""

!pip install -q datasets pillow tensorflow

from datasets import load_dataset
import numpy as np
from collections import defaultdict
from PIL import Image
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from google.colab import files
from IPython.display import display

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
        
from collections import defaultdict

MAX_IMAGES = 100
IMG_SIZE = (100, 100)

fruit_images = defaultdict(list)

label_names = remote_dataset.features["label"].names

shuffled_dataset = remote_dataset.shuffle(
    seed=42,
    buffer_size=5000
)

for item in shuffled_dataset:

    original_label = label_names[item["label"]]

    fruit = categorize(original_label)

    if fruit is None:
        continue

    if len(fruit_images[fruit]) >= MAX_IMAGES:
        continue

    image = item["image"].convert("RGB")
    image = image.resize(IMG_SIZE)

    fruit_images[fruit].append(np.array(image))

    if sum(len(images) for images in fruit_images.values()) % 50 == 0:
        print("Feldolgozott képek:", sum(len(images) for images in fruit_images.values()))

    if len(fruit_images) == 18 and all(
        len(fruit_images[name]) >= MAX_IMAGES
        for name in fruit_images
    ):
        break

for fruit, images in fruit_images.items():
    print(fruit, len(images))

fruit_names = sorted(fruit_images.keys())

X = np.concatenate([
    np.array(fruit_images[fruit])
    for fruit in fruit_names
])

y = np.concatenate([
    np.full(len(fruit_images[fruit]), i)
    for i, fruit in enumerate(fruit_names)
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Tanítóképek:", len(X_train))
print("Tesztképek:", len(X_test))
print("Gyümölcskategóriák:", fruit_names)

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(100, 100, 3)
)

base_model.trainable = False

model_A = models.Sequential([
    layers.Input(shape=(100, 100, 3)),
    layers.Lambda(preprocess_input),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(len(fruit_names), activation="softmax")
])

model_A.summary()

model_A.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model_A.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=10,
    batch_size=32
)

loss, accuracy = model_A.evaluate(X_test, y_test)

print("Tesztelési pontosság:", accuracy * 100, "%")

uploaded = files.upload()

fruit_emojis = {
    "apple": "🍎",
    "green_apple": "🍏",
    "banana": "🍌",
    "orange": "🍊",
    "lemon": "🍋",
    "lime": "🍋",
    "strawberry": "🍓",
    "grapes": "🍇",
    "watermelon": "🍉",
    "mango": "🥭",
    "peach": "🍑",
    "cherries": "🍒",
    "pear": "🍐",
    "kiwi": "🥝",
    "coconut": "🥥",
    "blueberries": "🫐",
    "melon": "🍈",
    "pineapple": "🍍"
}

for filename in uploaded.keys():

    image = Image.open(filename).convert("RGB")

    display(image)

    image = image.resize((100, 100))

    image_array = np.array(image)
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model_A.predict(image_array, verbose=0)[0]

    ranked = np.argsort(predictions)[::-1]

    class_names = list(fruit_names)

    if len(class_names) != len(predictions):
        raise ValueError("A kategóriák száma nem egyezik a modell kimenetével!")

    predicted_index = int(ranked[0])

    fruit = class_names[predicted_index]

    confidence = float(predictions[predicted_index]) * 100

    print("\nFelismerés:", fruit_emojis.get(fruit, "🍎"), fruit)
    print("Bizonyossági érték:", round(confidence, 2), "%")

    print("\nHasonló lehetőségek:")

    similar = [
        int(i)
        for i in ranked[1:]
        if predictions[predicted_index] - predictions[int(i)] <= 0.05
    ]

    for i in similar:
        print(
            class_names[i],
            fruit_emojis.get(class_names[i], "🍎"),
            round(float(predictions[i]) * 100, 2),
            "%"
        )

    print("\nÖsszes kategória, csökkenő sorrendben:")

    for i in ranked:
        i = int(i)

        print(
            fruit_emojis.get(class_names[i], "🍎"),
            class_names[i],
            round(float(predictions[i]) * 100, 2),
            "%"
        )