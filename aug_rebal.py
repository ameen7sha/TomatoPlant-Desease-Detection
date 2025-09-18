import tensorflow as tf
from collections import Counter
import numpy as np

img_size = (224, 224)
batch_size = 32

train_raw = tf.keras.utils.image_dataset_from_directory(
    "processed_dataset/train",
    image_size=img_size,
    batch_size=batch_size
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "processed_dataset/val",
    image_size=img_size,
    batch_size=batch_size
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    "processed_dataset/test",
    image_size=img_size,
    batch_size=batch_size
)

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomContrast(0.1)
])

def augment(images, labels):
    return data_augmentation(images), labels

train_ds = train_raw.map(augment).prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
test_ds = test_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

y_train = []
for _, labels in train_raw.unbatch():
    y_train.append(labels.numpy())
y_train = np.array(y_train)

class_counts = Counter(y_train)
total = sum(class_counts.values())
class_weights = {cls: total / (len(class_counts) * count) for cls, count in class_counts.items()}

print("Class Weights:", class_weights)

import pickle
with open("class_weights.pkl", "wb") as f:
    pickle.dump(class_weights, f)

print("Augmented train_ds ready, rebalancing done")