import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import EfficientNetB0
import pickle

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_FULL = 15

train_raw = tf.keras.preprocessing.image_dataset_from_directory(
    "processed_dataset/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb"
)

val_raw = tf.keras.preprocessing.image_dataset_from_directory(
    "processed_dataset/val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb"
)

test_raw = tf.keras.preprocessing.image_dataset_from_directory(
    "processed_dataset/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb"
)

with open("class_weights.pkl", "rb") as f:
    class_weights = pickle.load(f)
    
class_names = train_raw.class_names
num_classes = len(class_names)
print("Classes:", class_names)
print("Number of classes:", num_classes)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_raw.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_raw.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_raw.cache().prefetch(buffer_size=AUTOTUNE)

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.15),
])

base_model = EfficientNetB0(
    include_top=False,
    weights=None,
    input_shape=(224, 224, 3)
)
base_model.trainable = True 

model = models.Sequential([
    data_augmentation,
    layers.Rescaling(1./255),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(128, activation="relu"),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

early_stop = callbacks.EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=2,
    min_lr=1e-6
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    class_weight=class_weights
)

model.save("tomato_disease_effnet_full.keras")
print("Full training complete. Model saved as tomato_disease_effnet_full.keras")