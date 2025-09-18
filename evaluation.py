import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

test_raw = tf.keras.preprocessing.image_dataset_from_directory(
    "processed_dataset/test",
    image_size=(224, 224),
    batch_size=32,
    shuffle=False
)

class_names = test_raw.class_names
print("Classes:", class_names)

model = tf.keras.models.load_model("tomato_disease_effnet_full.keras")

loss, accuracy = model.evaluate(test_raw)
print(f"Test Accuracy: {accuracy*100:.2f}%")
print(f"Test Loss: {loss:.4f}")

y_true = []
y_pred = []

for images, labels in test_raw:
    preds = model.predict(images)
    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

y_true = np.array(y_true)
y_pred = np.array(y_pred)

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_names))