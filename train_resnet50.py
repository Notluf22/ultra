import os
import cv2
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
import seaborn as sns

# -------------------------
# DATASET PATH
# -------------------------
DATASET_PATH = r'D:\Mini-Project\Ultrasound Fetus Dataset\Ultrasound Fetus Dataset\Data\Data'

# -------------------------
# VERIFY DATASET
# -------------------------
print("Train:", os.listdir(os.path.join(DATASET_PATH, 'train')))
print("Validation:", os.listdir(os.path.join(DATASET_PATH, 'validation')))
print("Test:", os.listdir(os.path.join(DATASET_PATH, 'test')))

# -------------------------
# CUSTOM PREPROCESSING FUNCTION
# -------------------------
def ultrasound_preprocess(img):
    """
    Full preprocessing pipeline for ultrasound images
    """

    # Convert RGB → Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Noise Reduction (Gaussian Blur)
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)

    # Contrast Enhancement (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # Grayscale → RGB (3-channel)
    enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

    # ResNet-50 ImageNet Normalization
    enhanced_rgb = preprocess_input(enhanced_rgb)

    return enhanced_rgb

# -------------------------
# DATA GENERATORS
# -------------------------
train_datagen = ImageDataGenerator(
    preprocessing_function=ultrasound_preprocess,
    rotation_range=15,
    zoom_range=0.1,
    horizontal_flip=True
)

val_test_datagen = ImageDataGenerator(
    preprocessing_function=ultrasound_preprocess
)

train_data = train_datagen.flow_from_directory(
    os.path.join(DATASET_PATH, 'train'),
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

val_data = val_test_datagen.flow_from_directory(
    os.path.join(DATASET_PATH, 'validation'),
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

test_data = val_test_datagen.flow_from_directory(
    os.path.join(DATASET_PATH, 'test'),
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

print("Class mapping:", train_data.class_indices)

# -------------------------
# CLASS WEIGHTS
# -------------------------
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_data.classes),
    y=train_data.classes
)
class_weights = dict(enumerate(class_weights))
print("Class weights:", class_weights)

# -------------------------
# MODEL (FROZEN BASE)
# -------------------------
base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)
base_model.trainable = False

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(train_data.num_classes, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -------------------------
# TRAIN (PHASE 1)
# -------------------------
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,
    class_weight=class_weights
)

# -------------------------
# FINE-TUNING (PHASE 2)
# -------------------------
base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_fine = model.fit(
    train_data,
    validation_data=val_data,
    epochs=5,
    class_weight=class_weights
)

# -------------------------
# EVALUATE
# -------------------------
test_loss, test_acc = model.evaluate(test_data)
print("Test Accuracy:", test_acc)

# -------------------------
# PLOTS
# -------------------------
plt.figure()
plt.plot(history.history['accuracy'] + history_fine.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'] + history_fine.history['val_accuracy'], label='Val Acc')
plt.legend()
plt.title('Accuracy')
plt.show()

plt.figure()
plt.plot(history.history['loss'] + history_fine.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'] + history_fine.history['val_loss'], label='Val Loss')
plt.legend()
plt.title('Loss')
plt.show()

# -------------------------
# CONFUSION MATRIX
# -------------------------
y_pred = np.argmax(model.predict(test_data), axis=1)
y_true = test_data.classes

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='magma',
    xticklabels=train_data.class_indices.keys(),
    yticklabels=train_data.class_indices.keys()
)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# -------------------------
# CLASSIFICATION REPORT
# -------------------------
print(classification_report(
    y_true,
    y_pred,
    target_names=train_data.class_indices.keys()
))

# -------------------------
# SAVE MODEL
# -------------------------
model.save('resnet50_ultrasound.h5')
print("Model saved.")
