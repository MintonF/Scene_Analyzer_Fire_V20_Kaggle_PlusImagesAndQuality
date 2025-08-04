import os
import shutil
import numpy as np
import math
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, LearningRateScheduler
from tensorflow.keras import regularizers
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score,
    precision_score, recall_score, f1_score, roc_curve, auc, ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt


# --- Dataset Splitter ---
def split_dataset(input_dirs, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Splits datasets from input folders into a Train/Validation/Test directory structure.
    """
    if not (train_ratio + val_ratio + test_ratio == 1.0):
        raise ValueError("Train, validation, and test ratios must sum to 1.")

    for class_name, input_dir in input_dirs.items():
        if not os.path.exists(input_dir):
            print(f"Input directory for '{class_name}' does not exist: {input_dir}")
            continue

        # Get all files from the directory
        files = [
            os.path.join(input_dir, f) for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))
        ]

        # Split into train, validation, and test
        train_files, temp_files = train_test_split(files, train_size=train_ratio, random_state=42)
        val_files, test_files = train_test_split(temp_files, test_size=test_ratio / (val_ratio + test_ratio),
                                                 random_state=42)

        # Define the splits
        splits = {
            "Train": train_files,
            "Validation": val_files,
            "Test": test_files,
        }

        # Copy files to the output directory
        for split_name, split_files in splits.items():
            split_dir = os.path.join(output_dir, split_name, class_name)
            os.makedirs(split_dir, exist_ok=True)

            for file_path in split_files:
                shutil.copy(file_path, os.path.join(split_dir, os.path.basename(file_path)))

            print(f"Copied {len(split_files)} files to {split_dir}")

    print(f"\nDataset split into Train, Validation, and Test sets under: {output_dir}")


# --- Training Function ---
def train_mobilenet(train_dir, val_dir, test_dir, output_dir):
    """
    Train a MobileNetV2 model using transfer learning with additional metrics for evaluation.
    """
    # Define parameters
    img_size = (224, 224)
    batch_size = 16
    epochs = 20

    # Image augmentation for training and preprocessing for test/validation
    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=45,
        zoom_range=0.5,
        brightness_range=[0.5, 1.5],
        width_shift_range=0.4,
        height_shift_range=0.4,
        shear_range=0.4,
        horizontal_flip=True,
        fill_mode="nearest"
    )
    val_test_gen = ImageDataGenerator(rescale=1.0 / 255)

    train_flow = train_gen.flow_from_directory(
        train_dir, target_size=img_size, batch_size=batch_size, class_mode="binary"
    )
    val_flow = val_test_gen.flow_from_directory(
        val_dir, target_size=img_size, batch_size=batch_size, class_mode="binary"
    )
    test_flow = val_test_gen.flow_from_directory(
        test_dir, target_size=img_size, batch_size=batch_size, class_mode="binary", shuffle=False
    )

    # Compute class weights
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_flow.classes),
        y=train_flow.classes
    )
    class_weights_dict = dict(enumerate(class_weights))

    # Load MobileNetV2 base model
    mobilenet_base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(img_size[0], img_size[1], 3))

    # Add custom layers
    x = mobilenet_base.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu", kernel_regularizer=regularizers.l2(0.01))(x)
    x = Dropout(0.6)(x)
    output = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=mobilenet_base.input, outputs=output)

    # Freeze base model layers except the last 20
    for layer in mobilenet_base.layers[:-20]:
        layer.trainable = False

    # Compile the model
    model.compile(optimizer=Adam(learning_rate=0.0001), loss="binary_crossentropy", metrics=["accuracy"])

    # Callbacks
    early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1)

    # Cosine decay learning rate scheduler
    def cosine_decay(epoch, lr):
        initial_lr = 0.0001
        decay = 0.5 * (1 + math.cos(epoch / epochs * math.pi))
        return initial_lr * decay

    lr_scheduler = LearningRateScheduler(cosine_decay, verbose=1)

    # Train the model
    history = model.fit(
        train_flow,
        validation_data=val_flow,
        epochs=epochs,
        callbacks=[early_stop, reduce_lr, lr_scheduler],
        class_weight=class_weights_dict
    )

    # Save the trained model
    model_path = os.path.join(output_dir, "mobilenet_fire_model.keras")
    model.save(model_path)
    print(f"\nModel saved to: {model_path}")

    # Evaluate on the test dataset
    test_loss, test_acc = model.evaluate(test_flow)
    print(f"\nTest Accuracy: {test_acc:.4f}, Test Loss: {test_loss:.4f}")

    # Predictions and evaluation metrics
    predictions = model.predict(test_flow)
    predicted_classes = (predictions > 0.5).astype("int32").flatten()
    true_classes = test_flow.classes
    class_labels = list(test_flow.class_indices.keys())

    # Confusion Matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    print("\nConfusion Matrix:")
    print(cm)

    # Plot Confusion Matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
    plt.figure(figsize=(8, 6))
    disp.plot(cmap=plt.cm.Blues, values_format='d')
    plt.title("Confusion Matrix")
    plt.show()

    # Precision, Recall, F1-Score
    precision = precision_score(true_classes, predicted_classes)
    recall = recall_score(true_classes, predicted_classes)
    f1 = f1_score(true_classes, predicted_classes)
    print(f"\nPrecision: {precision:.4f}")
    print(f"Recall (Sensitivity): {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")

    # Specificity (True Negative Rate)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp)
    print(f"Specificity (True Negative Rate): {specificity:.4f}")

    # Balanced Accuracy
    balanced_accuracy = (recall + specificity) / 2
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")

    # ROC-AUC Score
    roc_auc = roc_auc_score(true_classes, predictions)
    print(f"ROC-AUC: {roc_auc:.4f}")

    # Precision-Recall Curve (PR-AUC)
    precision_vals, recall_vals, _ = roc_curve(true_classes, predictions)
    pr_auc = auc(recall_vals, precision_vals)
    print(f"PR-AUC: {pr_auc:.4f}")

    # ROC Curve
    fpr, tpr, _ = roc_curve(true_classes, predictions)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.show()

    # Precision-Recall Curve
    plt.figure(figsize=(8, 6))
    plt.plot(recall_vals, precision_vals, lw=2, color='blue', label=f"PR Curve (AUC = {pr_auc:.2f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall (PR) Curve")
    plt.legend(loc="upper right")
    plt.show()


# --- Visualization Function ---
def visualize_training(history):
    """
    Visualize training and validation loss/accuracy over epochs.
    """
    plt.figure(figsize=(12, 4))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend(loc='lower right')

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(loc='upper right')

    plt.show()


# --- Main Execution ---
if __name__ == "__main__":
    # Paths to raw dataset
    input_dirs = {
        "Fire": r"C:\Users\fmint\Desktop\Kaggle_Fire_Images",
        "Not_Fire": r"C:\Users\fmint\Desktop\Kaggle_Not_Fire_Images",
    }
    output_dir = r"C:\Users\fmint\Desktop\Kaggle_Cleaned_Fire_Dataset"

    # Split dataset into Train/Validation/Test
    split_dataset(input_dirs, output_dir)

    # Define directories for subsets
    train_dir = os.path.join(output_dir, "Train")
    val_dir = os.path.join(output_dir, "Validation")
    test_dir = os.path.join(output_dir, "Test")

    # Train the model
    train_mobilenet(train_dir, val_dir, test_dir, output_dir)