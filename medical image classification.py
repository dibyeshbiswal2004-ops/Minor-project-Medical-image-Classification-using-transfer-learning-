"""
Medical Image Classification - ALL 5 CNN Pre-trained Models
============================================================
Models  : ResNet50, VGG16, InceptionV3, EfficientNetB0, DenseNet121
Framework: TensorFlow / Keras
Outputs :
  - Confusion Matrix (per model)
  - Training Curves  (per model)
  - Sample Predictions grid (per model)
  - Model Comparison bar chart (all 5 together)
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')   # Save PNG without display window
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ── All 5 Pre-trained CNN Models ──────────────────────────────
from tensorflow.keras.applications import (
    ResNet50,
    VGG16,
    InceptionV3,
    EfficientNetB0,
    DenseNet121,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

print("=" * 60)
print("  Medical CNN  —  5 Pre-trained Models")
print(f"  TensorFlow : {tf.__version__}")
print(f"  GPU Found  : {len(tf.config.list_physical_devices('GPU')) > 0}")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
class Config:
    TRAIN_DIR      = "data/train"
    VAL_DIR        = "data/val"
    TEST_DIR       = "data/test"
    CHECKPOINT_DIR = "checkpoints"
    RESULTS_DIR    = "results"

    BATCH_SIZE     = 16
    EPOCHS_P1      = 15      # Phase 1: frozen backbone
    EPOCHS_P2      = 30      # Phase 2: fine tuning
    LR_P1          = 1e-3
    LR_P2          = 1e-5
    DROPOUT        = 0.5
    SEED           = 42
    NUM_SAMPLE_IMG = 12      # Images shown in sample predictions grid

cfg = Config()
tf.random.set_seed(cfg.SEED)
np.random.seed(cfg.SEED)

# ─────────────────────────────────────────────────────────────
# MODEL REGISTRY
# ─────────────────────────────────────────────────────────────
MODEL_REGISTRY = {
    "ResNet50": {
        "class":     ResNet50,
        "img_size":  (224, 224),
        "fine_tune": 140,
        "desc":      "Deep residual network, 50 layers",
        "color":     "#58a6ff",
    },
    "VGG16": {
        "class":     VGG16,
        "img_size":  (224, 224),
        "fine_tune": 15,
        "desc":      "Classic deep CNN, 16 layers",
        "color":     "#3fb950",
    },
    "InceptionV3": {
        "class":     InceptionV3,
        "img_size":  (299, 299),
        "fine_tune": 249,
        "desc":      "Google Inception, multi-scale convolutions",
        "color":     "#ffa657",
    },
    "EfficientNetB0": {
        "class":     EfficientNetB0,
        "img_size":  (224, 224),
        "fine_tune": 100,
        "desc":      "Best accuracy/speed tradeoff",
        "color":     "#f78166",
    },
    "DenseNet121": {
        "class":     DenseNet121,
        "img_size":  (224, 224),
        "fine_tune": 300,
        "desc":      "Dense connections, 121 layers",
        "color":     "#d2a8ff",
    },
}

# ─────────────────────────────────────────────────────────────
# DATA GENERATORS
# ─────────────────────────────────────────────────────────────
def create_generators(img_size):
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        cfg.TRAIN_DIR, target_size=img_size,
        batch_size=cfg.BATCH_SIZE, class_mode='categorical',
        shuffle=True, seed=cfg.SEED
    )
    val_gen = val_datagen.flow_from_directory(
        cfg.VAL_DIR, target_size=img_size,
        batch_size=cfg.BATCH_SIZE, class_mode='categorical', shuffle=False
    )
    test_gen = val_datagen.flow_from_directory(
        cfg.TEST_DIR, target_size=img_size,
        batch_size=cfg.BATCH_SIZE, class_mode='categorical', shuffle=False
    )
    return train_gen, val_gen, test_gen


def get_class_weights(train_gen):
    weights = compute_class_weight(
        'balanced',
        classes=np.unique(train_gen.classes),
        y=train_gen.classes
    )
    return dict(enumerate(weights))


# ─────────────────────────────────────────────────────────────
# BUILD MODEL
# ─────────────────────────────────────────────────────────────
def build_model(model_name, num_classes):
    info        = MODEL_REGISTRY[model_name]
    img_size    = info["img_size"]
    BackboneCls = info["class"]
    input_shape = (*img_size, 3)

    backbone = BackboneCls(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    backbone.trainable = False

    inputs  = keras.Input(shape=input_shape, name="input")
    x       = backbone(inputs, training=False)
    x       = layers.GlobalAveragePooling2D(name="gap")(x)
    x       = layers.BatchNormalization(name="bn1")(x)
    x       = layers.Dropout(cfg.DROPOUT, name="drop1")(x)
    x       = layers.Dense(512, activation='relu', name="dense_512")(x)
    x       = layers.BatchNormalization(name="bn2")(x)
    x       = layers.Dropout(0.3, name="drop2")(x)
    outputs = layers.Dense(num_classes, activation='softmax', name="output")(x)

    model = keras.Model(inputs, outputs, name=f"MedCNN_{model_name}")
    model.compile(
        optimizer=keras.optimizers.Adam(cfg.LR_P1),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model, backbone


# ─────────────────────────────────────────────────────────────
# CALLBACKS
# ─────────────────────────────────────────────────────────────
def get_callbacks(model_name, phase):
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    return [
        EarlyStopping(monitor='val_loss', patience=6,
                      restore_best_weights=True, verbose=0),
        ModelCheckpoint(
            filepath=f"{cfg.CHECKPOINT_DIR}/{model_name}_p{phase}.keras",
            monitor='val_accuracy', save_best_only=True, verbose=0),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=3, min_lr=1e-8, verbose=0),
    ]


# ─────────────────────────────────────────────────────────────
# PLOT 1 — TRAINING CURVES
# ─────────────────────────────────────────────────────────────
def save_training_curves(h1, h2, model_name):
    """Saves accuracy + loss curves for both training phases."""
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)

    acc   = h1.history['accuracy']     + h2.history['accuracy']
    vacc  = h1.history['val_accuracy'] + h2.history['val_accuracy']
    loss  = h1.history['loss']         + h2.history['loss']
    vloss = h1.history['val_loss']     + h2.history['val_loss']
    split = len(h1.history['accuracy'])
    ep    = range(len(acc))
    color = MODEL_REGISTRY[model_name]["color"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#0d1117')

    for ax in axes:
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#c9d1d9')
        ax.xaxis.label.set_color('#c9d1d9')
        ax.yaxis.label.set_color('#c9d1d9')
        ax.title.set_color('white')
        for sp in ax.spines.values():
            sp.set_edgecolor('#30363d')

    # Accuracy plot
    axes[0].plot(ep, acc,  color=color,    lw=2.5, label='Train Acc')
    axes[0].plot(ep, vacc, color='#f78166', lw=2.5, ls='--', label='Val Acc')
    axes[0].axvline(split, color='#ffd700', ls=':', lw=1.5,
                    alpha=0.9, label='Fine-tune start')
    axes[0].fill_between(ep, acc, vacc, alpha=0.07, color=color)
    axes[0].set_title(f'{model_name}  |  Accuracy', fontweight='bold', fontsize=13)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend(facecolor='#161b22', labelcolor='white', fontsize=9)
    axes[0].grid(alpha=0.12, color='#30363d')

    # Loss plot
    axes[1].plot(ep, loss,  color=color,    lw=2.5, label='Train Loss')
    axes[1].plot(ep, vloss, color='#f78166', lw=2.5, ls='--', label='Val Loss')
    axes[1].axvline(split, color='#ffd700', ls=':', lw=1.5,
                    alpha=0.9, label='Fine-tune start')
    axes[1].fill_between(ep, loss, vloss, alpha=0.07, color=color)
    axes[1].set_title(f'{model_name}  |  Loss', fontweight='bold', fontsize=13)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend(facecolor='#161b22', labelcolor='white', fontsize=9)
    axes[1].grid(alpha=0.12, color='#30363d')

    plt.suptitle(f'Training History  —  {model_name}',
                 color='white', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    path = f"{cfg.RESULTS_DIR}/{model_name}_training_curves.png"
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  [Training Curves ] Saved → {path}")


# ─────────────────────────────────────────────────────────────
# PLOT 2 — CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────
def save_confusion_matrix(y_true, y_pred, class_names, model_name):
    """Saves normalized confusion matrix heatmap."""
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)

    unique_labels = np.unique(np.concatenate([y_true, y_pred]))
    used_names    = [class_names[i] for i in unique_labels]
    cm      = confusion_matrix(y_true, y_pred, labels=unique_labels)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    # Show both raw counts and normalized values
    annot = np.array([[f"{cm_norm[i,j]:.2f}\n({cm[i,j]})"
                       for j in range(cm.shape[1])]
                      for i in range(cm.shape[0])])

    n = len(used_names)
    fig, ax = plt.subplots(figsize=(max(8, n * 1.6), max(6, n * 1.4)))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#0d1117')

    sns.heatmap(
        cm_norm, annot=annot, fmt='', cmap='Blues',
        xticklabels=used_names, yticklabels=used_names,
        ax=ax, linewidths=0.6, linecolor='#21262d',
        vmin=0, vmax=1,
        cbar_kws={"shrink": 0.8, "label": "Normalized Score"}
    )

    # Style colorbar
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.label.set_color('white')
    cbar.ax.tick_params(colors='white')

    ax.set_xlabel('Predicted Label', color='white', fontsize=12, labelpad=10)
    ax.set_ylabel('True Label',      color='white', fontsize=12, labelpad=10)
    ax.set_title(f'Confusion Matrix  —  {model_name}\n'
                 f'(value = normalized score,  number in () = count)',
                 color='white', fontsize=13, fontweight='bold', pad=15)
    ax.tick_params(colors='white')
    plt.setp(ax.get_xticklabels(), color='white', rotation=40, ha='right', fontsize=10)
    plt.setp(ax.get_yticklabels(), color='white', rotation=0,  fontsize=10)

    plt.tight_layout()
    path = f"{cfg.RESULTS_DIR}/{model_name}_confusion_matrix.png"
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  [Confusion Matrix ] Saved → {path}")


# ─────────────────────────────────────────────────────────────
# PLOT 3 — SAMPLE PREDICTIONS
# ─────────────────────────────────────────────────────────────
def save_sample_predictions(model, test_gen, class_names, model_name):
    """
    Shows a grid of test images with:
      - True label  (top)
      - Predicted label + confidence % (bottom)
      - Green border = correct, Red border = wrong
    """
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)

    test_gen.reset()
    images_list, labels_list = [], []

    # Collect enough images
    for images, labels in test_gen:
        images_list.append(images)
        labels_list.append(labels)
        if len(np.concatenate(labels_list)) >= cfg.NUM_SAMPLE_IMG:
            break

    images_all = np.concatenate(images_list, axis=0)[:cfg.NUM_SAMPLE_IMG]
    labels_all = np.concatenate(labels_list, axis=0)[:cfg.NUM_SAMPLE_IMG]

    # Predict
    preds_probs  = model.predict(images_all, verbose=0)
    pred_classes = np.argmax(preds_probs, axis=1)
    true_classes = np.argmax(labels_all,  axis=1)
    confidences  = np.max(preds_probs, axis=1)

    n    = len(images_all)
    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols,
                              figsize=(cols * 3.8, rows * 4.2))
    fig.patch.set_facecolor('#0d1117')

    for idx, ax in enumerate(axes.flatten()):
        ax.set_facecolor('#0d1117')
        if idx >= n:
            ax.axis('off')
            continue

        img        = images_all[idx]
        true_cls   = true_classes[idx]
        pred_cls   = pred_classes[idx]
        conf       = confidences[idx]
        correct    = (true_cls == pred_cls)

        border_col = '#3fb950' if correct else '#f85149'   # green / red
        status_sym = '✓' if correct else '✗'

        # Show image
        ax.imshow(img, cmap='gray' if img.shape[-1] == 1 else None)

        # Colored border
        for sp in ax.spines.values():
            sp.set_edgecolor(border_col)
            sp.set_linewidth(3)

        # Title: true label
        ax.set_title(
            f"True: {class_names[true_cls]}",
            color='#c9d1d9', fontsize=8.5, fontweight='bold', pad=4
        )

        # Bottom text: prediction + confidence
        ax.set_xlabel(
            f"{status_sym} Pred: {class_names[pred_cls]}  ({conf*100:.1f}%)",
            color=border_col, fontsize=8, labelpad=3
        )
        ax.set_xticks([])
        ax.set_yticks([])

    # Legend
    correct_patch = mpatches.Patch(color='#3fb950', label='Correct Prediction')
    wrong_patch   = mpatches.Patch(color='#f85149', label='Wrong Prediction')
    fig.legend(handles=[correct_patch, wrong_patch],
               loc='lower center', ncol=2,
               facecolor='#161b22', labelcolor='white',
               fontsize=10, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.02))

    correct_count = np.sum(pred_classes == true_classes)
    plt.suptitle(
        f'Sample Predictions  —  {model_name}\n'
        f'Correct: {correct_count}/{n}  '
        f'({correct_count/n*100:.0f}%)',
        color='white', fontsize=14, fontweight='bold', y=1.01
    )
    plt.tight_layout()
    path = f"{cfg.RESULTS_DIR}/{model_name}_sample_predictions.png"
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  [Sample Predictions] Saved → {path}")


# ─────────────────────────────────────────────────────────────
# PLOT 4 — MODEL COMPARISON (all 5 together)
# ─────────────────────────────────────────────────────────────
def save_model_comparison(all_results):
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)

    names  = [r["model_name"] for r in all_results]
    accs   = [r["test_acc"] * 100 for r in all_results]
    colors = [MODEL_REGISTRY[n]["color"] for n in names]

    fig, ax = plt.subplots(figsize=(13, 6))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')

    bars = ax.bar(names, accs, color=colors, width=0.55,
                  edgecolor='#30363d', linewidth=1.2)

    for bar, acc, col in zip(bars, accs, colors):
        # Value label on top of bar
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                f'{acc:.1f}%',
                ha='center', va='bottom',
                color='white', fontweight='bold', fontsize=12)
        # Gradient-like inner highlight
        ax.barh(0, 0)   # dummy

    ax.set_ylim(0, 110)
    ax.set_xlabel('CNN Model', color='#c9d1d9', fontsize=12, labelpad=8)
    ax.set_ylabel('Test Accuracy (%)', color='#c9d1d9', fontsize=12, labelpad=8)
    ax.set_title('Model Comparison  —  All 5 Pre-trained CNNs',
                 color='white', fontsize=15, fontweight='bold', pad=12)
    ax.tick_params(colors='#c9d1d9', labelsize=11)
    plt.setp(ax.get_xticklabels(), color='white')
    for sp in ax.spines.values():
        sp.set_edgecolor('#30363d')
    ax.grid(axis='y', alpha=0.15, color='#30363d')
    ax.axhline(max(accs), color='#ffd700', ls='--',
               alpha=0.5, lw=1.2, label=f'Best: {max(accs):.1f}%')
    ax.legend(facecolor='#161b22', labelcolor='white', fontsize=10)

    plt.tight_layout()
    path = f"{cfg.RESULTS_DIR}/model_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"\n  [Model Comparison  ] Saved → {path}")

    # Leaderboard
    sorted_r = sorted(all_results, key=lambda x: x["test_acc"], reverse=True)
    print("\n" + "=" * 50)
    print("  LEADERBOARD")
    print("=" * 50)
    for i, r in enumerate(sorted_r, 1):
        bar = "█" * int(r["test_acc"] * 25)
        print(f"  {i}. {r['model_name']:16s} {bar:25s} {r['test_acc']*100:.2f}%")
    print("=" * 50)
    print(f"  🏆 WINNER: {sorted_r[0]['model_name']} "
          f"({sorted_r[0]['test_acc']*100:.2f}%)")
    print("=" * 50)


# ─────────────────────────────────────────────────────────────
# TRAIN ONE MODEL  (all 3 plots generated here)
# ─────────────────────────────────────────────────────────────
def train_model(model_name, num_classes, class_names, class_weights):
    print(f"\n{'='*60}")
    print(f"  Model : {model_name}")
    print(f"  Info  : {MODEL_REGISTRY[model_name]['desc']}")
    print(f"{'='*60}")

    img_size = MODEL_REGISTRY[model_name]["img_size"]
    fine_at  = MODEL_REGISTRY[model_name]["fine_tune"]

    train_gen, val_gen, test_gen = create_generators(img_size)
    model, backbone = build_model(model_name, num_classes)

    # ── Phase 1: Feature Extraction ───────────────────────────
    print(f"\n  Phase 1 — Feature Extraction (backbone frozen)")
    h1 = model.fit(
        train_gen,
        epochs=cfg.EPOCHS_P1,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=get_callbacks(model_name, 1),
        verbose=1
    )

    # ── Phase 2: Fine Tuning ───────────────────────────────────
    print(f"\n  Phase 2 — Fine Tuning (top CNN layers unfrozen)")
    backbone.trainable = True
    for layer in backbone.layers[:fine_at]:
        layer.trainable = False

    frozen   = sum(1 for l in backbone.layers if not l.trainable)
    unfrozen = sum(1 for l in backbone.layers if l.trainable)
    print(f"  Frozen: {frozen}  |  Unfrozen: {unfrozen}")

    model.compile(
        optimizer=keras.optimizers.Adam(cfg.LR_P2),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    h2 = model.fit(
        train_gen,
        epochs=cfg.EPOCHS_P2,
        initial_epoch=cfg.EPOCHS_P1,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=get_callbacks(model_name, 2),
        verbose=1
    )

    # ── Evaluate ───────────────────────────────────────────────
    print(f"\n  Evaluating on test set...")
    results  = model.evaluate(test_gen, verbose=0)
    test_acc = results[1]
    print(f"  Test Accuracy: {test_acc*100:.2f}%")

    test_gen.reset()
    y_pred_probs = model.predict(test_gen, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_gen.classes

    unique_labels = np.unique(np.concatenate([y_true, y_pred]))
    used_names    = [class_names[i] for i in unique_labels]
    print(f"\n  Classification Report — {model_name}:")
    print(classification_report(y_true, y_pred,
                                labels=unique_labels,
                                target_names=used_names))

    # ── Save all 3 plots ───────────────────────────────────────
    print(f"\n  Saving plots for {model_name}...")
    save_training_curves(h1, h2, model_name)
    save_confusion_matrix(y_true, y_pred, class_names, model_name)
    save_sample_predictions(model, test_gen, class_names, model_name)

    return {
        "model_name": model_name,
        "test_acc":   test_acc,
        "y_true":     y_true,
        "y_pred":     y_pred,
    }


# ─────────────────────────────────────────────────────────────
# DEMO DATA  (auto-generated if no real data found)
# ─────────────────────────────────────────────────────────────
def create_demo_data():
    from PIL import Image
    import random
    classes = ['Cardiomegaly', 'Edema', 'Tuberculosis',
               'covid19', 'lungopacity', 'viralpneumonia']
    splits  = {'train': 120, 'val': 40, 'test': 30}
    print("\n  Creating synthetic demo data...")
    print("  ⚠ For real accuracy use 300-500 actual X-ray images/class!\n")
    for split, n in splits.items():
        for cls in classes:
            path = Path(f"data/{split}/{cls}")
            path.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                color = tuple(random.randint(20, 200) for _ in range(3))
                arr   = np.ones((299, 299, 3), dtype=np.uint8) * np.array(color)
                noise = np.random.randint(0, 80, (299, 299, 3), dtype=np.uint8)
                arr   = np.clip(arr.astype(int) + noise, 0, 255).astype(np.uint8)
                Image.fromarray(arr).save(path / f"{cls}_{i:04d}.jpg")
    print("  Demo data ready!\n")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    # ── Select models to train ─────────────────────────────────
    # Remove any model name from this list to skip it
    MODELS_TO_TRAIN = [
        "ResNet50",
        "VGG16",
        "InceptionV3",
        "EfficientNetB0",
        "DenseNet121",
    ]

    if not Path(cfg.TRAIN_DIR).exists():
        create_demo_data()

    # Detect classes from train folder
    tmp_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
        cfg.TRAIN_DIR, target_size=(224, 224),
        batch_size=1, class_mode='categorical'
    )
    num_classes   = tmp_gen.num_classes
    class_names   = list(tmp_gen.class_indices.keys())
    class_weights = get_class_weights(tmp_gen)
    del tmp_gen

    print(f"\n  Classes ({num_classes}): {class_names}")
    print(f"  Training  : {MODELS_TO_TRAIN}\n")

    all_results = []
    for model_name in MODELS_TO_TRAIN:
        result = train_model(model_name, num_classes,
                             class_names, class_weights)
        all_results.append(result)

    # Final comparison chart
    save_model_comparison(all_results)

    # Summary
    print("\n" + "=" * 60)
    print("  ALL DONE!  Files saved in  results/")
    print("=" * 60)
    for name in MODELS_TO_TRAIN:
        print(f"  📈  {name}_training_curves.png")
        print(f"  📊  {name}_confusion_matrix.png")
        print(f"  🖼   {name}_sample_predictions.png")
        print()
    print(f"  🏆  model_comparison.png  ← All 5 side by side")
    print("=" * 60)


if __name__ == "__main__":
    main()
