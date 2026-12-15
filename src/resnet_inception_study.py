
##### Installs
"""

'''Package installation'''
# Install
!pip install -q -U tensorflow keras tf-keras tensorboard-plugin-profile

"""##### Libraries"""

import os
import random
import datetime
import time
import zipfile
import warnings
import ngrok
from psutil import virtual_memory
import shutil

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import models, layers, optimizers, utils, callbacks, applications, mixed_precision
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
from tensorflow.keras.utils import Sequence
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.applications import ResNet50, InceptionV3
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Flatten, Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import LearningRateScheduler

import cv2
from PIL import Image
from pathlib import Path
from sklearn.metrics import classification_report
from matplotlib import pyplot as plt
import matplotlib.patches as patches

# Google Colab
from google.colab import files

# Ignore warnings
warnings.filterwarnings("ignore")

import tensorflow as tf
print(tf.__version__)

"""##### General Functions"""

'''General Functions'''
# GPU Configuration
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        # Currently, memory growth needs to be the same across GPUs
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        # Memory growth must be set before GPUs have been initialized
        print(e)

def extract_dataset(zip_path, extract_to):
    """Extract dataset if not already extracted, with detailed directory content checking."""
    extracted_flag = False  # To track if we need to extract

    # Check specific directories that should exist after extraction
    required_dirs = ['train', 'test']
    for dir_name in required_dirs:
        full_dir_path = os.path.join(extract_to, 'car_data', dir_name)
        if not os.path.exists(full_dir_path) or not os.listdir(full_dir_path):
            extracted_flag = True  # If any required directory is empty or missing, we need to extract
            break

    if extracted_flag:
        if not os.path.exists(extract_to):
            os.makedirs(extract_to, exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
            print("Extracted the following files and directories:")
            for file_name in zip_ref.namelist():
                print(file_name)  # Log each file name
            print("Dataset extracted to:", extract_to)
    else:
        print("Dataset already extracted.")

"""##### Plotting Functions"""

def plot_sample_images(data, image_dir, num_samples=5):
    sample_data = data.sample(num_samples)
    fig, axes = plt.subplots(num_samples, 2, figsize=(8, num_samples * 3))

    for i, (idx, row) in enumerate(sample_data.iterrows()):
        img_path = os.path.join(image_dir, row['class_name'], row['image_name'])
        image = Image.open(img_path)

        # Plot image without bounding box
        axes[i, 0].imshow(image)
        axes[i, 0].axis('off')
        axes[i, 0].set_title('No Bounding Box')

        # Plot image with bounding box
        axes[i, 1].imshow(image)
        axes[i, 1].axis('off')
        rect = patches.Rectangle((row['x_min'], row['y_min']), row['x_max'] - row['x_min'], row['y_max'] - row['y_min'], linewidth=1, edgecolor='r', facecolor='none')
        axes[i, 1].add_patch(rect)
        axes[i, 1].set_title(f"Class: {row['class_name']}")

    plt.tight_layout()
    plt.show()

def plot_training_curves(history_resnet, history_inception):
    # Extract ResNet history
    resnet_acc = history_resnet.history['accuracy']
    resnet_val_acc = history_resnet.history['val_accuracy']
    resnet_loss = history_resnet.history['loss']
    resnet_val_loss = history_resnet.history['val_loss']

    # Extract InceptionV3 history
    inception_acc = history_inception.history['accuracy']
    inception_val_acc = history_inception.history['val_accuracy']
    inception_loss = history_inception.history['loss']
    inception_val_loss = history_inception.history['val_loss']

    # Use the minimum number of epochs completed by both models
    min_epochs = min(len(resnet_acc), len(inception_acc))
    epochs = range(1, min_epochs + 1)

    # Plot accuracy
    plt.figure(figsize=(14, 7))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, resnet_acc[:min_epochs], 'b-', label='ResNet Training Acc')
    plt.plot(epochs, resnet_val_acc[:min_epochs], 'r-', label='ResNet Validation Acc')
    plt.plot(epochs, inception_acc[:min_epochs], 'b--', label='Inception Training Acc')
    plt.plot(epochs, inception_val_acc[:min_epochs], 'r--', label='Inception Validation Acc')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs, resnet_loss[:min_epochs], 'b-', label='ResNet Training Loss')
    plt.plot(epochs, resnet_val_loss[:min_epochs], 'r-', label='ResNet Validation Loss')
    plt.plot(epochs, inception_loss[:min_epochs], 'b--', label='Inception Training Loss')
    plt.plot(epochs, inception_val_loss[:min_epochs], 'r--', label='Inception Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.show()

def plot_evaluation_results(evaluate_results):
    # Prepare data for plotting
    labels = list(evaluate_results.keys())
    loss = [results[0] for results in evaluate_results.values()]
    accuracy = [results[1] for results in evaluate_results.values()]

    x = range(len(labels))  # the label locations

    # Plotting
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Bar chart for loss
    ax1.set_xlabel('Model')
    ax1.set_ylabel('Loss', color='tab:red')
    ax1.bar(x, loss, color='tab:red', width=0.4, label='Loss')
    ax1.tick_params(axis='y', labelcolor='tab:red')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.legend(loc='upper left')

    # Twin axis for accuracy
    ax2 = ax1.twinx()
    ax2.set_ylabel('Accuracy', color='tab:blue')
    ax2.plot(x, accuracy, color='tab:blue', marker='o', label='Accuracy')
    ax2.tick_params(axis='y', labelcolor='tab:blue')
    ax2.legend(loc='upper right')

    # Title and show
    plt.title('Model Evaluation Results')
    fig.tight_layout()
    plt.show()

"""##### Data Handling"""

def initialize_directories():
    """Define and ensure all required directories exist."""
    base_path = Path('/content/drive/MyDrive/data/stanford_cars_dataset')
    train_dir = base_path / 'car_data/train'
    validation_dir = base_path / 'car_data/validation'
    annotations_dir = Path('/content/drive/MyDrive/data/stanford_cars_dataset_annotations')  # Corrected path

    # Check and create directories if they don't exist
    for dir_path in [train_dir, validation_dir, annotations_dir]:
        os.makedirs(dir_path, exist_ok=True)

    return train_dir, validation_dir, annotations_dir

def load_and_prepare_data(annotations_dir):
    """Load annotations and prepare data by merging with class names."""
    annotations, class_names = load_annotations(annotations_dir)
    if annotations is None or class_names is None:
        print("Error: Data could not be loaded.")
        return None, None

    try:
        # Ensure data types are consistent for merging
        annotations['train']['class_id'] = annotations['train']['class_id'].astype(int)
        class_names['class_id'] = class_names['class_id'].astype(int)

        # Merge class names with annotations
        annotations['train'] = annotations['train'].merge(class_names, on='class_id', how='left')
        annotations['test'] = annotations['test'].merge(class_names, on='class_id', how='left')
        if not annotations['val'].empty:
            annotations['val']['class_id'] = annotations['val']['class_id'].astype(int)
            annotations['val'] = annotations['val'].merge(class_names, on='class_id', how='left')

        print("Annotations and class names loaded and merged successfully.")
        return annotations, class_names
    except Exception as e:
        print(f"An error occurred during data preparation: {e}")
        return None, None

"""###### Create Validation Set"""

def load_annotations(annotations_dir):
    """Load annotations and class names CSVs from a given annotations directory."""
    try:
        annotations_dir = Path(annotations_dir)
        val_path = annotations_dir / 'anno_val.csv'

        annotations = {
            'train': pd.read_csv(annotations_dir / 'anno_train.csv'),
            'test': pd.read_csv(annotations_dir / 'anno_test.csv'),
            'val': pd.read_csv(val_path) if val_path.exists() and pd.read_csv(val_path).shape[0] > 0 else pd.DataFrame(columns=['image_name', 'x_min', 'y_min', 'x_max', 'y_max', 'class_id'])
        }
        class_names = pd.read_csv(annotations_dir / 'names.csv')

        # Debugging: Confirm the types
        print(f"Type of class_names: {type(class_names)}")
        print(f"Columns in class_names: {class_names.columns}")

        return annotations, class_names

    except Exception as e:
        print(f"Failed to load annotations: {e}")
        return None, None

def create_validation_set(train_dir, validation_dir, annotations_dir, validation_split=0.2):
    """
    Create a validation set by moving a specified percentage of images from the training set.
    If validation set already exists, skip creation.
    """
    train_dir = Path(train_dir)
    validation_dir = Path(validation_dir)

    if validation_dir.exists() and any(validation_dir.iterdir()):
        print("Validation set already exists. Skipping creation.")
        return None

    annotations, class_names = load_annotations(annotations_dir)
    # Check if annotations or class names DataFrames are empty
    if annotations['train'].empty or annotations['test'].empty or class_names.empty:
        print("Failed to load annotations or class names properly.")
        return None

    class_names_dict = dict(zip(class_names['class_id'], class_names['class_name']))
    print(f"Class Names Dictionary: {class_names_dict}")  # Debug output

    train_df = annotations['train']

    # Check class ID coverage
    if set(train_df['class_id']).difference(class_names_dict.keys()):
        print("Mismatch in class IDs between annotations and class names.")
        return None

    # Calculate the number of files to move to validation
    num_validation = int(len(train_df) * validation_split)
    validation_files = train_df.sample(n=num_validation)

    validation_df = pd.DataFrame(columns=train_df.columns)

    # Move files and update DataFrames
    for index, row in validation_files.iterrows():
        class_id = row['class_id']
        if class_id not in class_names_dict:
            print(f"Class ID {class_id} not found in class names.")
            continue
        class_name = class_names_dict[class_id]
        image_path = train_dir / class_name / row['image_name']
        if image_path.exists():
            class_dir = validation_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(image_path), class_dir / row['image_name'])
            validation_df = pd.concat([validation_df, pd.DataFrame([row])], ignore_index=True)

    train_df = train_df.drop(validation_files.index)
    validation_df.to_csv(annotations_dir / 'anno_val.csv', index=False)
    train_df.to_csv(annotations_dir / 'anno_train.csv', index=False)

    print("Validation set created and CSVs updated.")
    return train_df, validation_df

"""##### Model Functions"""

def create_model(base_model, num_classes, include_dropout=False, dropout_rate=0.5, final_activation='softmax'):
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    if include_dropout:
        x = Dropout(dropout_rate)(x)
    predictions = Dense(num_classes, activation=final_activation)(x)
    model = Model(inputs=base_model.input, outputs=predictions)
    return model

def setup_models(num_classes=196):
    """Create and compile ResNet and InceptionV3 models."""
    base_model_resnet = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model_inception = InceptionV3(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

    model_resnet = create_model(base_model_resnet, num_classes, include_dropout=True, dropout_rate=0.5)
    model_inception = create_model(base_model_inception, num_classes, include_dropout=True, dropout_rate=0.5)

    for layer in base_model_resnet.layers:
        layer.trainable = False

    for layer in base_model_inception.layers:
        layer.trainable = False

    model_resnet.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    model_inception.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])

    return model_resnet, model_inception

def lr_schedule(epoch):
    initial_lr = 0.001
    decay_rate = 0.96
    decay_steps = 10
    lr = initial_lr * (decay_rate ** (epoch // decay_steps))
    return lr

def setup_and_train_models(train_dir, validation_dir):
    """Setup and train models."""
    model_resnet, model_inception = setup_models()
    # For ResNet50
    history_resnet = train_model(model_resnet, train_dir, validation_dir, input_size=(224, 224))
    # For InceptionV3
    history_inception = train_model(model_inception, train_dir, validation_dir, input_size=(299, 299))
    return model_resnet, model_inception, history_resnet, history_inception

def train_model(model, train_dir, validation_dir, input_size=(224, 224), epochs=10, batch_size=256):
    """Train a model with the given data using data augmentation, and save the best model."""
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest')

    test_val_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=input_size,
        batch_size=batch_size,
        class_mode='categorical')

    validation_generator = test_val_datagen.flow_from_directory(
        validation_dir,
        target_size=input_size,
        batch_size=batch_size,
        class_mode='categorical')

    # Setup callbacks
    log_dir = f"logs/fit/{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)
    lr_scheduler = LearningRateScheduler(lr_schedule)

    early_stopper = EarlyStopping(
        monitor='val_loss',  # Monitor validation loss
        patience=3,         # Stop after 3 epochs of no improvement
        verbose=1)

    checkpoint = ModelCheckpoint(
        'best_model.h5',    # Path where the model will be saved
        monitor='val_loss', # Monitor validation loss
        save_best_only=True,# Only save the model if it's the best
        verbose=1)

    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=validation_generator,
        callbacks=[tensorboard_callback, early_stopper, checkpoint, lr_scheduler])

    return history

def evaluate_models(models, validation_generator):
    """Evaluate a list of models on the validation dataset."""
    results = {}
    for model_name, model in models.items():
        results[model_name] = model.evaluate(validation_generator)
        print(f"Results for {model_name}:")
        print(f"Loss: {results[model_name][0]}")
        print(f"Accuracy: {results[model_name][1]}")
    return results

"""##### Main"""

# Commented out IPython magic to ensure Python compatibility.
def main():
    # Check for GPU availability
    gpu_info = !nvidia-smi
    gpu_info = '\n'.join(gpu_info)
    if gpu_info.find('failed') >= 0:
      print('Not connected to a GPU')
    else:
      print(gpu_info)

    # Check available RAM
    ram_gb = virtual_memory().total / 1e9
    print('Your runtime has {:.1f} gigabytes of available RAM\n'.format(ram_gb))

    if ram_gb < 20:
      print('Not using a high-RAM runtime')
    else:
      print('You are using a high-RAM runtime!')

    # Set random seed for reproducibility
    random_seed = 42
    tf.random.set_seed(random_seed)
    np.random.seed(random_seed)
    print("Random seed set.\n")

    # Set mixed precision policy
    policy = mixed_precision.Policy('mixed_float16')
    mixed_precision.set_global_policy(policy)
    print('Compute dtype:', policy.compute_dtype)
    print('Variable dtype:', policy.variable_dtype)

    # Install TensorBoard extension
#     %load_ext tensorboard
#     %tensorboard --logdir logs/fit --bind_all
    print("TensorBoard extension installed.\n")

    # Define and extract the dataset if not already present
    print("Extracting the dataset...\n")
    zip_path = '/content/drive/MyDrive/data/car_data.zip'
    extract_to = '/content/drive/MyDrive/data/stanford_cars_dataset/'
    extract_dataset(zip_path, extract_to)
    print("Dataset extracted.\n")

    # Initialize directories
    print("Initializing directories...\n")
    train_dir, validation_dir, annotations_dir = initialize_directories()
    print("Directories initialized.\n")

    print("Loading and preparing data...\n")
    annotations, class_names = load_and_prepare_data(annotations_dir)
    # Ensure that annotations and class_names are loaded successfully
    if annotations['train'].empty or annotations['test'].empty or class_names.empty:
        print("Data loading failed.")
        return
    print("Data loaded and prepared.\n")

    # Create validation set
    print("Creating validation set...\n")
    result = create_validation_set(train_dir, validation_dir, annotations_dir)
    if result:
        train_df, val_df = result
        print("Validation set and CSVs updated.")
    else:
        print("No changes made or error occurred.")

    # Plot sample images from training and validation datasets
    print("Plotting sample images...\n")
    plot_sample_images(annotations['train'], train_dir)
    plot_sample_images(annotations['val'], validation_dir)

    # Setup models and train
    print("Setting up and training models...\n")
    model_resnet, model_inception, history_resnet, history_inception = setup_and_train_models(train_dir, validation_dir)
    # Ensure that models are set up and trained successfully
    print("Models set up and trained.\n")

    # Plot training and validation curves
    print("Plotting training and validation curves...\n")
    plot_training_curves(history_resnet, history_inception)
    print("Training and validation curves plotted.\n")

    # Setup the validation data generator for model evaluation
    print("Setting up validation data generator...\n")
    test_val_datagen = ImageDataGenerator(rescale=1./255)
    validation_generator = test_val_datagen.flow_from_directory(
        validation_dir,
        target_size=(224, 224),
        batch_size=256,
        class_mode='categorical')
    print("Validation data generator set up.\n")

    # Evaluate models
    print("Evaluating models...\n")
    models = {'ResNet50': model_resnet, 'InceptionV3': model_inception}
    # Run the evaluation function
    evaluate_results = evaluate_models(models, validation_generator)
    print("Models evaluated.\n")

    # Plot evaluation results
    print("Plotting evaluation results...\n")
    plot_evaluation_results(evaluate_results)
    print("Evaluation results plotted.\n")
    print("Done!")

"""##### Runtime"""

# Run the main function
if __name__ == "__main__":
    main()