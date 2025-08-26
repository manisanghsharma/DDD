#!/usr/bin/env python3
"""
Driver Drowsiness Detection Model
Dataset: https://www.kaggle.com/datasets/ismailnasri20/driver-drowsiness-dataset-ddd
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import cv2
from pathlib import Path
import zipfile
import requests
from tqdm import tqdm

class DrowsinessDetector:
    def __init__(self, img_size=(224, 224), batch_size=32):
        self.img_size = img_size
        self.batch_size = batch_size
        self.model = None
        self.history = None
        
    def download_dataset(self, dataset_path="drowsiness_dataset"):
        """
        Download and extract the dataset from Kaggle
        Note: You need to have kaggle API configured
        """
        print("Setting up dataset directory...")
        os.makedirs(dataset_path, exist_ok=True)
        
        # Instructions for manual download
        print("""
        To download the dataset:
        1. Install kaggle CLI: pip install kaggle
        2. Set up Kaggle API credentials (kaggle.json in ~/.kaggle/)
        3. Run: kaggle datasets download -d ismailnasri20/driver-drowsiness-dataset-ddd
        4. Extract the zip file to the 'drowsiness_dataset' folder
        
        Or manually download from: https://www.kaggle.com/datasets/ismailnasri20/driver-drowsiness-dataset-ddd
        """)
        
        return dataset_path
    
    def prepare_data_generators(self, dataset_path):
        """
        Create data generators for training and validation
        """
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.2
        )
        
        # Only rescaling for validation
        val_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )
        
        # Training generator
        train_generator = train_datagen.flow_from_directory(
            dataset_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        # Validation generator
        val_generator = val_datagen.flow_from_directory(
            dataset_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        return train_generator, val_generator
    
    def build_model(self, num_classes=4):
        """
        Build CNN model for drowsiness detection
        Expected classes: Alert, Drowsy, Sleepy, etc.
        """
        model = Sequential([
            # First Convolutional Block
            Conv2D(32, (3, 3), activation='relu', input_shape=(*self.img_size, 3)),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            
            # Second Convolutional Block
            Conv2D(64, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            
            # Third Convolutional Block
            Conv2D(128, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            
            # Fourth Convolutional Block
            Conv2D(256, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            
            # Flatten and Dense layers
            Flatten(),
            Dense(512, activation='relu'),
            Dropout(0.5),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def train_model(self, train_generator, val_generator, epochs=50):
        """
        Train the drowsiness detection model
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        # Callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=0.0001
        )
        
        # Train model
        print("Starting model training...")
        self.history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        return self.history
    
    def plot_training_history(self):
        """
        Plot training and validation accuracy/loss
        """
        if self.history is None:
            print("No training history available.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def evaluate_model(self, val_generator):
        """
        Evaluate model performance
        """
        if self.model is None:
            raise ValueError("Model not trained.")
        
        # Get predictions
        val_generator.reset()
        predictions = self.model.predict(val_generator, verbose=1)
        predicted_classes = np.argmax(predictions, axis=1)
        
        # Get true labels
        true_classes = val_generator.classes
        class_labels = list(val_generator.class_indices.keys())
        
        # Calculate accuracy
        accuracy = accuracy_score(true_classes, predicted_classes)
        print(f"Validation Accuracy: {accuracy:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(true_classes, predicted_classes, target_names=class_labels))
        
        # Confusion matrix
        cm = confusion_matrix(true_classes, predicted_classes)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_labels, yticklabels=class_labels)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return accuracy, predictions
    
    def save_model(self, filepath='drowsiness_model.h5'):
        """
        Save the trained model
        """
        if self.model is None:
            raise ValueError("No model to save.")
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='drowsiness_model.h5'):
        """
        Load a pre-trained model
        """
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
        return self.model
    
    def predict_single_image(self, image_path, class_labels=None):
        """
        Predict drowsiness for a single image
        """
        if self.model is None:
            raise ValueError("Model not loaded.")
        
        # Load and preprocess image
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.img_size)
        img = img / 255.0
        img = np.expand_dims(img, axis=0)
        
        # Make prediction
        prediction = self.model.predict(img)
        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction)
        
        if class_labels:
            predicted_label = class_labels[predicted_class]
            print(f"Predicted: {predicted_label} (Confidence: {confidence:.4f})")
        else:
            print(f"Predicted class: {predicted_class} (Confidence: {confidence:.4f})")
        
        return predicted_class, confidence


def main():
    """
    Main function to run the drowsiness detection pipeline
    """
    print("Driver Drowsiness Detection System")
    print("=" * 40)
    
    # Initialize detector
    detector = DrowsinessDetector(img_size=(224, 224), batch_size=32)
    
    # Setup dataset
    dataset_path = detector.download_dataset()
    
    # Check if dataset exists
    if not os.path.exists(dataset_path) or not os.listdir(dataset_path):
        print(f"""
        Dataset not found at {dataset_path}
        Please download the dataset manually from:
        https://www.kaggle.com/datasets/ismailnasri20/driver-drowsiness-dataset-ddd
        
        Extract it to the '{dataset_path}' folder with the following structure:
        {dataset_path}/
        ├── alert/
        ├── drowsy/
        ├── sleepy/
        └── yawn/
        """)
        return
    
    try:
        # Prepare data generators
        print("Preparing data generators...")
        train_gen, val_gen = detector.prepare_data_generators(dataset_path)
        
        # Build model
        print("Building model...")
        num_classes = len(train_gen.class_indices)
        model = detector.build_model(num_classes=num_classes)
        model.summary()
        
        # Train model
        print("Training model...")
        history = detector.train_model(train_gen, val_gen, epochs=30)
        
        # Plot training history
        detector.plot_training_history()
        
        # Evaluate model
        print("Evaluating model...")
        accuracy, predictions = detector.evaluate_model(val_gen)
        
        # Save model
        detector.save_model('drowsiness_detection_model.h5')
        
        print(f"\nTraining completed! Final accuracy: {accuracy:.4f}")
        
    except Exception as e:
        print(f"Error during training: {str(e)}")
        print("Make sure the dataset is properly downloaded and extracted.")


if __name__ == "__main__":
    main()