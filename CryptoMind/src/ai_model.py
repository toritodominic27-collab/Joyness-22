import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


class LSTMPredictor:
    def __init__(self, model_path="model.h5", sequence_length=60):
        self.model_path = model_path
        self.scaler_path = model_path.replace('.h5', '_scaler.pkl')
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None
        
    def prepare_data(self, prices):
        prices = np.array(prices).reshape(-1, 1)
        scaled_data = self.scaler.fit_transform(prices)
        
        X, y = [], []
        for i in range(self.sequence_length, len(scaled_data)):
            X.append(scaled_data[i-self.sequence_length:i, 0])
            y.append(1 if scaled_data[i, 0] > scaled_data[i-1, 0] else 0)
        
        return np.array(X), np.array(y)
    
    def build_model(self, input_shape):
        model = Sequential([
            LSTM(units=50, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(units=50, return_sequences=True),
            Dropout(0.2),
            LSTM(units=50, return_sequences=False),
            Dropout(0.2),
            Dense(units=25),
            Dense(units=1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self, prices, epochs=50, batch_size=32, validation_split=0.2):
        print("\n" + "=" * 80)
        print("  AI MODEL TRAINING")
        print("=" * 80)
        print(f"Preparing data from {len(prices)} price points...")
        
        X, y = self.prepare_data(prices)
        
        if len(X) < 100:
            print("Error: Insufficient data for training. Need at least 100 sequences.")
            return False
        
        print(f"Created {len(X)} training sequences")
        print(f"Building LSTM model...")
        
        X = X.reshape((X.shape[0], X.shape[1], 1))
        
        self.model = self.build_model((X.shape[1], 1))
        
        print("\nModel Architecture:")
        self.model.summary()
        
        print("\nTraining model...")
        
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping],
            verbose=1
        )
        
        final_accuracy = history.history['accuracy'][-1]
        final_val_accuracy = history.history['val_accuracy'][-1]
        
        print("\n" + "=" * 80)
        print(f"Training Complete!")
        print(f"Final Training Accuracy: {final_accuracy*100:.2f}%")
        print(f"Final Validation Accuracy: {final_val_accuracy*100:.2f}%")
        print("=" * 80)
        
        self.save_model()
        
        return True
    
    def predict_next_move(self, recent_prices):
        if self.model is None:
            if os.path.exists(self.model_path):
                self.load_model()
            else:
                return None, None
        
        if len(recent_prices) < self.sequence_length:
            print(f"Error: Need at least {self.sequence_length} prices for prediction")
            return None, None
        
        last_sequence = recent_prices[-self.sequence_length:]
        last_sequence = np.array(last_sequence).reshape(-1, 1)
        scaled_sequence = self.scaler.transform(last_sequence)
        
        X_pred = scaled_sequence.reshape(1, self.sequence_length, 1)
        
        prediction = self.model.predict(X_pred, verbose=0)
        confidence = float(prediction[0][0])
        
        if confidence > 0.5:
            direction = "UP"
            confidence_pct = confidence * 100
        else:
            direction = "DOWN"
            confidence_pct = (1 - confidence) * 100
        
        return direction, confidence_pct
    
    def save_model(self):
        if self.model is not None:
            self.model.save(self.model_path)
            joblib.dump(self.scaler, self.scaler_path)
            print(f"\nModel saved to {self.model_path}")
            print(f"Scaler saved to {self.scaler_path}")
    
    def load_model(self):
        if os.path.exists(self.model_path) and os.path.exists(self.scaler_path):
            self.model = load_model(self.model_path)
            self.scaler = joblib.load(self.scaler_path)
            print(f"Model loaded from {self.model_path}")
            print(f"Scaler loaded from {self.scaler_path}")
            return True
        return False
