import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


class LSTMModel:
    """
    LSTM model for stock price prediction.
    
    This class implements a Long Short-Term Memory neural network for predicting
    future stock prices based on historical data.
    """
    
    def __init__(self, sequence_length=60, features=None, model_path=None):
        """
        Initialize the LSTM model.
        
        Parameters:
        -----------
        sequence_length : int, default=60
            Number of time steps to look back for prediction
        features : list, default=None
            List of feature columns to use. If None, uses ['close', 'open', 'high', 'low', 'volume']
        model_path : str, default=None
            Path to save/load the trained model
        """
        self.sequence_length = sequence_length
        self.features = features if features else ['close', 'open', 'high', 'low', 'volume']
        self.model_path = model_path
        self.model = None
        self.scaler = MinMaxScaler()
        self.scaler_target = MinMaxScaler()
        self.history = None
        
    def load_data(self, csv_path):
        """
        Load stock data from CSV file.
        
        Parameters:
        -----------
        csv_path : str
            Path to the CSV file containing stock data
            
        Returns:
        --------
        pd.DataFrame
            Loaded and preprocessed stock data
        """
        df = pd.read_csv(csv_path)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        
        # Ensure all required features exist
        missing_features = [f for f in self.features if f not in df.columns]
        if missing_features:
            raise ValueError(f"Missing required features: {missing_features}")
            
        return df
    
    def prepare_data(self, df, target_column='close', train_split=0.8):
        """
        Prepare data for LSTM training by creating sequences and scaling.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Stock data DataFrame
        target_column : str, default='close'
            Column to predict
        train_split : float, default=0.8
            Proportion of data to use for training
            
        Returns:
        --------
        tuple
            (X_train, y_train, X_test, y_test, train_data, test_data)
        """
        # Select features
        feature_data = df[self.features].values
        
        # Scale features
        scaled_features = self.scaler.fit_transform(feature_data)
        
        # Scale target
        target_data = df[[target_column]].values
        scaled_target = self.scaler_target.fit_transform(target_data)
        
        # Create sequences
        X, y = [], []
        for i in range(self.sequence_length, len(scaled_features)):
            X.append(scaled_features[i-self.sequence_length:i])
            y.append(scaled_target[i, 0])
        
        X, y = np.array(X), np.array(y)
        
        # Split into train and test sets
        split_idx = int(len(X) * train_split)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Store train and test data for plotting
        train_data = df.iloc[self.sequence_length:split_idx].copy()
        test_data = df.iloc[split_idx+self.sequence_length:].copy()
        
        return X_train, y_train, X_test, y_test, train_data, test_data
    
    def build_model(self, lstm_units=50, dropout_rate=0.2, learning_rate=0.001):
        """
        Build the LSTM model architecture with a single LSTM layer.
        
        Parameters:
        -----------
        lstm_units : int, default=50
            Number of units in the LSTM layer
            - Higher values (e.g., 100): More capacity to learn complex patterns, but slower and may overfit
            - Lower values (e.g., 32): Faster training, less overfitting, but may miss patterns
            - Recommended: 50 for balanced performance
            
        dropout_rate : float, default=0.2
            Dropout rate for regularization (prevents overfitting)
            - Range: 0.0 to 0.5
            - 0.2 means 20% of connections are randomly dropped during training
            - Higher values (0.3-0.5): More regularization, prevents overfitting
            - Lower values (0.1-0.2): Less regularization, model learns more
            
        learning_rate : float, default=0.001
            Learning rate for the Adam optimizer
            - Controls how much to adjust weights during training
            - Higher values (0.01): Faster learning but may miss optimal solution
            - Lower values (0.0001): Slower but more precise learning
            - Recommended: 0.001 for most cases
            
        Returns:
        --------
        tf.keras.Model
            Compiled LSTM model
        """
        model = Sequential()
        
        # Single LSTM layer
        # - input_shape: (sequence_length, num_features) e.g., (60 days, 5 features)
        # - return_sequences=False: Only output the last time step
        model.add(LSTM(
            units=lstm_units,
            return_sequences=False,
            input_shape=(self.sequence_length, len(self.features))
        ))
        
        # Dropout layer for regularization
        # Randomly drops 20% of connections to prevent overfitting
        model.add(Dropout(dropout_rate))
        
        # Dense output layer
        # Outputs a single value: the predicted stock price
        model.add(Dense(units=1))
        
        # Compile model
        # - optimizer: Adam (adaptive learning rate)
        # - loss: MSE (Mean Squared Error) - measures prediction error
        # - metrics: MAE (Mean Absolute Error) - easier to interpret
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss='mean_squared_error', metrics=['mae'])
        
        self.model = model
        return model
    
    def train(self, X_train, y_train, X_val=None, y_val=None, 
              epochs=50, batch_size=32, verbose=1, 
              validation_split=0.1, patience=10):
        """
        Train the LSTM model.
        
        Parameters:
        -----------
        X_train : np.ndarray
            Training features
        y_train : np.ndarray
            Training targets
        X_val : np.ndarray, default=None
            Validation features (if None, uses validation_split)
        y_val : np.ndarray, default=None
            Validation targets (if None, uses validation_split)
        epochs : int, default=50
            Number of training epochs
        batch_size : int, default=32
            Batch size for training
        verbose : int, default=1
            Verbosity level
        validation_split : float, default=0.1
            Proportion of training data to use for validation
        patience : int, default=10
            Early stopping patience
            
        Returns:
        --------
        tf.keras.callbacks.History
            Training history
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=verbose
            )
        ]
        
        # Add model checkpoint if model_path is provided
        if self.model_path:
            os.makedirs(os.path.dirname(self.model_path) if os.path.dirname(self.model_path) else '.', exist_ok=True)
            callbacks.append(
                ModelCheckpoint(
                    self.model_path,
                    monitor='val_loss',
                    save_best_only=True,
                    verbose=verbose
                )
            )
        
        # Train model
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
            validation_split = None
        else:
            validation_data = None
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            validation_split=validation_split if validation_data is None else None,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        return self.history
    
    def predict(self, X):
        """
        Make predictions using the trained model.
        
        Parameters:
        -----------
        X : np.ndarray
            Input features
            
        Returns:
        --------
        np.ndarray
            Predicted values (in scaled form)
        """
        if self.model is None:
            raise ValueError("Model not trained. Train the model first.")
        
        predictions = self.model.predict(X, verbose=0)
        return predictions
    
    def inverse_transform_predictions(self, predictions):
        """
        Inverse transform predictions from scaled to original scale.
        
        Parameters:
        -----------
        predictions : np.ndarray
            Scaled predictions
            
        Returns:
        --------
        np.ndarray
            Predictions in original scale
        """
        # Reshape for inverse transform
        predictions_2d = predictions.reshape(-1, 1)
        return self.scaler_target.inverse_transform(predictions_2d).flatten()
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model on test data.
        
        Parameters:
        -----------
        X_test : np.ndarray
            Test features
        y_test : np.ndarray
            Test targets (scaled)
            
        Returns:
        --------
        dict
            Dictionary containing evaluation metrics
        """
        # Make predictions
        y_pred_scaled = self.predict(X_test)
        
        # Inverse transform
        y_test_original = self.inverse_transform_predictions(y_test.reshape(-1, 1))
        y_pred_original = self.inverse_transform_predictions(y_pred_scaled)
        
        # Calculate metrics
        mse = mean_squared_error(y_test_original, y_pred_original)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test_original, y_pred_original)
        r2 = r2_score(y_test_original, y_pred_original)
        
        # Calculate MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_test_original - y_pred_original) / y_test_original)) * 100
        
        metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'MAPE': mape
        }
        
        return metrics, y_test_original, y_pred_original
    
    def plot_training_history(self, save_path=None):
        """
        Plot training history (loss and MAE).
        
        Parameters:
        -----------
        save_path : str, default=None
            Path to save the plot
        """
        if self.history is None:
            raise ValueError("No training history available. Train the model first.")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot loss
        ax1.plot(self.history.history['loss'], label='Training Loss')
        if 'val_loss' in self.history.history:
            ax1.plot(self.history.history['val_loss'], label='Validation Loss')
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Plot MAE
        ax2.plot(self.history.history['mae'], label='Training MAE')
        if 'val_mae' in self.history.history:
            ax2.plot(self.history.history['val_mae'], label='Validation MAE')
        ax2.set_title('Model MAE')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('MAE')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_predictions(self, y_true, y_pred, dates=None, ticker='STOCK', save_path=None):
        """
        Plot actual vs predicted stock prices.
        
        Parameters:
        -----------
        y_true : np.ndarray
            Actual values
        y_pred : np.ndarray
            Predicted values
        dates : pd.Series or np.ndarray, default=None
            Dates for x-axis
        ticker : str, default='STOCK'
            Stock ticker symbol for title
        save_path : str, default=None
            Path to save the plot
        """
        plt.figure(figsize=(14, 6))
        
        if dates is not None:
            plt.plot(dates, y_true, label='Actual Price', linewidth=2, alpha=0.7)
            plt.plot(dates, y_pred, label='Predicted Price', linewidth=2, alpha=0.7)
            plt.xlabel('Date')
        else:
            plt.plot(y_true, label='Actual Price', linewidth=2, alpha=0.7)
            plt.plot(y_pred, label='Predicted Price', linewidth=2, alpha=0.7)
            plt.xlabel('Time Step')
        
        plt.ylabel('Price ($)')
        plt.title(f'LSTM Model Predictions - {ticker}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Predictions plot saved to: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def save_model(self, path):
        """
        Save the trained model.
        
        Parameters:
        -----------
        path : str
            Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save. Train the model first.")
        
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        self.model.save(path)
        print(f"Model saved to: {path}")
    
    def load_model(self, path):
        """
        Load a trained model.
        
        Parameters:
        -----------
        path : str
            Path to load the model from
        """
        self.model = tf.keras.models.load_model(path)
        print(f"Model loaded from: {path}")
    
    def predict_future(self, df, n_days=7):
        """
        Predict stock prices for the next N days.
        
        This method uses the trained model to predict future prices by:
        1. Taking the last 'sequence_length' days from the data
        2. Predicting the next day
        3. Adding the prediction to the sequence
        4. Repeating steps 2-3 for N days
        
        Parameters:
        -----------
        df : pd.DataFrame
            Historical stock data (must have all required features)
        n_days : int, default=7
            Number of days to predict into the future
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with predicted dates and prices
        """
        if self.model is None:
            raise ValueError("Model not trained. Train or load a model first.")
        
        # Get the last sequence_length days
        last_sequence = df[self.features].tail(self.sequence_length).values
        
        # Scale the data
        last_sequence_scaled = self.scaler.transform(last_sequence)
        
        # Store predictions
        future_predictions = []
        current_sequence = last_sequence_scaled.copy()
        
        # Predict iteratively for n_days
        for i in range(n_days):
            # Reshape for prediction: (1, sequence_length, num_features)
            current_batch = current_sequence.reshape(1, self.sequence_length, len(self.features))
            
            # Predict next day (scaled)
            next_pred_scaled = self.model.predict(current_batch, verbose=0)[0, 0]
            
            # Inverse transform to get actual price
            next_pred = self.scaler_target.inverse_transform([[next_pred_scaled]])[0, 0]
            future_predictions.append(next_pred)
            
            # Update sequence for next prediction
            # We need to create a full feature vector for the predicted day
            # For simplicity, we'll use the last day's values for other features
            # and update only the close price with our prediction
            new_row = current_sequence[-1].copy()
            new_row[0] = next_pred_scaled  # Update close price (assuming it's first feature)
            
            # Shift sequence: remove first day, add new prediction
            current_sequence = np.vstack([current_sequence[1:], new_row])
        
        # Create future dates
        last_date = pd.to_datetime(df['date'].iloc[-1])
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=n_days, freq='D')
        
        # Create results DataFrame
        future_df = pd.DataFrame({
            'date': future_dates,
            'predicted_price': future_predictions
        })
        
        return future_df



def train_lstm_model(ticker, data_dir='src/data/stocks', 
                     sequence_length=60, epochs=50, batch_size=32,
                     train_split=0.8, save_model_path=None,
                     save_plots_dir='src/data/plots'):
    """
    Convenience function to train an LSTM model for a stock ticker.
    
    Parameters:
    -----------
    ticker : str
        Stock ticker symbol
    data_dir : str, default='src/data/stocks'
        Directory containing stock CSV files
    sequence_length : int, default=60
        Number of time steps to look back
    epochs : int, default=50
        Number of training epochs
    batch_size : int, default=32
        Batch size for training
    train_split : float, default=0.8
        Train/test split ratio
    save_model_path : str, default=None
        Path to save the trained model
    save_plots_dir : str, default='src/data/plots'
        Directory to save plots
        
    Returns:
    --------
    LSTMModel
        Trained LSTM model
    """
    # Initialize model
    model = LSTMModel(sequence_length=sequence_length, model_path=save_model_path)
    
    # Load data
    csv_path = os.path.join(data_dir, f"{ticker}.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Data file not found: {csv_path}")
    
    df = model.load_data(csv_path)
    print(f"Loaded data: {len(df)} rows")
    
    # Prepare data
    X_train, y_train, X_test, y_test, train_data, test_data = model.prepare_data(
        df, target_column='close', train_split=train_split
    )
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Build model
    model.build_model(lstm_units=50, dropout_rate=0.2)
    print("\nModel Architecture:")
    model.model.summary()

    
    # Train model
    print("\nTraining model...")
    model.train(X_train, y_train, epochs=epochs, batch_size=batch_size, patience=10)
    
    # Evaluate model
    print("\nEvaluating model...")
    metrics, y_test_original, y_pred_original = model.evaluate(X_test, y_test)
    
    print("\nEvaluation Metrics:")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")
    
    # Plot training history
    if save_plots_dir:
        os.makedirs(save_plots_dir, exist_ok=True)
        history_path = os.path.join(save_plots_dir, f"{ticker}_lstm_training_history.png")
        model.plot_training_history(save_path=history_path)
    
    # Plot predictions
    if save_plots_dir:
        test_dates = test_data['date'].values
        predictions_path = os.path.join(save_plots_dir, f"{ticker}_lstm_predictions.png")
        model.plot_predictions(
            y_test_original, y_pred_original, 
            dates=test_dates, ticker=ticker, 
            save_path=predictions_path
        )
    
    # Save model if path provided
    if save_model_path:
        model.save_model(save_model_path)
    
    return model


if __name__ == "__main__":
    # Example usage
    ticker = "AAPL"
    data_dir = "src/data/stocks"
    
    model = train_lstm_model(
        ticker=ticker,
        data_dir=data_dir,
        sequence_length=60,
        epochs=50,
        batch_size=32,
        save_model_path=f"src/models/{ticker}_lstm_model.h5",
        save_plots_dir="src/data/plots"
    )
    
    print(f"\nLSTM model training completed for {ticker}!")

