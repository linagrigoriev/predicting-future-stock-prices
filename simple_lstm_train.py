"""
Simple LSTM Training and Future Prediction Script

This script demonstrates:
1. How to train an LSTM model
2. How to evaluate it
3. How to predict future stock prices

SIMPLIFIED VERSION - Uses only ONE LSTM layer for easier understanding
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src', 'models'))

from lstm_model import LSTMModel
import pandas as pd
import matplotlib.pyplot as plt


def train_and_predict_simple(ticker='AAPL', predict_days=7):
    """
    Train LSTM model and predict future prices.
    
    Parameters:
    -----------
    ticker : str
        Stock ticker symbol (AAPL, GOOGL, or MSFT)
    predict_days : int
        Number of days to predict into the future
    """
    
    print("=" * 80)
    print(f"SIMPLE LSTM TRAINING & PREDICTION FOR {ticker}")
    print("=" * 80)
    print()
    
    # ========================================
    # STEP 1: INITIALIZE THE MODEL
    # ========================================
    print("STEP 1: Initializing LSTM Model")
    print("-" * 80)
    
    sequence_length = 60  # Use past 60 days to predict next day
    model = LSTMModel(sequence_length=sequence_length)
    
    print(f"✓ Model initialized with sequence length: {sequence_length} days")
    print(f"  This means: Use past 60 days → Predict next day")
    print()
    
    # ========================================
    # STEP 2: LOAD THE DATA
    # ========================================
    print("STEP 2: Loading Stock Data")
    print("-" * 80)
    
    csv_path = f"data/stocks/{ticker}.csv"
    df = model.load_data(csv_path)
    
    print(f"✓ Loaded {len(df)} days of data")
    print(f"  Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"  Features used: {', '.join(model.features)}")
    print()
    
    # ========================================
    # STEP 3: PREPARE DATA FOR TRAINING
    # ========================================
    print("STEP 3: Preparing Data")
    print("-" * 80)
    
    X_train, y_train, X_test, y_test, train_data, test_data = model.prepare_data(
        df, target_column='close', train_split=0.8
    )
    
    print(f"✓ Data prepared:")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples: {len(X_test)}")
    print(f"  Input shape: {X_train.shape}")
    print(f"  → Each sample has {X_train.shape[1]} days × {X_train.shape[2]} features")
    print()
    
    # ========================================
    # STEP 4: BUILD THE MODEL
    # ========================================
    print("STEP 4: Building LSTM Model")
    print("-" * 80)
    
    # PARAMETERS EXPLAINED:
    # - lstm_units=50: Number of LSTM cells (neurons)
    # - dropout_rate=0.2: 20% of connections dropped to prevent overfitting
    # - learning_rate=0.001: How fast the model learns
    
    model.build_model(
        lstm_units=50,
        dropout_rate=0.2,
        learning_rate=0.001
    )
    
    print("✓ Model architecture:")
    print()
    print("  Input (60 days × 5 features)")
    print("      ↓")
    print("  LSTM Layer (50 units)")
    print("      ↓")
    print("  Dropout (20%)")
    print("      ↓")
    print("  Dense Output (1 value = predicted price)")
    print()
    
    # Show detailed summary
    model.model.summary()
    print()
    
    # STEP 5: TRAIN THE MODEL
    print("STEP 5: Training the Model")
    print("Training for 100 epochs with early stopping...")
    print("(Training will stop early if no improvement for 10 epochs)")
    print()
    
    history = model.train(
        X_train, y_train,
        epochs=100,
        batch_size=32,
        verbose=1,
        patience=10
    )
    
    print()
    print(f"Training completed!")
    print(f"Epochs trained: {len(history.history['loss'])}")
    print(f"Final loss: {history.history['loss'][-1]:.6f}")
    print()
    # STEP 6: EVALUATE ON TEST DATA
    print("STEP 6: Evaluating Model Performance")
    
    metrics, y_test_actual, y_test_pred = model.evaluate(X_test, y_test)
    
    print("Evaluation Results:")
    print()
    print(f"RMSE (Root Mean Squared Error): ${metrics['RMSE']:.2f}")
    print(f"Average prediction error is ${metrics['RMSE']:.2f}")
    print()
    print(f"MAE (Mean Absolute Error): ${metrics['MAE']:.2f}")
    print(f"On average, predictions are off by ${metrics['MAE']:.2f}")
    print()
    print(f"R² Score: {metrics['R2']:.4f}")
    print(f"Model explains {metrics['R2']*100:.2f}% of price variance")
    print()
    print(f"MAPE (Mean Absolute % Error): {metrics['MAPE']:.2f}%")
    print(f"Predictions are off by {metrics['MAPE']:.2f}% on average")
    print()
    
    # STEP 7: PREDICT FUTURE PRICES
    print(f"STEP 7: Predicting Next {predict_days} Days")
    
    future_df = model.predict_future(df, n_days=predict_days)
    
    print(f"Future predictions:")
    print()
    for idx, row in future_df.iterrows():
        print(f"  {row['date'].strftime('%Y-%m-%d')}: ${row['predicted_price']:.2f}")
    print()
    
    # ========================================
    # STEP 8: VISUALIZE RESULTS
    # ========================================
    print("STEP 8: Creating Visualizations")    
    # Create a comprehensive plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # Plot 1: Training History - Loss
    ax1 = axes[0, 0]
    ax1.plot(history.history['loss'], label='Training Loss', linewidth=2)
    ax1.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax1.set_title('Model Loss During Training', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss (MSE)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Training History - MAE
    ax2 = axes[0, 1]
    ax2.plot(history.history['mae'], label='Training MAE', linewidth=2)
    ax2.plot(history.history['val_mae'], label='Validation MAE', linewidth=2)
    ax2.set_title('Model MAE During Training', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MAE')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Test Predictions
    ax3 = axes[1, 0]
    test_dates = test_data['date'].values
    ax3.plot(test_dates, y_test_actual, label='Actual Price', linewidth=2, alpha=0.7)
    ax3.plot(test_dates, y_test_pred, label='Predicted Price', linewidth=2, alpha=0.7)
    ax3.set_title('Test Set: Actual vs Predicted Prices', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Date')
    ax3.set_ylabel('Price ($)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)
    
    # Plot 4: Future Predictions
    ax4 = axes[1, 1]
    # Show last 30 days of actual data + future predictions
    recent_df = df.tail(30)
    ax4.plot(recent_df['date'], recent_df['close'], 
             label='Historical Price', linewidth=2, marker='o', markersize=4)
    ax4.plot(future_df['date'], future_df['predicted_price'], 
             label='Future Predictions', linewidth=2, marker='s', markersize=6, 
             linestyle='--', color='red')
    ax4.set_title(f'Future Price Predictions ({predict_days} Days)', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Date')
    ax4.set_ylabel('Price ($)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.tick_params(axis='x', rotation=45)
    
    plt.suptitle(f'LSTM Stock Price Prediction - {ticker}', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    # Save plot
    os.makedirs('results', exist_ok=True)
    plot_path = f'results/{ticker}_simple_lstm_results.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Visualization saved to: {plot_path}")
    print()
    
    # STEP 9: SAVE THE MODEL
    print("STEP 9: Saving the Model")
    
    os.makedirs('src/models/saved_models', exist_ok=True)
    model_path = f'src/models/saved_models/{ticker}_simple_lstm.h5'
    model.save_model(model_path)
    print()
    
    # ========================================
    # SUMMARY
    # ========================================
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print()
    print("Results Summary:")
    print(f"  • Model Accuracy (R²): {metrics['R2']:.4f}")
    print(f"  • Average Error: ${metrics['MAE']:.2f}")
    print(f"  • Model saved to: {model_path}")
    print(f"  • Plots saved to: {plot_path}")
    print()
    print(f"Future Predictions ({predict_days} days):")
    for idx, row in future_df.iterrows():
        print(f"  • {row['date'].strftime('%Y-%m-%d')}: ${row['predicted_price']:.2f}")
    print()
    
    return model, metrics, future_df


if __name__ == "__main__":
    print()
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 20 + "SIMPLE LSTM STOCK PREDICTION" + " " * 30 + "║")
    print("╚" + "=" * 78 + "╝")
    print()
    
    # You can change these parameters:
    TICKER = 'AAPL'        # Stock to predict (AAPL, GOOGL, or MSFT)
    PREDICT_DAYS = 7       # Number of days to predict into future
    
    # Run the training and prediction
    model, metrics, future_predictions = train_and_predict_simple(
        ticker=TICKER,
        predict_days=PREDICT_DAYS
    )
    
    print("\nAll done! Check the 'results' folder for visualizations.")
