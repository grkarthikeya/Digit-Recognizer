import pandas as pd
import numpy as np
import tensorflow as tf

# Assuming you have a trained model from the previous steps

# Step 1: Simulate Kaggle's sample_submission.csv
# This is just a sample structure showing how Kaggle expects the submission to look
sample_submission = pd.DataFrame({
    'ImageId': np.arange(1, 10001),  # ImageId from 1 to 10000 (this depends on the Kaggle test size)
    'Label': [0] * 10000  # Dummy labels (0s just as placeholders)
})

# Save the sample submission file
sample_submission.to_csv('sample_submission.csv', index=False)

# Step 2: Generate predictions on the test dataset (or simulated test data)
# If you're using the MNIST dataset, make predictions using the test set
test_images = tf.keras.datasets.mnist.load_data()[1][0]  # Just the test images

# Preprocess the test data (same way as train data)
test_images = test_images / 255.0
test_images = test_images.reshape((test_images.shape[0], 28, 28, 1))

# Make predictions using the trained model (assuming `model` is already trained)
predictions = model.predict(test_images)

# Step 3: Create predictions.csv with the results (assuming 10000 test images)
predictions_df = pd.DataFrame({
    'ImageId': np.arange(1, len(predictions) + 1),  # ImageId from 1 to N
    'Label': predictions.argmax(axis=1)  # Predicted labels (the class with the highest probability)
})

# Save the predictions to predictions.csv
predictions_df.to_csv('predictions.csv', index=False)

# Step 4: Create predictions_2.csv (For demonstration, we'll add a slight modification)
# Let's say in predictions_2, we shuffle the predictions as an example of creating a "different" set
predictions_2_df = predictions_df.copy()
predictions_2_df['Label'] = predictions_2_df['Label'].sample(frac=1).reset_index(drop=True)

# Save the predictions to predictions_2.csv
predictions_2_df.to_csv('predictions_2.csv', index=False)

print("Files generated: sample_submission.csv, predictions.csv, predictions_2.csv")
