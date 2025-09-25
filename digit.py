# Importing necessary libraries
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import pandas as pd

# Step 1: Load the MNIST dataset
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

# Step 2: Preprocess the data
# Normalize the images to the range [0, 1]
train_images = train_images / 255.0
test_images = test_images / 255.0

# Reshape images to match the input of the CNN (28x28x1)
train_images = train_images.reshape((train_images.shape[0], 28, 28, 1))
test_images = test_images.reshape((test_images.shape[0], 28, 28, 1))

# Print the shape of the data to verify
print("Training data shape:", train_images.shape)
print("Test data shape:", test_images.shape)

# Step 3: Build the CNN model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')  # 10 outputs for the digits 0-9
])

# Display model summary
model.summary()

# Step 4: Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Step 5: Train the model
history = model.fit(train_images, train_labels, epochs=5, validation_data=(test_images, test_labels))

# Step 6: Evaluate the model
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print('\nTest accuracy:', test_acc)

# Step 7: Make predictions on the test data
predictions = model.predict(test_images)

# Display the first prediction
print(f"Predicted digit for the first image: {predictions[0].argmax()}")

# Step 8: Visualize predictions
def plot_image(i, predictions, test_labels, test_images):
    plt.imshow(test_images[i].reshape(28, 28), cmap='gray')
    plt.title(f"Prediction: {predictions[i].argmax()} | True label: {test_labels[i]}")
    plt.show()

# Plot the first 5 test images with predictions
for i in range(5):
    plot_image(i, predictions, test_labels, test_images)

# Step 9: Save the model (optional)
model.save('digit_recognizer.h5')

Step 10: Kaggle Submission - prepare submission dataframe
Assuming the Kaggle test set is loaded (replace this with the correct path for the Kaggle test data)
test_images_kaggle = load_your_kaggle_test_data()  # You need to load the test images from Kaggle.

Make predictions on the Kaggle test set (replace this with actual Kaggle test set)
kaggle_predictions = model.predict(test_images_kaggle)

Generate the submission file for Kaggle competition
submission = pd.DataFrame({
    'ImageId': range(1, len(kaggle_predictions) + 1),
    'Label': kaggle_predictions.argmax(axis=1)
})

Save the submission CSV file
submission.to_csv('submission.csv', index=False)
