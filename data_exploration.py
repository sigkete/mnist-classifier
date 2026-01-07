from tensorflow.keras.datasets import mnist

# Load MNIST dataset
(train_images, train_labels), (test_images, test_labels) = mnist.load_data()

# Print basic info
print("Training set shape:", train_images.shape)
print("Test set shape:", test_images.shape)
print("First 5 labels:", train_labels[:5])
