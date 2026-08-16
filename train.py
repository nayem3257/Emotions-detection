import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Define directory paths (since train.py is inside the archive folder)
train_dir = 'train'
test_dir = 'test'

# FER2013 images are 48x48 pixels and grayscale
img_height = 48
img_width = 48
batch_size = 64

# 2. Load the training and testing datasets
print("Loading training data...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    color_mode='grayscale',
    image_size=(img_height, img_width),
    batch_size=batch_size
)

print("Loading validation/test data...")
val_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    color_mode='grayscale',
    image_size=(img_height, img_width),
    batch_size=batch_size
)

# 3. Optimize data loading for performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# 4. Build a Convolutional Neural Network (CNN) model
model = models.Sequential([
    # Rescale pixel values from [0, 255] to [0, 1]
    layers.Rescaling(1./255, input_shape=(img_height, img_width, 1)),
    
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(7, activation='softmax') # 7 folders = 7 emotion categories
])

# 5. Compile the model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Show model architecture in console
model.summary()

# 6. Train the model for 5 epochs (a short run to make sure it works)
epochs = 5
print("Starting training...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs
)

# 7. Save the trained model file
model.save('emotion_model.keras')
print("Training complete! Model saved as 'emotion_model.keras'")