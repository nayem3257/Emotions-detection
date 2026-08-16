import os
import tensorflow as tf
import numpy as np

# 1. Define the folder categories (emotions) in alphabetical order
class_names = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised']

# 2. Load the trained model
print("Loading 'emotion_model.keras'...")
model = tf.keras.models.load_model('emotion_model.keras')

# 3. Find an image in the test folder to run a prediction on
# We will look inside the 'test/happy' folder for this test
test_folder_path = os.path.join('test', 'happy')

if os.path.exists(test_folder_path):
    images = os.listdir(test_folder_path)
    if images:
        # Get the path to the first image in the folder
        sample_image_path = os.path.join(test_folder_path, images[0])
        print(f"\nFound test image: {sample_image_path}")
        
        # 4. Load and preprocess the image (grayscale, 48x48 pixels)
        img = tf.keras.utils.load_img(
            sample_image_path, 
            color_mode='grayscale', 
            target_size=(48, 48)
        )
        img_array = tf.keras.utils.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0) # Create batch axis (1, 48, 48, 1)

        # 5. Make a prediction
        predictions = model.predict(img_array)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx]
        
        print(f"\nResult:")
        print(f"Predicted Emotion: '{class_names[predicted_class_idx]}'")
        print(f"Confidence score: {100 * confidence:.2f}%")
    else:
        print("The 'test/happy' folder is empty.")
else:
    print("Could not find 'test/happy' directory. Please check your folder structure.")