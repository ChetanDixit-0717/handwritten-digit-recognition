import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "digit_classifier.keras"

model = tf.keras.models.load_model(MODEL_PATH)

def preprocess_image(image_path):
    """Preprocess a handwritten digit image into MNIST format."""

    # Open image and convert to grayscale
    image = Image.open(image_path).convert("L")

    # Invert: dark digit on white background -> white on black
    image = ImageOps.invert(image)

    # Resize directly to MNIST dimensions
    image = image.resize((28, 28))

    # Normalize pixel values
    image_array = np.array(image).astype("float32") / 255.0

    # Add batch and channel dimensions
    image_array = image_array.reshape(1, 28, 28, 1)

    return image_array

def predict_digit(image_path):
    """Predict the handwritten digit and return class probabilities."""

    processed_image = preprocess_image(image_path)

    predictions = model.predict(processed_image, verbose=0)[0]

    predicted_digit = int(np.argmax(predictions))
    confidence = float(predictions[predicted_digit]) * 100

    # Probability distribution for all 10 digits
    probabilities = {
        digit: float(probability) * 100
        for digit, probability in enumerate(predictions)
    }

    return predicted_digit, confidence, probabilities