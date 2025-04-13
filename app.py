from flask import Flask, request, jsonify
from flask_cors import CORS
from keras.models import load_model
from PIL import Image
import numpy as np
import io

# 1) Configuration
MODEL_PATH = ('car_classifier.keras3'
              '')  # path to your trained model file
CLASS_NAMES = [
    'suzuki-alto-800',
    'suzuki-swift-2004',
    'suzuki-wagonr-2023',
    'toyota-corolla'
]
TARGET_SIZE = (600, 600)  # match your training/inference size

# 2) Load the model once at startup
model = load_model(MODEL_PATH, compile=False)
print(f"Loaded model from: {MODEL_PATH}")

# 3) Preprocessing helper
def load_and_preprocess_image(stream, target_size=TARGET_SIZE):
    # stream: a file-like object
    img = Image.open(stream).convert('RGB')
    img = img.resize(target_size, resample=Image.BILINEAR)
    img_array = np.array(img, dtype=np.float32) / 255.0
    batch = np.expand_dims(img_array, axis=0)
    return batch

# 4) Flask app setup
def create_app():
    app = Flask(__name__)
    CORS(app)  # allow requests from your MERN front-end

    @app.route('/predict', methods=['POST'])
    def predict():
        # Expecting multipart/form-data with key 'image'
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided.'}), 400
        file = request.files['image']
        try:
            img_batch = load_and_preprocess_image(file.stream)
            preds = model(img_batch, training=False).numpy()[0]
            idx = int(np.argmax(preds))
            label = CLASS_NAMES[idx]
            confidence = float(preds[idx])
            return jsonify({
                'predicted_label': label,
                'confidence': f"{confidence * 100:.2f}%"
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/health', methods=['GET'])
    def health():
        return jsonify({'status': 'ok'})

    return app

# 5) Entry point
if __name__ == '__main__':
    app = create_app()
    # listen on all interfaces on port 5000
    app.run(host='0.0.0.0', port=5000, debug=False)
