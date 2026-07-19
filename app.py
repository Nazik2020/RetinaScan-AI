from flask import Flask, request, render_template
import os
from PIL import Image
import model_utils

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load the model once, when the server starts (not on every request)
model = model_utils.load_model('model/aptos_model.keras')


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_label = None
    prediction_stage = None
    recommendation_text = None
    original_filename = None
    overlay_filename = None

    if request.method == 'POST':
        file = request.files['image']

        if file:
            # Save the uploaded image
            original_filename = 'original.png'
            original_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
            file.save(original_path)

            # Run prediction + Grad-CAM
            result = model_utils.predict_with_gradcam(original_path, model)
            prediction_label = result['predicted_label']
            prediction_stage = result['predicted_class']
            recommendation_text = result['recommendation']

            # Save the overlay image
            overlay_filename = 'overlay.png'
            overlay_path = os.path.join(app.config['UPLOAD_FOLDER'], overlay_filename)
            Image.fromarray(result['overlay_image']).save(overlay_path)

    return render_template(
        'index.html',
        prediction=prediction_label,
        stage=prediction_stage,
        recommendation=recommendation_text,
        original_image=original_filename,
        overlay_image=overlay_filename
    )


if __name__ == '__main__':
    app.run(debug=True)