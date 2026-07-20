import io
import json
import zipfile
import tempfile
import os
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

class_labels = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR"
}

recommendations = {
    0: "No signs of diabetic retinopathy detected in this image. Continue regular annual eye exams and maintain healthy blood sugar control.",
    1: "Early (mild) signs of diabetic retinopathy detected. This typically doesn't need immediate treatment, but a follow-up eye exam is recommended, along with good blood sugar management.",
    2: "Moderate diabetic retinopathy detected. Please schedule a consultation with an ophthalmologist for a full evaluation and closer monitoring.",
    3: "Severe diabetic retinopathy detected. Prompt evaluation by an ophthalmologist is strongly recommended — please don't delay scheduling an appointment.",
    4: "Advanced (proliferative) diabetic retinopathy detected. Urgent referral to an ophthalmologist or retina specialist is strongly recommended."
}


def load_model(model_path):
    # 1. Open the .keras zip archive in memory
    with zipfile.ZipFile(model_path, 'r') as z:
        config_bytes = z.read('config.json')
        
    # 2. Parse the configuration JSON text
    config_text = config_bytes.decode('utf-8')
    config_data = json.loads(config_text)
    
    # 3. Safely remove the incompatible keys by parsing the JSON tree
    def remove_quantization_config(d):
        if isinstance(d, dict):
            d.pop('quantization_config', None)
            for k, v in d.items():
                remove_quantization_config(v)
        elif isinstance(d, list):
            for item in d:
                remove_quantization_config(item)
                
    remove_quantization_config(config_data)
    config_text = json.dumps(config_data)
    
    # 4. Write the patched configuration into a temporary zip file
    fd, temp_path = tempfile.mkstemp(suffix='.keras')
    os.close(fd)
    
    try:
        with zipfile.ZipFile(model_path, 'r') as old_zip:
            with zipfile.ZipFile(temp_path, 'w', zipfile.ZIP_DEFLATED) as new_zip:
                for item in old_zip.infolist():
                    if item.filename == 'config.json':
                        new_zip.writestr('config.json', config_text.encode('utf-8'))
                    else:
                        new_zip.writestr(item, old_zip.read(item.filename))
                        
        # 5. Load the perfectly cleaned model structure from the temporary file
        model = tf.keras.models.load_model(temp_path)
    finally:
        # Clean up the temporary file
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
    return model


def make_gradcam_heatmap(img_array, model, last_conv_layer_name="top_conv"):
    base_model = model.layers[0]
    gap = model.layers[1]
    dense1 = model.layers[2]
    dropout = model.layers[3]
    dense2 = model.layers[4]

    grad_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=[base_model.get_layer(last_conv_layer_name).output, base_model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, base_output = grad_model(img_array)
        x = gap(base_output)
        x = dense1(x)
        x = dropout(x, training=False)
        predictions = dense2(x)
        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy(), int(pred_index)


def predict_with_gradcam(img_path, model):
    img = Image.open(img_path).resize((256, 256)).convert('RGB')
    img_array = np.array(img)
    img_input = preprocess_input(img_array.copy())
    img_input = np.expand_dims(img_input, axis=0)

    heatmap, predicted_class = make_gradcam_heatmap(img_input, model)

    heatmap_resized = cv2.resize(heatmap, (256, 256))
    heatmap_resized = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    superimposed_img = heatmap_colored * 0.4 + img_array * 0.6
    superimposed_img = np.uint8(superimposed_img)

    return {
        "predicted_class": predicted_class,
        "predicted_label": class_labels[predicted_class],
        "recommendation": recommendations[predicted_class],
        "overlay_image": superimposed_img
    }