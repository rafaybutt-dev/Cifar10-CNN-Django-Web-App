import os
from django.conf import settings
from django.shortcuts import render
from keras.models import load_model
import numpy as np
from PIL import Image
import base64

MODEL_PATH = os.path.join(settings.BASE_DIR, 'app', 'ml_models', 'Cifar_10_CNN.keras')
model = load_model(MODEL_PATH)

class_names = [
    "airplane", "automobile", "bird", "cat",
    "deer", "dog", "frog", "horse", "ship", "truck"
]

def prepare_image(img_file):
    img = Image.open(img_file).convert("RGB")  
    img = img.resize((32,32))                  
    
    img_array = np.array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    return img_array

def predict(request):
    if request.method == 'POST' and request.FILES.get('image'):
        img_file = request.FILES['image']
        
        img_array = prepare_image(img_file)
        prediction = model.predict(img_array)
        predicted_class = class_names[np.argmax(prediction)]

        img_file.seek(0)

        image_data = base64.b64encode(img_file.read()).decode('utf-8')

        return render(request, 'result.html', {
            'predicted_class': predicted_class,
            'image_base64': image_data
        })

    return render(request, 'upload.html')