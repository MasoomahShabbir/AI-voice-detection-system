import tensorflow as tf
import keras
from keras import layers, models


# Ek simple CNN architecture banana
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy')

# Isay bina training ke save kar lena taake dashboard chal sakay
model.save('voice_cnn.h5')
print("✅ voice_cnn.h5 file successfully ban gayi hai!")