pip install tensorflow==2.19.0

import tensorflow as tf

print(tf.__version__)
print(tf.config.list_physical_devices())

from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical

# Load dataset correctly
(X_train, y_train), (X_test, y_test) = cifar10.load_data()

# Check shape
print(X_train.shape)
print(y_train.shape)


#NOrmalize (0 - 255) - 0 to 1
X_train = X_train.astype('float32') / 255
X_test= X_test.astype('float32') / 255

#one hot encoding
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)
print(y_train.shape)
print(y_test.shape)

#3.2 Outlier Treatment

# Not required here because:

#Image datasets like CIFAR-10 don’t have traditional numeric outliers
#Instead, we handle variation using:
#Data augmentation (covered below)

##We will use:

#Dropout
#Data Augmentation
from tensorflow.keras.preprocessing.image import ImageDataGenerator
#importing a tool that creates new image variations auomatically
datagen = ImageDataGenerator(rotation_range = 15, width_shift_range = 0.1, 
                             height_shift_range = 0.1, horizontal_flip = True)

#rotation_range=15
#Rotates image up to ±15°
#width_shift_range=0.1
#Moves image left/right (10%)
#height_shift_range=0.1
#Moves image up/down (10%)

datagen.fit(X_train)

#CNN model
from tensorflow.keras import layers, models
model =models.Sequential()
#Sequential model means:
#Layers are stacked one after another
#Output of one layer → input to next layer
# Think of it like a pipeline:
#Input → Layer1 → Layer2 → Layer3 → Output
model.add(layers.Input(shape=(32, 32, 3)))
#block1
model.add(layers.Conv2D(32, (3, 3), activation = 'relu', input_shape= (32, 32, 3)))
model.add(layers.MaxPooling2D(2, 2))
#Conv2D → Applies convolution (feature detection)
#32 → number of filters (32 feature detectors)
#(3,3) → filter size (small window scanning image)
#input_shape=(32,32,3) → CIFAR-10 image size

#ReLU = max(0, x)
# Removes negative values
# Adds non-linearity

#Reduces size:
#From 32×32 → 16×16
#👉 Keeps only important features
# Reduces computation
# Prevents overfitting

#block2
model.add(layers.Conv2D(64, (3, 3), activation = 'relu'))
model.add(layers.MaxPooling2D((2, 2)))

#block3
model.add(layers.Conv2D(128, (3, 3), activation = 'relu'))
#Even deeper understanding:
#128 filters
#Learns:
#object parts
#complex patterns
#✔ Example:
#wheels of a car
#face of a cat

#flatten
model.add(layers.Flatten()) #Convert image features → neural network input
#Converts 3D → 1D
#Example:
#8×8×128 → 8192 neurons
#👉 Why?
#✔ Dense layers only accept 1D input

#Fully Connected Layer
#This is like a brain decision layer
#Takes all features
#Combines them
#Learns patterns
#128 neurons → learning relationships

#dense+dropout
model.add(layers.Dense(128, activation = 'relu'))
model.add(layers.Dropout(0.5))
#Drops 50% neurons randomly during training
# Prevents overfitting
# Forces model to learn robust features

#output
model.add(layers.Dense(10, activation='softmax'))

#Softmax Converts output into probabilities:
#Example:
#[0.1, 0.05, 0.7, ...]
# Highest value = predicted class
model.summary()

#The compile function defines the learning
# process of the model, where the optimizer (Adam) updates
# weights efficiently, the loss function (categorical crossentropy)
# measures prediction error for multi-class classification, and accuracy
# is used as a performance metric

model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', 
              metrics = ['accuracy'])
#Step 1 → Calculate error -ADAM does this internally
#Step 2 → Compute gradients
#Step 3 → Update weights

# Training with augmentation
history = model.fit(datagen.flow(X_train, y_train, batch_size=64),
                    epochs=10,
                    validation_data=(X_test, y_test))

# Evaluation
test_loss, test_acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", test_acc)

#This solution helps in:

#Automation
#Automatically classify images (e.g., product images)
#Efficiency
#Reduces manual labeling effort
#Scalability
#Can process thousands of images quickly
# Real-world use cases
#E-commerce product classification
#Surveillance systems
#Medical imaging

# Take 64 images
#2. Apply augmentation
#3. Pass through model
#4. Calculate loss
#5. Update weights
#6. Repeat for all batches → 1 epoch
#7. Validate on test data
#8. Repeat for 10 epochs