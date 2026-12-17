# Task 4: GAN (Generator and Discriminator) trained on real colour images (needs: tensorflow, numpy, pillow, matplotlib)
import os  # works with files and folders
import urllib.request  # downloads a file from the internet
import zipfile  # opens zip files
import numpy as np  # stores images as arrays
from PIL import Image  # loads and resizes pictures
import tensorflow as tf  # deep learning library
from tensorflow.keras import layers, models  # building blocks for networks
import matplotlib.pyplot as plt  # used to show images

if not os.path.isdir("currency"):  # download currency photos if you have no folder of your own
    url = "https://codeload.github.com/Jaydeep-Chaudhary/Indian-currency-notes_dataset/zip/refs/heads/master"  # Indian currency samples
    urllib.request.urlretrieve(url, "currency.zip")  # download the zip file (about 38 MB)
    os.makedirs("currency")  # create the folder for the pictures
    with zipfile.ZipFile("currency.zip") as z:  # open the zip file
        for name in z.namelist():  # look at every file inside
            if "/Samples/" in name and name.lower().endswith(".jpg"):  # keep only the currency pictures
                with open(os.path.join("currency", os.path.basename(name)), "wb") as f:  # make a new picture file
                    f.write(z.read(name))  # copy the picture into it
paths = [os.path.join("currency", n) for n in os.listdir("currency") if n.lower().endswith((".jpg", ".jpeg", ".png"))]  # list the pictures
x_train = np.array([np.array(Image.open(p).convert("RGB").resize((32, 32))) for p in paths])  # load them small to save memory
x_train = (x_train.astype("float32") - 127.5) / 127.5  # scale pixels to range -1 to 1
batch = min(16, len(x_train))  # batch size, smaller if you have few pictures
data = tf.data.Dataset.from_tensor_slices(x_train).shuffle(len(x_train)).batch(batch, drop_remainder=True)  # shuffled batches
NOISE = 100  # size of the random input vector

generator = models.Sequential([  # Generator: turns noise into a colour image
    layers.Input(shape=(NOISE,)),  # random noise input
    layers.Dense(4 * 4 * 128),  # make enough values for a small feature map
    layers.Reshape((4, 4, 128)),  # shape them into 4x4 with 128 channels
    layers.Conv2DTranspose(64, 4, strides=2, padding="same"),  # enlarge to 8x8
    layers.BatchNormalization(),  # keep training stable
    layers.ReLU(),  # activation
    layers.Conv2DTranspose(32, 4, strides=2, padding="same"),  # enlarge to 16x16
    layers.BatchNormalization(),  # keep training stable
    layers.ReLU(),  # activation
    layers.Conv2DTranspose(3, 4, strides=2, padding="same", activation="tanh"),  # 32x32 image with 3 colours
])  # end of Generator

discriminator = models.Sequential([  # Discriminator: decides real or fake
    layers.Input(shape=(32, 32, 3)),  # colour image input
    layers.Conv2D(32, 4, strides=2, padding="same"),  # find simple features, 16x16
    layers.LeakyReLU(0.2),  # activation
    layers.Conv2D(64, 4, strides=2, padding="same"),  # find shapes, 8x8
    layers.LeakyReLU(0.2),  # activation
    layers.Conv2D(128, 4, strides=2, padding="same"),  # find larger patterns, 4x4
    layers.LeakyReLU(0.2),  # activation
    layers.Flatten(),  # turn the feature maps into one long vector
    layers.Dropout(0.3),  # reduce overfitting
    layers.Dense(1),  # one score: high means real
])  # end of Discriminator

bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)  # loss for real/fake decisions
g_opt = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)  # optimizer for the Generator
d_opt = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)  # optimizer for the Discriminator


@tf.function  # compile the step so it runs faster
def train_step(real):  # one training step on one batch
    noise = tf.random.normal((batch, NOISE))  # random noise for the Generator
    with tf.GradientTape() as g_tape, tf.GradientTape() as d_tape:  # record operations for gradients
        fake = generator(noise, training=True)  # create fake images
        real_out = discriminator(real, training=True)  # score the real images
        fake_out = discriminator(fake, training=True)  # score the fake images
        d_loss = bce(tf.ones_like(real_out), real_out) + bce(tf.zeros_like(fake_out), fake_out)  # real=1, fake=0
        g_loss = bce(tf.ones_like(fake_out), fake_out)  # Generator wants fakes to be judged real
    g_grads = g_tape.gradient(g_loss, generator.trainable_variables)  # gradients of the Generator
    d_grads = d_tape.gradient(d_loss, discriminator.trainable_variables)  # gradients of the Discriminator
    g_opt.apply_gradients(zip(g_grads, generator.trainable_variables))  # update the Generator
    d_opt.apply_gradients(zip(d_grads, discriminator.trainable_variables))  # update the Discriminator
    return d_loss, g_loss  # report both losses


for epoch in range(1, 21):  # train for only 20 epochs
    for real in data:  # go through every batch
        d_loss, g_loss = train_step(real)  # train both networks
    print(f"Epoch {epoch}: D loss = {d_loss:.3f}, G loss = {g_loss:.3f}")  # show progress

generator.save("real_generator.keras")  # save the trained Generator for Task 5
plt.imshow((x_train[0] + 1) / 2)  # show one real training picture
plt.title("Real training image")  # label it
plt.show()  # display it
