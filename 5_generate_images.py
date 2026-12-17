# Task 5: Generate synthetic images with the trained GAN (trains it first if needed)
import os  # checks whether a file exists
import runpy  # runs another Python file
import tensorflow as tf  # deep learning library
import matplotlib.pyplot as plt  # used to show images

if not os.path.exists("generator.keras"):  # no trained Generator has been saved yet
    runpy.run_path("4_gan.py")  # train the GAN now (this takes a while)
generator = tf.keras.models.load_model("generator.keras")  # load the trained Generator
noise = tf.random.normal((25, 100))  # 25 random vectors, each of size 100
images = generator(noise, training=False)  # turn the noise into 25 new images
images = (images.numpy().reshape(25, 28, 28) + 1) / 2  # reshape and rescale from -1..1 to 0..1

fig, axes = plt.subplots(5, 5, figsize=(6, 6))  # grid of 5 rows and 5 columns
for ax, image in zip(axes.flat, images):  # pair each grid cell with one image
    ax.imshow(image, cmap="gray")  # draw the synthetic image
    ax.axis("off")  # hide the axes
plt.suptitle("Synthetic images made by the GAN")  # main title
plt.savefig("synthetic_images.png")  # save the figure
plt.show()  # show the figure
