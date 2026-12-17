# Task 1A: Data augmentation USING predefined functions (needs: numpy, pillow, matplotlib)
import os  # checks whether a file exists
import urllib.request  # downloads a file from the internet
import numpy as np  # numpy stores the image as an array of numbers
import matplotlib.pyplot as plt  # matplotlib displays the images
from PIL import Image, ImageOps, ImageEnhance  # Pillow loads images and has ready-made operations

url = "https://storage.googleapis.com/download.tensorflow.org/example_images/YellowLabradorLooking_new.jpg"  # sample dog photo from TensorFlow
if not os.path.exists("dog.jpg"):  # download only when you have no dog.jpg of your own
    urllib.request.urlretrieve(url, "dog.jpg")  # save the sample photo as dog.jpg
img = Image.open("dog.jpg").convert("RGB").resize((200, 200))  # load the dog image, force 3 colours, resize
arr = np.array(img)  # convert the picture to a (height, width, 3) array
h, w, c = arr.shape  # read height, width and number of channels

# ---------- Way 1: using predefined functions ----------
p_flip = ImageOps.mirror(img)  # flip left to right
p_rotate = img.rotate(30)  # rotate 30 degrees anticlockwise
p_bright = ImageEnhance.Brightness(img).enhance(1.4)  # make the image 40% brighter
p_shift = img.transform(img.size, Image.Transform.AFFINE, (1, 0, -30, 0, 1, -20))  # move 30 px right and 20 px down
p_zoom = img.crop((30, 30, 170, 170)).resize((200, 200))  # cut the centre and enlarge it


titles = ["Original", "Flip", "Rotate", "Bright", "Shift", "Zoom"]  # picture headings
results = [img, p_flip, p_rotate, p_bright, p_shift, p_zoom]  # original and the augmented images
fig, axes = plt.subplots(1, 6, figsize=(15, 3))  # one row with 6 columns
for ax, picture, title in zip(axes, results, titles):  # loop over the six pictures
    ax.imshow(picture)  # draw the picture
    ax.set_title(title)  # label it
    ax.axis("off")  # hide the axis numbers
fig.suptitle("Using predefined functions")  # main title
plt.tight_layout()  # remove overlapping
plt.savefig("augmentation_predefined.png")  # save the figure to a file
plt.show()  # show the figure on screen
