# Task 1B: Data augmentation WITHOUT predefined functions (needs: numpy, pillow, matplotlib)
import os  # checks whether a file exists
import urllib.request  # downloads a file from the internet
import numpy as np  # numpy stores the image as an array of numbers
import matplotlib.pyplot as plt  # matplotlib displays the images
from PIL import Image  # Pillow is used only to load the image

url = "https://storage.googleapis.com/download.tensorflow.org/example_images/YellowLabradorLooking_new.jpg"  # sample dog photo from TensorFlow
if not os.path.exists("dog.jpg"):  # download only when you have no dog.jpg of your own
    urllib.request.urlretrieve(url, "dog.jpg")  # save the sample photo as dog.jpg
img = Image.open("dog.jpg").convert("RGB").resize((200, 200))  # load the dog image, force 3 colours, resize
arr = np.array(img)  # convert the picture to a (height, width, 3) array
h, w, c = arr.shape  # read height, width and number of channels

# ---------- Way 2: without predefined functions ----------
def flip(a):  # function to mirror an image
    out = np.zeros_like(a)  # empty black image of the same size
    for y in range(h):  # visit every row
        for x in range(w):  # visit every column
            out[y, x] = a[y, w - 1 - x]  # take the pixel from the opposite side
    return out  # give back the flipped image


def rotate(a, degrees):  # function to rotate around the centre
    out = np.zeros_like(a)  # empty output image
    t = np.radians(degrees)  # convert degrees to radians
    cy, cx = (h - 1) / 2, (w - 1) / 2  # coordinates of the image centre
    for y in range(h):  # visit every output row
        for x in range(w):  # visit every output column
            sx = int(round(np.cos(t) * (x - cx) - np.sin(t) * (y - cy) + cx))  # source column (inverse rotation)
            sy = int(round(np.sin(t) * (x - cx) + np.cos(t) * (y - cy) + cy))  # source row (inverse rotation)
            if 0 <= sx < w and 0 <= sy < h:  # check the source pixel is inside the image
                out[y, x] = a[sy, sx]  # copy that pixel
    return out  # give back the rotated image


def brightness(a, factor):  # function to change brightness
    out = np.zeros_like(a)  # empty output image
    for y in range(h):  # visit every row
        for x in range(w):  # visit every column
            for k in range(c):  # visit red, green and blue
                out[y, x, k] = min(255, int(a[y, x, k] * factor))  # scale the value and cap it at 255
    return out  # give back the brighter image


def shift(a, dx, dy):  # function to translate (move) an image
    out = np.zeros_like(a)  # empty output image
    for y in range(h):  # visit every row
        for x in range(w):  # visit every column
            if 0 <= y - dy < h and 0 <= x - dx < w:  # check the source pixel exists
                out[y, x] = a[y - dy, x - dx]  # copy the pixel from the shifted position
    return out  # give back the moved image


def zoom(a, margin):  # function to zoom into the centre
    out = np.zeros_like(a)  # empty output image
    for y in range(h):  # visit every row
        for x in range(w):  # visit every column
            sy = margin + y * (h - 2 * margin) // h  # matching row inside the central crop
            sx = margin + x * (w - 2 * margin) // w  # matching column inside the central crop
            out[y, x] = a[sy, sx]  # copy the nearest pixel
    return out  # give back the zoomed image


titles = ["Original", "Flip", "Rotate", "Bright", "Shift", "Zoom"]  # picture headings
results = [arr, flip(arr), rotate(arr, 30), brightness(arr, 1.4), shift(arr, 30, 20), zoom(arr, 30)]  # original and the augmented images
fig, axes = plt.subplots(1, 6, figsize=(15, 3))  # one row with 6 columns
for ax, picture, title in zip(axes, results, titles):  # loop over the six pictures
    ax.imshow(picture)  # draw the picture
    ax.set_title(title)  # label it
    ax.axis("off")  # hide the axis numbers
fig.suptitle("Without predefined functions")  # main title
plt.tight_layout()  # remove overlapping
plt.savefig("augmentation_manual.png")  # save the figure to a file
plt.show()  # show the figure on screen
