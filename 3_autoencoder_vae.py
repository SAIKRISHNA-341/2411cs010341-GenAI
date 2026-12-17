# Task 3: Image reconstruction with an Autoencoder and a VAE (needs: tensorflow, matplotlib)
import tensorflow as tf  # deep learning library
from tensorflow.keras import layers, models  # building blocks for networks
import matplotlib.pyplot as plt  # used to show images

(x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()  # load handwritten digit images
x_train = x_train.astype("float32").reshape(-1, 784) / 255.0  # flatten to 784 values in range 0 to 1
x_test = x_test.astype("float32").reshape(-1, 784) / 255.0  # do the same for test images
LATENT = 32  # size of the compressed code

# ---------- Autoencoder ----------
autoencoder = models.Sequential([  # layers applied one after another
    layers.Input(shape=(784,)),  # one flattened image
    layers.Dense(256, activation="relu"),  # encoder hidden layer
    layers.Dense(LATENT, activation="relu"),  # bottleneck: compressed code
    layers.Dense(256, activation="relu"),  # decoder hidden layer
    layers.Dense(784, activation="sigmoid"),  # rebuild all 784 pixels
])  # end of the model
autoencoder.compile(optimizer="adam", loss="binary_crossentropy")  # choose optimizer and loss
autoencoder.fit(x_train, x_train, epochs=10, batch_size=128, validation_data=(x_test, x_test))  # target = input


# ---------- Variational Autoencoder ----------
class VAE(tf.keras.Model):  # custom model class for the VAE
    def __init__(self):  # create the layers
        super().__init__()  # initialise the parent class
        self.hidden = layers.Dense(256, activation="relu")  # encoder hidden layer
        self.mu = layers.Dense(LATENT)  # mean of the latent distribution
        self.log_var = layers.Dense(LATENT)  # log variance of the latent distribution
        self.decoder = models.Sequential([layers.Dense(256, activation="relu"), layers.Dense(784, activation="sigmoid")])  # decoder

    def call(self, x):  # forward pass
        h = self.hidden(x)  # extract features
        mu, log_var = self.mu(h), self.log_var(h)  # predict mean and log variance
        eps = tf.random.normal(tf.shape(mu))  # random noise
        z = mu + tf.exp(0.5 * log_var) * eps  # reparameterization trick: sample a code
        kl = -0.5 * tf.reduce_mean(tf.reduce_sum(1 + log_var - mu**2 - tf.exp(log_var), axis=1))  # KL divergence
        self.add_loss(kl / 784)  # add KL loss, scaled to match the per-pixel loss
        return self.decoder(z)  # rebuild the image from the code


vae = VAE()  # create the VAE
vae.compile(optimizer="adam", loss="binary_crossentropy")  # reconstruction loss (KL is added inside)
vae.fit(x_train, x_train, epochs=10, batch_size=128)  # train the VAE

# ---------- Compare the results ----------
test = x_test[:8]  # take 8 unseen images
results = [test, autoencoder.predict(test), vae.predict(test)]  # originals and both reconstructions
names = ["Original", "Autoencoder", "VAE"]  # row names
fig, axes = plt.subplots(3, 8, figsize=(12, 5))  # grid of 3 rows and 8 columns
for r in range(3):  # loop over rows
    for i in range(8):  # loop over columns
        axes[r, i].imshow(results[r][i].reshape(28, 28), cmap="gray")  # draw the image
        axes[r, i].axis("off")  # hide the axes
    axes[r, 0].set_title(names[r])  # label the row
plt.savefig("reconstruction.png")  # save the figure
plt.show()  # show the figure
