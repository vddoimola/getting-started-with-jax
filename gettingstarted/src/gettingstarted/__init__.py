from sklearn.datasets import load_digits

digits = load_digits()

print(f"{digits.data.shape=}")
print(f"{digits.target.shape=}")

import matplotlib.pyplot as plt

fig, axes = plt.subplots(
    10,
    10,
    figsize=(6, 6),
    subplot_kw={"xticks": [], "yticks": []},
    gridspec_kw={"hspace": 0.1, "wspace": 0.1},
)

for i, ax in enumerate(axes.flat):
    ax.imshow(digits.images[i], cmap="binary", interpolation="gaussian")
    ax.text(0.05, 0.05, str(digits.target[i]), transform=ax.transAxes, color="green")

from sklearn.model_selection import train_test_split

splits = train_test_split(digits.images, digits.target, random_state=0)


import jax.numpy as jnp

images_train, images_test, label_train, label_test = map(jnp.asarray, splits)
print(f"{images_train.shape=} {label_train.shape=}")
print(f"{images_test.shape=}  {label_test.shape=}")


from flax import nnx


class SimpleNN(nnx.Module):
    def __init__(
        self,
        n_features: int = 64,
        n_hidden: int = 100,
        n_targets: int = 10,
        *,
        rngs: nnx.Rngs,
    ):
        self.n_features = n_features
        self.layer1 = nnx.Linear(n_features, n_hidden, rngs=rngs)
        self.layer2 = nnx.Linear(n_hidden, n_hidden, rngs=rngs)
        self.layer3 = nnx.Linear(n_hidden, n_targets, rngs=rngs)

    def __call__(self, x):
        x = x.reshape(x.shape[0], self.n_features)  # Flatten images.
        x = nnx.selu(self.layer1(x))
        x = nnx.selu(self.layer2(x))
        x = self.layer3(x)
        return x


model = SimpleNN(rngs=nnx.Rngs(0))

nnx.display(model)  # Interactive display if penzai is installed.
