import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from sklearn.datasets import load_digits

    digits = load_digits()

    print(f"{digits.data.shape=}")
    print(f"{digits.target.shape=}")
    return (digits,)


@app.cell
def _(digits):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        10,
        10,
        figsize=(6, 6),
        subplot_kw={"xticks": [], "yticks": []},
        gridspec_kw=dict(hspace=0.1, wspace=0.1),
    )

    for i, ax in enumerate(axes.flat):
        ax.imshow(digits.images[i], cmap="binary", interpolation="gaussian")
        ax.text(
            0.05,
            0.05,
            str(digits.target[i]),
            transform=ax.transAxes,
            color="green",
        )
    return i, plt


@app.cell
def _(digits):
    from sklearn.model_selection import train_test_split

    splits = train_test_split(digits.images, digits.target, random_state=0)
    return (splits,)


@app.cell
def _(splits):
    import jax.numpy as jnp

    images_train, images_test, label_train, label_test = map(
        jnp.asarray, splits
    )
    print(f"{images_train.shape=} {label_train.shape=}")
    print(f"{images_test.shape=}  {label_test.shape=}")
    return images_test, images_train, jnp, label_test, label_train


@app.cell
def _():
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
    return model, nnx


@app.cell
def _(model, nnx):
    import jax
    import optax

    optimizer = nnx.ModelAndOptimizer(model, optax.sgd(learning_rate=0.05))

    def loss_fun(model: nnx.Module, data: jax.Array, labels: jax.Array):
        logits = model(data)
        loss = optax.softmax_cross_entropy_with_integer_labels(
            logits=logits, labels=labels
        ).mean()
        return loss, logits

    @nnx.jit  # JIT-compile the function
    def train_step(
        model: nnx.Module,
        optimizer: nnx.Optimizer,
        data: jax.Array,
        labels: jax.Array,
    ):
        loss_gradient = nnx.grad(loss_fun, has_aux=True)  # gradient transform!
        grads, logits = loss_gradient(model, data, labels)
        optimizer.update(grads)  # inplace update

    return jax, loss_fun, optimizer, train_step


@app.cell
def _(
    images_test,
    images_train,
    label_test,
    label_train,
    loss_fun,
    model,
    optimizer,
    train_step,
):
    for i2 in range(301):  # 300 training epochs
        train_step(model, optimizer, images_train, label_train)
        if i2 % 50 == 0:  # Print metrics.
            loss, _ = loss_fun(model, images_test, label_test)
            print(f"epoch {i2}: loss={loss:.2f}")


@app.cell
def _(images_test, jnp, label_test, model):
    label_pred = model(images_test).argmax(axis=1)
    num_matches = jnp.count_nonzero(label_pred == label_test)
    num_total = len(label_test)
    accuracy = num_matches / num_total
    print(
        f"{num_matches} labels match out of {num_total}:"
        f" accuracy = {num_matches / num_total:%}"
    )
    return (label_pred,)


@app.cell
def _(i, images_test, label_pred, label_test, plt):
    fig8, axes8 = plt.subplots(
        10,
        10,
        figsize=(6, 6),
        subplot_kw={"xticks": [], "yticks": []},
        gridspec_kw=dict(hspace=0.1, wspace=0.1),
    )

    for i8, ax8 in enumerate(axes8.flat):
        ax8.imshow(images_test[i8], cmap="binary", interpolation="gaussian")
        color = "green" if label_pred[i8] == label_test[i] else "red"
        ax8.text(
            0.05,
            0.05,
            str(label_pred[i8]),
            transform=ax8.transAxes,
            color=color,
        )
    fig8


@app.cell
def _(jnp):
    import jax.numpy as jnp9

    def selu(x, alpha=1.67, lam=1.05):
        return lam * jnp.where(x > 0, x, alpha * jnp.exp(x) - alpha)

    x = jnp.arange(5.0)
    print(selu(x))
    return (selu,)


@app.cell
def _(jax, selu):
    selu_jit = jax.jit(selu)
    return (selu_jit,)


@app.cell
def _(jnp, selu, selu_jit):
    x11 = jnp.arange(1e6)
    jnp.allclose(selu(x11), selu_jit(x11))  # results match


@app.cell
def _(jax, jnp, selu):
    x12 = jnp.float32(-1.0)
    jax.grad(selu)(x12)
    return (x12,)


@app.cell
def _(selu, x12):
    eps = 1e-3
    (selu(x12 + eps) - selu(x12)) / eps


@app.cell
def _(jax, jnp):
    def loss14(x14: jax.Array, x140: jax.Array):
        return jnp.sum((x14 - x140) ** 2)

    return


if __name__ == "__main__":
    app.run()
