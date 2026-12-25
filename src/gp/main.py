from typing import cast

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
from numpyro.optim import Adam
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import train_test_split

# pyrefly: ignore[missing-module-attribute]
from gp import ResGP, tanimoto_matrix

jax.config.update("jax_enable_x64", True)

MAX_DATASET_ROWS = 1000
RANDOM_SEED = 42


def fingerprint(smiles):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    prints = [gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles]  # binary bits
    return jnp.asarray(np.stack(prints).astype(np.float64))

def main():
    url = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv"
    df = pd.read_csv(url)
    df = df.sample(
        n=min(MAX_DATASET_ROWS, len(df)),
        random_state=RANDOM_SEED,
    ).reset_index(drop=True)
    print(df)
    smiles = df['smiles'].values
    targets = jnp.asarray(df['exp'].to_numpy(), dtype=jnp.float64)
    fprints = fingerprint(smiles)

    tanimoto_precompute = tanimoto_matrix(fprints)
    print(tanimoto_precompute.dtype, tanimoto_precompute.min(), tanimoto_precompute.max())
    print(jnp.isnan(tanimoto_precompute).any(), jnp.isnan(targets).any(), jnp.isinf(tanimoto_precompute).any())

    train_indices, test_indices = train_test_split(
        np.arange(len(df)),
        test_size=0.2,
        random_state=RANDOM_SEED,
    )
    train_indices = jnp.asarray(train_indices)
    test_indices = jnp.asarray(test_indices)
    train_kernel = tanimoto_precompute[train_indices[:, None], train_indices[None, :]]
    test_train_kernel = tanimoto_precompute[test_indices[:, None], train_indices[None, :]]
    train_targets = targets[train_indices]
    test_targets = targets[test_indices]

    prngkey = jax.random.key(42)

    guide = AutoNormal(ResGP)
    svi = SVI(
        model=ResGP,
        guide=guide,
        optim=Adam(step_size=0.005),
        loss=Trace_ELBO()
    )

    res = svi.run(
        prngkey,
        3000,
        train_kernel,
        train_targets
    )

    params = cast(dict[str, jax.Array], guide.median(res.params))
    train_cov = (
        params['sigma'] ** 2 * train_kernel
        + (params['sigma_n'] ** 2 + 1e-6) * jnp.eye(len(train_indices))
    )
    test_train_cov = params['sigma'] ** 2 * test_train_kernel
    predictions = test_train_cov @ jnp.linalg.solve(train_cov, train_targets)

    actual = np.asarray(test_targets)
    predicted = np.asarray(predictions)
    plot_min = min(actual.min(), predicted.min())
    plot_max = max(actual.max(), predicted.max())
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(actual, predicted, alpha=0.7)
    ax.plot([plot_min, plot_max], [plot_min, plot_max], "--", color="black", label="Ideal fit")
    ax.set(
        xlabel="Measured lipophilicity",
        ylabel="Predicted lipophilicity",
        title="Held-out GP predictions",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig("figs/gp_predictions.png", dpi=150)
    plt.close(fig)

    elbo = -pd.Series(jax.device_get(res.losses))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(elbo, alpha=0.3, label="ELBO")
    ax.plot(elbo.rolling(20, min_periods=1).mean(), label="20-step mean")
    ax.set(xlabel="SVI step", ylabel="ELBO", title="Training ELBO")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figs/elbo.png", dpi=150)


if __name__ == '__main__':
    main()