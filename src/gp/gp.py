import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist


def tanimoto_kernel(a, b):
    """Tanimoto drug kernel function, pure functional for jit compilation"""
    num = jnp.sum(a*b)
    den = jnp.sum(a) + jnp.sum(b) - jnp.sum(a*b)
    return num / den

def tanimoto_matrix(A):
    G = A @ A.T                    # shared bits for every pair of drugs
    s = A.sum(axis=1)              # bits set per drug
    return G / (s[:, None] + s[None, :] - G)

def tanimoto_matrix_vmap(A):
    one_vs_all = jax.vmap(tanimoto_kernel, in_axes=(None, 0))
    return jax.vmap(one_vs_all, in_axes=(0, None))(A, A)

def rbf_kernel(xi, xj, l):
    """RBF Kernel function, pure functional for jit compilation"""
    diff = xi - xj
    sqdist = jnp.dot(diff, diff)
    full_term = jnp.exp(-sqdist / ( 2.0 * l**2))
    return full_term

def rbf_matrix(X, l):
    one_vs_all = jax.vmap(rbf_kernel, in_axes=(None, 0, None))
    return jax.vmap(one_vs_all, in_axes=(0, None, None))(X, X, l)

def ResGP(X, k2, cell_idx, drug_idx, y: jax.Array | None = None):

    N = cell_idx.shape[0]

    lengthscale = numpyro.sample('lengthscale', dist.LogNormal(0.0, 2.0))
    sigma = numpyro.sample('sigma', dist.HalfNormal(1.0)) 
    sigman = numpyro.sample('sigman', dist.HalfNormal(0.5))

    k1 = rbf_matrix(X, lengthscale)
    K_y = sigma**2 * k1[cell_idx[:, None], cell_idx[None, :]] * k2[drug_idx[:, None], drug_idx[None, :]] + (sigman**2 + 1e-6) * jnp.eye(N)

    # pyrefly: ignore[unused-variable]
    obs = numpyro.sample('obs', dist.MultivariateNormal(jnp.zeros(N), covariance_matrix=K_y), obs=y)


if __name__ == "__main__":
    
    # small scale testing code to make sure my kernels work
    # I know these tests are not comprehensive lol

    test_vals_rbf = jnp.array([1, 4, 5, 12, 432])
    for i in test_vals_rbf:
        assert rbf_kernel(i, i, 2) == 1.0

    test_vals_a_drug = jnp.array([0, 1, 1, 1])
    test_vals_b_drug = jnp.array([1, 0, 0, 0])

    assert tanimoto_kernel(test_vals_a_drug, test_vals_a_drug) == 1.0
    assert tanimoto_kernel(test_vals_a_drug, test_vals_b_drug) == 0.0