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


def ResGP(tanimoto_matrix, y=None):
    sigma = numpyro.sample('sigma', dist.HalfNormal(2.0))
    sigma_n = numpyro.sample('sigma_n', dist.HalfNormal(2.0))

    cov = sigma ** 2 * tanimoto_matrix + (sigma_n ** 2 + 1e-6) * jnp.eye(tanimoto_matrix.shape[0])
    obs = numpyro.sample('obs', dist.MultivariateNormal(jnp.zeros(tanimoto_matrix.shape[0]), covariance_matrix=cov), obs=y)




if __name__ == "__main__":
    
    # small scale testing code to make sure my kernels work
    # I know these tests are not comprehensive lol

    test_vals_a_drug = jnp.array([0, 1, 1, 1])
    test_vals_b_drug = jnp.array([1, 0, 0, 0])

    assert tanimoto_kernel(test_vals_a_drug, test_vals_a_drug) == 1.0
    assert tanimoto_kernel(test_vals_a_drug, test_vals_b_drug) == 0.0