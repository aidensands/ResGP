import jax
import jax.numpy as jnp
import numpyro


def tanimoto_kernel(a, b):
    """Tanimoto drug kernel function"""
    num = jnp.sum(a*b)
    den = jnp.sum(a) + jnp.sum(b) - jnp.sum(a*b)
    return num / den

def rbf_kernel(xi, xj, l):
    """RBF Kernel function"""
    diff = xi - xj
    sqdist = jnp.dot(diff, diff)
    full_term = jnp.exp(-sqdist / ( 2.0 * l**2))
    return full_term

def ResGP(X, y):
    pass    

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