"""Linear probe: can physical variables be read linearly from the latent space?

    1. PCA of the latent vectors, fitted on the training set.
    2. One linear regression per physical variable, from the first components, also fitted on the
       training set.
    3. R² on the test set: 1 = perfect prediction, 0 = no better than predicting the mean.

A low R² means that the variable cannot be read linearly from these components. It does not mean
that the information is missing from the full latent vector.

Run this file for an example with synthetic data (not the results of the README):

    python code/linear_probe.py
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


def to_real(z):
    """Complex latent vectors (patches, d) as real ones (patches, 2d): [Re z, Im z]."""
    return np.concatenate([z.real, z.imag], axis=1).astype(np.float64)


def principal_components(z_train, z_test, num_components=10):
    """First components of the train and test latent vectors. The PCA only sees train."""
    # covariance_eigh gives the same components as a full SVD and is much faster here
    pca = PCA(n_components=num_components, svd_solver='covariance_eigh').fit(to_real(z_train))
    return pca.transform(to_real(z_train)), pca.transform(to_real(z_test))


def linear_probe(z_train, z_test, physics_train, physics_test, num_components=10):
    """Test R² of each physical variable (one per column of physics_*)."""
    pcs_train, pcs_test = principal_components(z_train, z_test, num_components)
    probe = LinearRegression().fit(pcs_train, physics_train)
    return r2_score(physics_test, probe.predict(pcs_test), multioutput='raw_values')


def main():
    rng = np.random.default_rng(0)
    num_train, num_patches = 3000, 4000

    # Latent vectors built from 5 hidden factors, plus noise
    factors = rng.normal(size=(num_patches, 5))
    mixing = rng.normal(size=(5, 64)) + 1j * rng.normal(size=(5, 64))
    noise = rng.normal(size=(num_patches, 64)) + 1j * rng.normal(size=(num_patches, 64))
    z = factors @ mixing + 0.1 * noise

    variables = {'linear in the latent space': factors[:, 0] + 0.5 * factors[:, 1],
                 'nonlinear': factors[:, 0] ** 2,
                 'unrelated': rng.normal(size=num_patches)}
    physics = np.column_stack(list(variables.values()))

    r2 = linear_probe(z[:num_train], z[num_train:], physics[:num_train], physics[num_train:])
    for name, value in zip(variables, r2):
        print(f'{name}: test R² = {value:.2f}')


if __name__ == '__main__':
    main()
