"""Canonical correlation analysis (CCA): do two models learn a similar latent space?

CCA looks for a linear combination of the components of one model and another one of the second
model that are as correlated as possible, patch by patch. It then repeats the search with
directions that are uncorrelated with the previous ones.

    1 in every direction = each latent space is a linear transformation of the other one.

The directions are fitted on the training set and the correlations are measured on the test set,
because CCA always finds some correlation in the data it is fitted on.

Control: the same analysis after shifting the patches of the second model within each scene. The
patches no longer match, so only the correlation due to sharing the scene is left.

Run this file for an example with synthetic data (not the results of the README):

    python code/cca.py
"""
import numpy as np

from linear_probe import principal_components


def canonical_directions(a, b):
    """Matrices that map a and b to their pairs of most correlated directions.

    a and b: (patches, components), centered.
    """
    q_a, r_a = np.linalg.qr(a)
    q_b, r_b = np.linalg.qr(b)
    u, _, vt = np.linalg.svd(q_a.T @ q_b)
    num_directions = min(a.shape[1], b.shape[1])
    directions_a = np.linalg.solve(r_a, u[:, :num_directions])
    directions_b = np.linalg.solve(r_b, vt.T[:, :num_directions])
    return directions_a, directions_b


def canonical_correlations(a_train, b_train, a_test, b_test):
    """Test correlation along each pair of directions fitted on the training set."""
    directions_a, directions_b = canonical_directions(a_train, b_train)
    projected_a, projected_b = a_test @ directions_a, b_test @ directions_b
    return np.array([np.corrcoef(projected_a[:, i], projected_b[:, i])[0, 1]
                     for i in range(projected_a.shape[1])])


def shift_within_scenes(components, scenes, rng):
    """Circular shift of the patches of each scene, by a quarter to three quarters of it."""
    shifted = components.copy()
    for scene in np.unique(scenes):
        rows = np.flatnonzero(scenes == scene)
        step = rng.integers(len(rows) // 4, 3 * len(rows) // 4)
        shifted[rows] = components[np.roll(rows, step)]
    return shifted


def control_correlations(a_train, b_train, a_test, b_test, scenes_train, scenes_test, rng,
                         repetitions=10):
    """Mean canonical correlations with mismatched patches."""
    correlations = []
    for _ in range(repetitions):
        correlations.append(canonical_correlations(
            a_train, shift_within_scenes(b_train, scenes_train, rng),
            a_test, shift_within_scenes(b_test, scenes_test, rng)))
    return np.mean(correlations, axis=0)


def main():
    rng = np.random.default_rng(0)
    num_train, num_patches = 3000, 4000
    scenes = np.repeat(np.arange(8), num_patches // 8)      # train: scenes 0-5, test: 6 and 7

    # Two "models" with 10 factors each: 6 are shared and 4 are their own
    shared = rng.normal(size=(num_patches, 6))
    components = []
    for _ in range(2):
        factors = np.column_stack([shared, rng.normal(size=(num_patches, 4))])
        mixing = rng.normal(size=(10, 64)) + 1j * rng.normal(size=(10, 64))
        z = factors @ mixing
        components.append(principal_components(z[:num_train], z[num_train:]))
    (a_train, a_test), (b_train, b_test) = components

    correlations = canonical_correlations(a_train, b_train, a_test, b_test)
    control = control_correlations(a_train, b_train, a_test, b_test,
                                   scenes[:num_train], scenes[num_train:], rng)
    print('direction  correlation  control')
    for i, (correlation, control_value) in enumerate(zip(correlations, control), start=1):
        print(f'{i:9d}  {correlation:11.2f}  {control_value:7.2f}')


if __name__ == '__main__':
    main()
