# Interpreting the latent space of a complex-valued autoencoder for PolSAR images

*This is an ongoing project, part of my thesis, developed in the [Remote Sensing Group](https://tele.iafe.uba.ar/terrestre/) at the Institute of Astronomy and Space Physics (IAFE), Argentina. The results are preliminary.*

PolSAR images are widely used in remote sensing, for example to estimate soil moisture, detect oil spills and map fires in inaccessible areas. However, a single image can take up to 3 GB, and its complex-valued, multichannel data are hard to analyze directly. In our group, we wanted to see whether an autoencoder could learn a compact representation that preserves the physical information in the data.

PolSAR images need both amplitude and phase, since together they describe the scattering mechanisms of the scene. Using [torchcvnn](https://github.com/torchcvnn/torchcvnn), a PyTorch library for complex-valued neural networks (Fix et al., 2025), I implemented a ResNet-style autoencoder based on the architecture of Gabot et al. (2024). It supports complex-valued inputs, weights and activations, so the phase information is kept throughout the network.

![Architecture of the complex-valued residual autoencoder](figures/architecture.png)

*Complex-valued residual autoencoder. Input: simulated PolSAR patch; output: its reconstruction by the trained model. BN: batch normalization; CReLU: ReLU applied separately to the real and imaginary parts.*

For a full scene, this reduces the coherency matrix from about 2.5 GB to 140 MB (18 times smaller, both uncompressed). But compression alone is not enough: the latent representation must also preserve physically meaningful information. This raises a broader question about neural networks: what information do their internal representations encode, how accessible is it, and how does the training objective shape them?

To explore this question in my model, I tested three things: whether the model keeps polarimetric features in its latent space, whether adding physical knowledge helps its reconstructions preserve the scattering mechanisms, and whether models trained separately learn a similar latent space. The physical knowledge enters through the training loss, so I compared three models with the same architecture, each trained with five random seeds:

- **Physics-informed (Wishart):** trained with a Wishart loss, based on the statistics of PolSAR data, for 250 epochs.
- **MSE:** trained with a complex-valued mean squared error, with no physical knowledge in the loss, for 250 epochs.
- **MSE, fine-tuned with physics:** first trained with the MSE for 250 epochs, then fine-tuned with the Wishart loss for 50 epochs.

## Reconstruction

All training images were acquired over agricultural areas of Argentina by SAOCOM, the country's L-band SAR satellite mission, operated by its space agency (CONAE). They contain mainly three classes: soybean, maize and non-agricultural land.

To compare the models, I used three physical variables related to the scattering mechanisms present in the images: entropy (H), alpha angle (α) and anisotropy (A).

![H-alpha plane of the original data and of the reconstructions of the three models](figures/h_alpha_plane.png)

*Entropy (H) and alpha angle (α) of the test pixels: original data and reconstructions. Color: pixels per bin (log scale). Percentages: test pixels that stay in their original zone. Each model is shown with its best training seed out of five, chosen by this percentage. White lines: Cloude–Pottier zones (Z1–Z9).*

Adding physics to the loss preserves the scattering mechanisms better in the H-α plane: about 80% of the test pixels stay in their original zone with both physics-informed models, compared with 59% with the MSE model (means over five training seeds). This does not hold for every aspect of the reconstruction: the MSE model has a lower phase error in the off-diagonal elements of the coherency matrix.

## Latent interpretability

### Can physical variables be read from the latent space?

To test whether the latent space keeps this physical information, I fitted a linear probe from the first 10 principal components of the latent vector to H, α and A.

![Test R² of the linear probes for the three models](figures/linear_probe.png)

*Test R² of the linear probes (1 = perfect prediction, 0 = no better than predicting the mean). Mean and standard deviation over five training seeds.*

Adding physics to the loss makes more of this physical information linearly accessible from the first principal components of the latent space.

### Does the model learn the same latent space every time?

If the latent space changed with every training run, the results from one network would say little about the method. To check this, I compared the latent spaces with canonical correlation analysis (CCA), which finds the directions that are most correlated between two models. I also used it to see how much the loss changes what the model learns. I used the first 10 principal components of each model, fitted the directions on the training set and measured the correlations on the test set.

![Canonical correlations between latent spaces, across seeds and across models](figures/cca.png)

*Test correlation along each canonical direction (1 = same information up to a linear transformation, 0 = unrelated). Left: same model trained with different seeds. Right: different models. Lines: mean over pairs of networks; shaded areas: minimum to maximum. Control: same analysis with mismatched patches.*

All three models learn a similar latent space when retrained with a different seed, and the Wishart model is the most consistent: its correlations stay above 0.9 on average in all 10 directions, while those of the other two models drop in the last ones. Although the fine-tuned model was trained for 250 epochs with the MSE loss and only 50 with the Wishart loss, its final latent space is closer to that of the Wishart model than to that of the MSE model.

### Which components matter for classification?

Can the land cover of each patch be classified using only the first 10 principal components of the latent space? With those of the Wishart model, a k-nearest neighbors classifier that labels each patch as soybean, maize or non-agricultural reaches a test macro F1 of 0.84.

To see which components matter, I measured the mutual information between each of them and known physical variables that can be extracted from the images. Some components, such as PC6, PC8 and PC10, share almost no information with any of them.

I then removed the components one by one, starting with the least informative, and repeated the classification. The macro F1 barely changes: 0.82 with 7 components and 0.81 with only 4.

![Mutual information between components and physical variables, and macro F1 as components are removed](figures/mutual_information_and_f1.png)

*Left: mutual information between each principal component and the span (total backscattered power), H, α and A, for one training seed. Right: test macro F1 as components are removed; mean and standard deviation over five training seeds. The removal order was set on the training set, using the average mutual information with ten polarimetric parameters, including these four.*

The first four components are enough to classify crops almost as well as all ten, and they are the same four in all five training seeds. The components that share little information with the known physical variables can be removed with almost no loss.

### Moving along the latent space: a preliminary result

The three classes form visible clusters in a UMAP projection of the 10 components. As a preliminary test, I shifted 100 soybean patches along PC1, which is mainly related to the span. At −2 SD, 87% of them are classified as non-agricultural, but random shifts of the same length already give 50%. Random shifts, other training seeds and shifts towards positive values, where the classifier and the map disagree, are work in progress.

![Soybean patches shifted along the first principal component, over a UMAP projection](figures/umap_pc1_shift.png)

*Test soybean patches (orange) shifted along PC1, over a UMAP projection of the training set. SD: standard deviations of PC1 in the training set. Percentages: class assigned by the classifier, which corrects for class imbalance. Results from one training seed; the patches are the 100 closest to the center of the soybean class.*

## Status and reproducibility

This repository is a work-in-progress preview, not a finished thesis or a full reproduction package. All reported results come from my experiments on SAOCOM L-band scenes; the raw images, the trained weights and the latent vectors are not included.

The scripts in `code/` implement the core architecture and analysis methods:

- [`code/autoencoder.py`](code/autoencoder.py): the complex-valued residual autoencoder.
- [`code/linear_probe.py`](code/linear_probe.py): PCA of the latent space and linear probe.
- [`code/cca.py`](code/cca.py): CCA between the latent spaces of two models, with its control.

They run on their own with random or synthetic data to demonstrate each method. They do not reproduce the numbers shown above.

```bash
pip install torch==2.13.0 torchcvnn==0.10.0 scikit-learn==1.7.2 numpy==2.2.6
python code/autoencoder.py
python code/linear_probe.py
python code/cca.py
```

## References

Fix, J., Gabot, Q., Nguyen, X. H., Frontera-Pons, J., Ren, C., & Ovarlez, J.-P. (2025). *torchcvnn: A PyTorch-based library to easily experiment with state-of-the-art Complex-Valued Neural Networks*. IJCNN 2025. [doi:10.1109/IJCNN64981.2025.11229081](https://doi.org/10.1109/IJCNN64981.2025.11229081)

Gabot, Q., Fix, J., Frontera-Pons, J., Ren, C., & Ovarlez, J.-P. (2024). *Preserving polarimetric properties in PolSAR image reconstruction through Complex-Valued Auto-Encoders*. 2024 International Radar Conference (RADAR). [doi:10.1109/RADAR58436.2024.10993988](https://doi.org/10.1109/RADAR58436.2024.10993988)
