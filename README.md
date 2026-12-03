# CustomDatasetAutoencoder

A test of loading a downloadable image dataset and training a variational autoencoder on it with Keras. By default it uses the NIST SD19 handwritten characters (`by_merge.zip`). `main.py` also has the FFHQ thumbnail and TensorFlow flowers URLs commented out.

**Status:** finished experiment (2022).

## Running

Use Python 3.10 (`.python-version`).

```bash
pip install -r requirements.txt   # on Apple silicon, install tensorflow-macos instead of tensorflow
python main.py
```

The dataset is downloaded to `~/.keras/datasets/` on the first run. The VAE has a 2-D latent space and trains for 100 epochs on 28×28 grayscale images. At the end it shows reconstructions and the latent space.

## License

[MIT](LICENSE)
