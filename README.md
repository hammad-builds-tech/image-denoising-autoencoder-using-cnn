# Image Denoising using Convolutional Autoencoder - Manual

## How to run (only one file)

```
pip install -r requirements.txt
python main.py
```

`main.py` prints the results and opens the GUI. If `model.keras` is missing it is downloaded automatically from GitHub. In the GUI, click **Open image** and pick any photo (for example one taken with your phone and copied to the laptop), then:

* **Gaussian / Salt & Pepper**: the app damages the photo with noise (use the LEVEL slider), then repairs it. Original, Noisy and Denoised are shown side by side with PSNR / SSIM.
* **Fix my photo**: for a photo that is already noisy, blurry or small. No noise is added; the app repairs it (denoise + sharpen + 2x upscale).
* **Save result** saves the repaired picture in `outputs/`.

## 1. What we did

We built a deep learning model (a convolutional denoising autoencoder) that removes noise from images. We tested it on two datasets and compared it with four classical filters.

| Test set | Noisy PSNR | Denoised PSNR | Denoised SSIM |
|---|---|---|---|
| CIFAR-10 (2000 test images) | 15.39 dB | **28.10 dB** | 0.886 |
| BSDS500 held-out photos (50) | 15.37 dB | **30.88 dB** | 0.861 |

The autoencoder beat Gaussian blur, median, bilateral and non-local means filtering in **all 6 of 6** noise settings on both test sets. Full numbers are in `outputs/evaluation_summary.txt`.

## 2. How we did it

1. **Data:** CIFAR-10 (32x32 images) plus 500 BSDS500 photos. 50 photos were kept aside for testing only.
2. **Noise:** clean images were corrupted with random Gaussian or salt-and-pepper noise, with new noise in every batch.
3. **Model:** encoder (Conv + MaxPool: 64, 128, 256 filters) → bottleneck (512) → decoder (Upsample + Conv). Skip connections join the encoder and decoder, and the network predicts the noise, which is then subtracted from the input (residual learning).
4. **Training:** Adam optimizer, MSE loss, 18 epochs (about 30 minutes on a GPU). Saved as `model.keras`.
5. **Testing:** PSNR, SSIM and MSE on the test sets, compared with the OpenCV filters.

## 3. What we added beyond the proposal

* **U-Net style skip connections + residual learning:** much sharper results than a plain autoencoder.
* **Training on real photos (BSDS500)** together with CIFAR-10, so the model also works on real pictures, not only on 32x32 images.
* **Any image size:** large photos are processed in overlapping tiles, so phone photos work.
* **"Fix my photo" mode:** repairs a real damaged photo with no noise added (autoencoder denoising, then 2x upscaling, sharpening to reduce blur, and contrast correction).
* **Comparison with 4 classical filters** (`evaluate.py`), with tables and graphs.
* **Desktop GUI** with zoom, a hold-to-compare button and PSNR/SSIM shown live.

## Files

| File | Purpose |
|---|---|
| `main.py` | **run this**: results + GUI |
| `config.py` | all settings |
| `dataset.py` | data loading and noise |
| `model.py` | autoencoder model |
| `train.py` | training (only needed to retrain) |
| `test.py`, `evaluate.py` | testing and comparison |
| `utils.py` | metrics, full-image denoising, photo repair |
| `gui.py` | the application |
| `outputs/` | graphs, tables and results |
