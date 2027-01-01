## 8. Optional: reproduce the training

Off by default. The cells below contain the exact training code. Results may differ slightly on other hardware. Our own run was split: the first 3 of 5 rounds on an Apple M4, the last 2 on a Colab T4, where the optimiser started afresh. The U-Net was trained on the T4 for all 25 rounds.

To train and evaluate everything, including the U-Net, use `notebooks/train_on_colab.ipynb` in the repository.
