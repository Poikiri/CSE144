CSE 144 Final Project — Transfer Learning Challenge
Team Members: Logan Roukis, Kaush Mendonca, Nikhil Augustine

Course: CSE 144 Applied Machine Learning (Spring 2026)

Trained Model Weights
Our final model weights are hosted on Google Drive due to file size constraints. You can download the checkpoint file here:
 [https://drive.google.com/file/d/1s_Yqw11Zt_S5gzU_tWwWZ8kopEtfj5vp/view?usp=sharing]

Kaggle Leaderboard Position
Our final team submission achieved a public leaderboard score of 80.909%, significantly exceeding the 60% baseline required for full credit.
<img width="1212" height="71" alt="Screenshot 2026-06-10 at 8 30 35 PM" src="https://github.com/user-attachments/assets/5da22790-0065-4ebf-9a30-920145b666ea" />

How to Run
1. Environment Setup
This pipeline is fully optimized to run on Google Colab using a T4 GPU instance. If running in a fresh environment, ensure the following dependencies are installed:

pip install torch torchvision matplotlib tqdm pandas kagglehub PIL

2. Dataset and Credentials
The script uses kagglehub to automatically download the ucsc-cse-144-spring-2026-final-project dataset.

Important: If your Kaggle token expires, make sure to update the token variable at the top of the notebook to successfully authenticate and pull the data.

3. Training Pipeline
The training architecture adapts an EfficientNet-B4 backbone pre-trained on ImageNet using a precise two-phase training schedule to control overfitting on a small dataset:

Phase 1 (Epochs 1–10): The backbone layers are entirely frozen. Only the newly initialized classification head is trained using a learning rate of 1e-3.

Phase 2 (Epochs 11–55): All layers are unfrozen for joint fine-tuning. We implement discriminative learning rates (Backbone LR: 1e-4, Head LR: 5e-4) alongside a Cosine Annealing scheduler and an Early Stopping patience of 10 epochs based on validation loss.

To execute a full training run on the 1,000-image training dataset without a validation split, toggle the flag in the final block:

RETRAIN_FULL = True

4. Inference & Test-Time Augmentation (TTA)
The inference segment automatically loads the best saved checkpoint (final_full_train_v2.pt) and executes a 6-pass Test-Time Augmentation (TTA) loop.

This processes the unlabeled test directory across 3 geometric scales combined with horizontal flips, aggregating the output logits to maximize prediction stability. Run the final cells of the script to execute inference and generate the final output file:

submission.csv
