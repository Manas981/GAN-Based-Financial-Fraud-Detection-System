import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
import os

# =========================
# CONFIG
# =========================
DATA_PATH = "../Data/Raw/financial_fraud_detection_dataset.csv"
OUTPUT_PATH = "../Data/Synthetic/synthetic_fraud.csv"

LABEL_COL = "is_fraud"

FEATURES = [
    "amount",
    "time_since_last_transaction",
    "spending_deviation_score",
    "velocity_score",
    "geo_anomaly_score"
]

MAX_FRAUD_SAMPLES = 150000     # CRITICAL for laptop safety
LATENT_DIM = 16
BATCH_SIZE = 128
EPOCHS = 30                 # Reduced for stability
LR = 0.0002

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("../Data/Synthetic", exist_ok=True)

# =========================
# LOAD DATA
# =========================
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

# Keep only required columns
df = df[FEATURES + [LABEL_COL]]

# Median imputation (NO row dropping)
df[FEATURES] = df[FEATURES].fillna(df[FEATURES].median())

# =========================
# SELECT FRAUD SAMPLES ONLY
# =========================
fraud_df = df[df[LABEL_COL] == True][FEATURES]

fraud_df = fraud_df.sample(
    n=min(MAX_FRAUD_SAMPLES, len(fraud_df)),
    random_state=42
)

print(f"Using {len(fraud_df)} fraud samples for GAN training")

# =========================
# STANDARDIZE + CLIP
# =========================
scaler = StandardScaler()
fraud_scaled = scaler.fit_transform(fraud_df)

fraud_scaled = np.clip(fraud_scaled, -3, 3)

data_tensor = torch.tensor(fraud_scaled, dtype=torch.float32).to(device)

# =========================
# GAN MODELS
# =========================
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(LATENT_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, len(FEATURES))
        )

    def forward(self, z):
        return self.model(z)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(len(FEATURES), 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)


G = Generator().to(device)
D = Discriminator().to(device)

criterion = nn.BCELoss()
opt_G = torch.optim.Adam(G.parameters(), lr=LR)
opt_D = torch.optim.Adam(D.parameters(), lr=LR)

# =========================
# TRAIN GAN
# =========================
print("Training GAN...")

for epoch in range(EPOCHS):
    perm = torch.randperm(data_tensor.size(0))

    for i in range(0, data_tensor.size(0), BATCH_SIZE):
        real = data_tensor[perm[i:i + BATCH_SIZE]]
        batch_size = real.size(0)

        # Train Discriminator
        z = torch.randn(batch_size, LATENT_DIM).to(device)
        fake = G(z)

        real_labels = torch.ones(batch_size, 1).to(device)
        fake_labels = torch.zeros(batch_size, 1).to(device)

        D_loss = (
            criterion(D(real), real_labels) +
            criterion(D(fake.detach()), fake_labels)
        )

        opt_D.zero_grad()
        D_loss.backward()
        opt_D.step()

        # Train Generator
        G_loss = criterion(D(fake), real_labels)

        opt_G.zero_grad()
        G_loss.backward()
        opt_G.step()

    print(f"Epoch [{epoch + 1}/{EPOCHS}] | D Loss: {D_loss.item():.4f} | G Loss: {G_loss.item():.4f}")

# =========================
# GENERATE SYNTHETIC FRAUD
# =========================
print("Generating synthetic fraud data...")

G.eval()

num_samples = len(fraud_df)

z = torch.randn(num_samples, LATENT_DIM).to(device)
synthetic_scaled = G(z).detach().cpu().numpy()

synthetic_data = scaler.inverse_transform(synthetic_scaled)

synthetic_df = pd.DataFrame(synthetic_data, columns=FEATURES)
synthetic_df[LABEL_COL] = True

synthetic_df.to_csv(OUTPUT_PATH, index=False)

print(f"✅ Synthetic fraud data saved to: {OUTPUT_PATH}")

