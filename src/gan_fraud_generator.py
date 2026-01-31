import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from db_utils import read_collection_as_df, insert_dataframe
import config

LATENT_DIM = 16
BATCH_SIZE = 128
EPOCHS = 30
LR = 0.0002

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# LOAD FRAUD DATA (FULL)
# =========================
print("Loading fraud data from MongoDB...")
df = read_collection_as_df(
    config.RAW_COLLECTION,
    projection_fields=config.FEATURES + [config.LABEL_COL],
    query={config.LABEL_COL: True}
)

if df.empty:
    raise RuntimeError("No fraud samples found in raw_transactions.")

df[config.FEATURES] = df[config.FEATURES].fillna(df[config.FEATURES].median())
fraud_df = df[config.FEATURES]

print(f"Using ALL fraud samples: {len(fraud_df)}")

# =========================
# SCALE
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
        self.net = nn.Sequential(
            nn.Linear(LATENT_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, len(config.FEATURES))
        )

    def forward(self, z):
        return self.net(z)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(len(config.FEATURES), 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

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
    perm = torch.randperm(len(data_tensor))
    for i in range(0, len(data_tensor), BATCH_SIZE):
        real = data_tensor[perm[i:i+BATCH_SIZE]]
        bs = real.size(0)

        z = torch.randn(bs, LATENT_DIM).to(device)
        fake = G(z)

        real_lbl = torch.ones(bs, 1).to(device)
        fake_lbl = torch.zeros(bs, 1).to(device)

        D_loss = criterion(D(real), real_lbl) + criterion(D(fake.detach()), fake_lbl)
        opt_D.zero_grad()
        D_loss.backward()
        opt_D.step()

        G_loss = criterion(D(fake), real_lbl)
        opt_G.zero_grad()
        G_loss.backward()
        opt_G.step()

    print(f"Epoch {epoch+1}/{EPOCHS} | D={D_loss.item():.4f} G={G_loss.item():.4f}")

# =========================
# GENERATE SYNTHETIC DATA
# =========================
print("Generating synthetic fraud data...")
G.eval()
z = torch.randn(len(fraud_df), LATENT_DIM).to(device)
synthetic_scaled = G(z).cpu().detach().numpy()
synthetic = scaler.inverse_transform(synthetic_scaled)

synthetic_df = pd.DataFrame(synthetic, columns=config.FEATURES)
synthetic_df[config.LABEL_COL] = True

# Tag synthetic and insert once
synthetic_df["is_synthetic"] = True
insert_dataframe(config.SYNTH_COLLECTION, synthetic_df)

print("✅ Synthetic fraud data stored in MongoDB")
