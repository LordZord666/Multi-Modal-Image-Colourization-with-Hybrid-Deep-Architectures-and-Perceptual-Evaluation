# ================= IMPORTS =================
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.utils import save_image
from PIL import Image
from tqdm import tqdm

from skimage.color import rgb2lab, lab2rgb
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import pandas as pd
import seaborn as sns
import lpips

# ================= CONFIG =================
IMG_SIZE = 128
BATCH_SIZE = 1
EPOCHS = 20

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True

MAX_TRAIN_IMAGES = 300
MAX_VAL_IMAGES = 50

# ================= PATHS =================
TRAIN_GRAY = "data/raw/train/gray"
TRAIN_COLOR = "data/raw/train/color"
VAL_GRAY = "data/raw/val/gray"
VAL_COLOR = "data/raw/val/color"

OUT = "outputs"
EDA = f"{OUT}/eda"
PLOTS = f"{OUT}/plots"
RESULTS = f"{OUT}/results"
MODELS = f"{OUT}/models"

for p in [EDA, PLOTS, RESULTS, MODELS]:
    os.makedirs(p, exist_ok=True)

# ================= DATASET =================
class ColorDataset(Dataset):
    def __init__(self, gray_dir, color_dir, max_samples):
        self.files = sorted(os.listdir(gray_dir))[:max_samples]
        self.gray_dir = gray_dir
        self.color_dir = color_dir
        self.tf = transforms.Resize((IMG_SIZE, IMG_SIZE))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        g = Image.open(os.path.join(self.gray_dir, self.files[idx])).convert("L")
        c = Image.open(os.path.join(self.color_dir, self.files[idx])).convert("RGB")

        g = self.tf(g)
        c = self.tf(c)

        lab = rgb2lab(np.array(c) / 255.0)
        L = lab[:, :, 0:1] / 50.0
        ab = lab[:, :, 1:] / 110.0

        L = torch.tensor(L).permute(2, 0, 1).float()
        ab = torch.tensor(ab).permute(2, 0, 1).float()

        return L, ab

# ================= MODELS =================
class ColorNetResNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.encoder = nn.Sequential(*list(base.children())[:-2])
        self.decoder = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(64, 2, 3, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)
        x = self.encoder(x)
        x = self.decoder(x)
        return nn.functional.interpolate(x, size=(IMG_SIZE, IMG_SIZE))

class UNetSimple(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU()
        )
        self.dec = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.dec(self.enc(x))

# ================= LOSSES =================
L1 = nn.L1Loss()
PERCEPTUAL = lpips.LPIPS(net="alex").to(DEVICE)

def perceptual_loss(pred, gt, L):
    lab_p = torch.cat([L * 50, pred * 110], dim=1)
    lab_g = torch.cat([L * 50, gt * 110], dim=1)

    lab_p = lab_p[0].permute(1,2,0).detach().cpu().numpy()
    lab_g = lab_g[0].permute(1,2,0).detach().cpu().numpy()

    rgb_p = torch.tensor(lab2rgb(lab_p)).permute(2,0,1).unsqueeze(0).to(pred.device)
    rgb_g = torch.tensor(lab2rgb(lab_g)).permute(2,0,1).unsqueeze(0).to(pred.device)

    return PERCEPTUAL(rgb_p, rgb_g).mean()

# ================= EDA =================
def run_eda(dataset):
    labs = []
    for i in range(min(50, len(dataset))):
        L, ab = dataset[i]
        labs.append(torch.cat([L, ab], 0).view(3, -1).numpy())

    labs = np.concatenate(labs, axis=1).T
    df = pd.DataFrame(labs, columns=["L", "a", "b"])

    plt.figure(figsize=(6,5))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
    plt.title("LAB Channel Correlation Heatmap")
    plt.xlabel("Channels")
    plt.ylabel("Channels")
    plt.tight_layout()
    plt.savefig(f"{EDA}/lab_correlation.png")
    plt.close()

# ================= TRAIN =================
def train_model(model, train_loader, val_loader, name, use_perceptual=False):
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    epoch_losses = []
    epoch_metrics = []

    for epoch in range(EPOCHS):
        model.train()
        batch_losses = []

        for L, ab in tqdm(train_loader, desc=f"{name} Epoch {epoch+1}"):
            L, ab = L.to(DEVICE), ab.to(DEVICE)

            pred = model(L)
            loss = L1(pred, ab)
            if use_perceptual:
                loss += 0.1 * perceptual_loss(pred, ab, L)

            opt.zero_grad()
            loss.backward()
            opt.step()

            batch_losses.append(loss.item())

        epoch_loss = np.mean(batch_losses)
        epoch_losses.append(epoch_loss)

        psnr, ssim, mae = evaluate(model, val_loader, name, epoch)
        epoch_metrics.append([psnr, ssim, mae])

    torch.save(model.state_dict(), f"{MODELS}/{name}.pth")

    pd.DataFrame(
        epoch_metrics,
        columns=["PSNR", "SSIM", "MAE"]
    ).to_csv(f"{PLOTS}/{name}_epoch_metrics.csv", index=False)

    plt.figure()
    plt.plot(epoch_losses)
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss (L1)")
    plt.title(f"{name} Training Loss Curve")
    plt.tight_layout()
    plt.savefig(f"{PLOTS}/{name}_loss.png")
    plt.close()

    return epoch_losses

# ================= EVALUATE =================
def evaluate(model, loader, name, epoch):
    model.eval()
    psnr_l, ssim_l, mae_l = [], [], []

    with torch.no_grad():
        for i, (L, ab) in enumerate(loader):
            L, ab = L.to(DEVICE), ab.to(DEVICE)
            pred = model(L)

            lab_p = torch.cat([L*50, pred*110], 1)[0].permute(1,2,0).cpu().numpy()
            lab_g = torch.cat([L*50, ab*110], 1)[0].permute(1,2,0).cpu().numpy()

            rgb_p = lab2rgb(lab_p)
            rgb_g = lab2rgb(lab_g)

            psnr_l.append(peak_signal_noise_ratio(rgb_g, rgb_p))
            ssim_l.append(
                structural_similarity(
                    rgb_g, rgb_p,
                    channel_axis=2,
                    data_range=1.0
                )
            )
            mae_l.append(np.mean(np.abs(rgb_g - rgb_p)))

            save_image(torch.tensor(rgb_p).permute(2,0,1),
                       f"{RESULTS}/{name}_epoch{epoch}_pred_{i}.png")
            save_image(torch.tensor(rgb_g).permute(2,0,1),
                       f"{RESULTS}/{name}_epoch{epoch}_gt_{i}.png")

    return np.mean(psnr_l), np.mean(ssim_l), np.mean(mae_l)

# ================= MAIN =================
if __name__ == "__main__":
    train_ds = ColorDataset(TRAIN_GRAY, TRAIN_COLOR, MAX_TRAIN_IMAGES)
    val_ds = ColorDataset(VAL_GRAY, VAL_COLOR, MAX_VAL_IMAGES)

    run_eda(train_ds)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1)

    history = {}

    models_to_run = {
        "resnet_l1": (ColorNetResNet(), False),
        "unet_l1": (UNetSimple(), False)
    }

    for name, (model, perc) in models_to_run.items():
        history[name] = train_model(model, train_loader, val_loader, name, perc)

    plt.figure()
    for k, v in history.items():
        plt.plot(v, label=k)

    plt.xlabel("Epoch")
    plt.ylabel("Training Loss (L1)")
    plt.title("ResNet vs UNet Training Loss Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOTS}/model_comparison_loss.png")
    plt.close()

    print("✅ ALL DONE — outputs/ contains everything")
