from PIL import Image
import os
from torch.utils.data import Dataset,DataLoader
import torchvision.transforms as transforms
import torch
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"


import os
from glob import glob
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from Unet_Architecture import Unet


#Custom Dataset
class Pix2PixDataset(Dataset):

    def __init__(self, root):
        self.root = root
        self.A_path = os.path.join(root, "source")
        self.B_path = os.path.join(root, "target")
        
        #[image1.jpg,image2.jpg,image3.jpg,...]
        self.A_images = sorted(os.listdir(self.A_path))
        self.B_images = sorted(os.listdir(self.B_path))

        self.transform = transforms.Compose([
            transforms.Resize((256,256)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])  # [-1,1] for tanh
        ])

    def __len__(self):
        return min(len(self.A_images), len(self.B_images))

    def __getitem__(self, idx):
        # matching by index
        A_img = Image.open(os.path.join(self.A_path, self.A_images[idx])).convert("RGB")
        B_img = Image.open(os.path.join(self.B_path, self.B_images[idx])).convert("RGB")

        return self.transform(A_img), self.transform(B_img)


# ---------------------------
#   PATCHGAN DISCRIMINATOR
# ---------------------------

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        def block(in_c, out_c, norm=True):
            layers = [nn.Conv2d(in_c, out_c, 4, 2, 1)]
            if norm: layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, True))
            return layers

        self.model = nn.Sequential(
            *block(6, 64, norm=False), #shape=(batch_size,64,128,128)
            *block(64, 128), #shape=(batch_size,128,64,64)
            *block(128, 256), #shape=(batch_size,256,32,32)
            nn.Conv2d(256, 1, 4, 1, 1) #shape=(batch_size,1,16,16)
        )

    def forward(self, x, y):
        return self.model(torch.cat([x, y], 1)) #(batch_size,6,256,256)

# ---------------------------
#   VISUALIZER
# ---------------------------
def show_result(inp, fake, tgt):
    def denorm(x):
        return (x * 0.5 + 0.5).clamp(0, 1)

    inp  = denorm(inp[0]).permute(1,2,0).cpu()
    fake = denorm(fake[0]).permute(1,2,0).cpu()
    tgt  = denorm(tgt[0]).permute(1,2,0).cpu()

    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    ax[0].imshow(inp);  ax[0].set_title("Input");  ax[0].axis("off")
    ax[1].imshow(fake); ax[1].set_title("Generated"); ax[1].axis("off")
    ax[2].imshow(tgt);  ax[2].set_title("Target"); ax[2].axis("off")
    plt.show()

# ---------------------------
#   TRAINING LOOP
# ---------------------------

root = "./data/Facade dataset"      # folder containing paired images
batch_size = 1
epochs = 30
lr = 2e-4
lambda_L1 = 100

dataset = Pix2PixDataset(root)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

G = Unet(in_c=3, out_c=10).to(device)
D = Discriminator().to(device)

opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

adv_loss = nn.MSELoss()
l1_loss = nn.L1Loss()

for epoch in range(epochs):
    for inp, tgt in loader:
        inp, tgt = inp.to(device), tgt.to(device)

        # ---------------------
        # Train Discriminator
        # ---------------------
        fake = G(inp).detach()
        real_pred = D(inp, tgt) #shape(batch_size,1,16,16)
        fake_pred = D(inp, fake) #shape(batch_size,1,16,16)


        #discriminator loss = 0.5 * [ (D(x,y)−1)**2 + (D(x,G(x)))2]

        loss_D = 0.5 * (adv_loss(real_pred, torch.ones_like(real_pred)) +
                         adv_loss(fake_pred, torch.zeros_like(fake_pred)))

        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # ---------------------
        # Train Generator
        # ---------------------

        fake = G(inp)
        fake_pred = D(inp, fake)

        #generator loss =(D(x,G(x))−1)**2+ lambda_L1 * L1_loss(fake, tgt)
        #where D(x,G(x)) is the discriminator's output for the generated image 
        
        loss_G = adv_loss(fake_pred, torch.ones_like(fake_pred)) + \
                 lambda_L1 * l1_loss(fake, tgt)

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        print(f"Epoch {epoch+1}/{epochs}  |  D: {loss_D.item():.4f}  G: {loss_G.item():.4f}")

    #visualize results
    with torch.no_grad():
        inp, tgt = next(iter(loader))
        inp, tgt = inp.to(device), tgt.to(device)
        fake = G(inp)
        show_result(inp, fake, tgt)

   
