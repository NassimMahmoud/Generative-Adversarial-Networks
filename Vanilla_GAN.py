import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

latent_dim = 100  # Dimension of random noise vector (z)
batch_size = 64
lr = 0.0002
epochs = 50
image_size = 28*28  # MNIST images are 28x28
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])  # Normalize to [-1, 1]
])

train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True) 

#Generator Model to generate fake images from random noise
class Generator(nn.Module):
    def __init__(self, latent_dim, image_size):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, image_size),
            nn.Tanh()  # Output in [batch_size,784]
        )

    def forward(self, z):
        return self.model(z)

#Discriminator Model to classify real and fake images
class Discriminator(nn.Module):
    def __init__(self, image_size):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(image_size, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid()  # Probability [0, 1]
        )

    def forward(self, img):
        return self.model(img)

generator = Generator(latent_dim, image_size).to(device)
discriminator = Discriminator(image_size).to(device)

criterion = nn.BCELoss()
optimizer_G = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
optimizer_D = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

for epoch in range(epochs):
    for i, (images, _) in enumerate(dataloader):
        
        #shpae of images =(64,1,28,28)

        real_imgs = images.view(images.size(0), -1).to(device)
        batch_len = images.size(0)

        # ---------------------
        # Train Discriminator
        # ---------------------
        optimizer_D.zero_grad()

        # Real images
        real_labels = torch.ones(batch_len, 1).to(device)
        real_loss = criterion(discriminator(real_imgs), real_labels)

        # Fake images
        z = torch.randn(batch_len, latent_dim).to(device)
        fake_imgs = generator(z)
        fake_labels = torch.zeros(batch_len, 1).to(device)
        fake_loss = criterion(discriminator(fake_imgs.detach()), fake_labels)

        # Total discriminator loss
        d_loss = real_loss + fake_loss
        d_loss.backward()
        optimizer_D.step()

        # -----------------
        # Train Generator
        # -----------------
        optimizer_G.zero_grad()
        # Generator tries to fool the discriminator
        g_loss = criterion(discriminator(fake_imgs), real_labels)
        g_loss.backward()
        optimizer_G.step()

        if i % 200 == 0:
            print(f"Epoch [{epoch}/{epochs}] Batch [{i}/{len(dataloader)}] "
                  f"Loss D: {d_loss.item():.4f}, Loss G: {g_loss.item():.4f}")

    # Generate images to visualize
    with torch.no_grad():
        z = torch.randn(16, latent_dim).to(device)
        gen_imgs = generator(z).view(-1, 1, 28, 28)
        gen_imgs = (gen_imgs + 1) / 2  # Rescale from [-1,1] to [0,1]

        grid_img = torch.cat([gen_imgs[i] for i in range(16)], dim=2)
        plt.imshow(grid_img.cpu().squeeze(), cmap='gray')
        plt.show()
