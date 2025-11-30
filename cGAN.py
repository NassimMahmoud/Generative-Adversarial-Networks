
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
import matplotlib.pyplot as plt

#The generator takes a noise vector and a conditional vector as inputs 
# and generates an output that attempts to match the conditional vector

# The discriminator, takes the generated output and the corresponding conditional vector
# or real data and tries to distinguish between the two

#cGAN for Fashion Clothing Data

# ----------------------------
# 1. Hyperparameters
# ----------------------------
latent_dim = 100
batch_size = 128
lr = 0.0002
epochs = 10
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------
# 2. Data
# ----------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])  # [-1,1] for tanh
])

dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# ----------------------------
# 3. Generator
# ----------------------------
class Generator(nn.Module):
    """Generator conditioned on class labels by concatenating an embedding to the noise vector."""
    def __init__(self, noise_dim=100, n_classes=10, embed_dim=50):
        super().__init__()
        self.noise_dim = noise_dim
        self.n_classes = n_classes
        self.embed_dim = embed_dim


        # embed labels then concat to noise
        self.label_emb = nn.Embedding(n_classes, embed_dim)


        # project concatenated vector to a 7x7 feature map with many channels
        in_dim = noise_dim + embed_dim
        # shape [batch_size,256*7*7]

        # same as DCGAN but with embedding of labels
        # project to a linear layer then batch norm then ReLU
        self.proj = nn.Sequential(
            nn.Linear(in_dim, 256 * 7 * 7),
            nn.BatchNorm1d(256 * 7 * 7), 
            nn.ReLU(True),
        )


        # upsample to 28x28 using ConvTranspose2d
        self.net = nn.Sequential(
            # input: (256,7,7) after reshaping from [batch_size,256*7*7] to [batch_size,256,7,7]
            # same as DCGAN
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False), # -> 14x14
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            #output shape [batch_size,128,14,14]


            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False), # -> 28x28
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            #output shape [batch_size,64,28,28]


            nn.Conv2d(64, 1, kernel_size=3, padding=1), # keep 28x28
            nn.Tanh(), # outputs in [-1,1]
            #output shape [batch_size,1,28,28] = final output
        )

    def forward(self, noise, label):  
        # noise: (B, noise_dim), label: (B,)
        label_emb = self.label_emb(label) # (B, embed_dim)
        x = torch.cat([noise, label_emb], dim=1) # concatenate noise and label embedding 
        x = self.proj(x)
        x = x.view(-1, 256, 7, 7) #reshape to [batch_size,256,7,7]
        img = self.net(x)
        return img 

# ----------------------------
# 4. Discriminator
# ----------------------------
class Discriminator(nn.Module):

    """Discriminator conditioned by concatenating a label embedding spatial map to the image as extra channel."""
    def __init__(self, n_classes=10, embed_dim=50):
        super().__init__()
        self.n_classes = n_classes
        self.embed_dim = embed_dim
        # embed labels and expand to spatial map
        self.label_emb = nn.Embedding(n_classes, embed_dim)
        # project embedding to a spatial map same size as image
        # we'll map embed_dim -> 28*28 then reshape
        self.embed_proj = nn.Linear(embed_dim, 28 * 28)


        # input Shape: [batch_size,2,28,28]
        self.net = nn.Sequential(
            nn.Conv2d(2, 64, kernel_size=4, stride=2, padding=1), # 14x14
            nn.LeakyReLU(0.2, inplace=True),
            nn.BatchNorm2d(64),

            #output shape [batch_size,64,14,14]


            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # 7x7
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            #output shape [batch_size,128,7,7]


            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1), # 7x7
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            #output shape [batch_size,256,7,7]


            nn.Flatten(),

            # output shape [batch_size,256*7*7]
            nn.Linear(256 * 7 * 7, 1),
            # output shape [batch_size,1]
            nn.Sigmoid()

            # output shape [batch_size,1]
            )

    def forward(self, img, labels):
        # img: (Batch_size,1,28,28), labels: (Batch_size,)
        emb = self.label_emb(labels) # (Batch_size, embed_dim)
        proj = self.embed_proj(emb) # (Batch_size, 28*28)
        proj = proj.view(-1, 1, 28, 28)
        # concatenate as extra channel
        x = torch.cat([img, proj], dim=1) # (Batch_size,2,28,28)
        out = self.net(x)
        return out 

# ----------------------------
# 5. Initialize models and optimizers
# ----------------------------
generator = Generator().to(device)
discriminator = Discriminator().to(device)

criterion = nn.BCELoss()
optimizer_G = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
optimizer_D = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

# ----------------------------
# 6. Training Loop
# ----------------------------
for epoch in range(epochs):
    for i, (real_imgs, labels) in enumerate(dataloader):
        print(labels)

        real_imgs = real_imgs.to(device) #shape=[128,1,28,28]
        batch_size_curr = real_imgs.size(0) #batch size=128

        # Labels
        real_labels = torch.ones(batch_size_curr, 1).to(device)  # shape=[128,1]
        fake_labels = torch.zeros(batch_size_curr, 1).to(device) # shape=[128,1]

        # ---------------------
        # Train Discriminator
        # ---------------------

        #zero the gradients
        optimizer_D.zero_grad()

        # Real images
        outputs_real = discriminator(real_imgs,labels)
        d_loss_real =  criterion(outputs_real, real_labels)
        
        # Fake images
        noise = torch.randn(batch_size_curr, latent_dim).to(device)
        rand_labels = torch.randint(0, 10, (batch_size_curr,), device=device)
        fake_imgs = generator(noise, rand_labels)



        outputs_fake =  discriminator(fake_imgs.detach(), rand_labels)
        d_loss_fake  =  criterion(outputs_fake, fake_labels)

        d_loss = d_loss_real + d_loss_fake
        d_loss.backward()
        optimizer_D.step()

        # ---------------------
        # Train Generator
        # ---------------------
        optimizer_G.zero_grad()
        outputs_fake_for_G = discriminator(fake_imgs, rand_labels)
        g_loss = criterion(outputs_fake_for_G, real_labels)  # want to fool D
        g_loss.backward()
        optimizer_G.step()

        if i % 200 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] Batch [{i}/{len(dataloader)}] "
                  f"Loss D: {d_loss.item():.4f}, Loss G: {g_loss.item():.4f}")

    # ---------------------
    # Visualize generated images
    # ---------------------
    with torch.no_grad():
        z = torch.randn(10, latent_dim).to(device)
        labels = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        fake_imgs = generator(z, labels)
        fake_imgs = (fake_imgs + 1) / 2  # rescale to [0,1]

        grid_img = make_grid(fake_imgs, nrow=4)
        plt.figure(figsize=(4,4))
        plt.imshow(grid_img.permute(1,2,0).cpu())
        plt.axis('off')
        plt.show()
