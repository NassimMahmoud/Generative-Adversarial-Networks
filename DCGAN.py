import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
import matplotlib.pyplot as plt

# ----------------------------
# 1. Hyperparameters
# ----------------------------
latent_dim = 100
batch_size = 128
lr = 0.0002
epochs = 1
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
    def __init__(self):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            # Fully connected layer to start 7x7x256 feature map #input shape=(-1,100)
            nn.Linear(latent_dim, 256*7*7), #shpae [batch_size,256*7*7]
            nn.BatchNorm1d(256*7*7), #shape [batch_size,256*7*7]
            nn.ReLU(True),
            nn.Unflatten(1, (256, 7, 7)),  # shape [batch_size,256,7,7]
            
            # Upsample to 14x14
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            #shape [batch_size,128,14,14]

            # Hout=( Hin−1)⋅stride−2⋅padding+kernel_size= (7-1)*2-2*1+4=14
            # Wout=( Win−1)⋅stride−2⋅padding+kernel_size= (7-1)*2-2*1+4=14
            
            
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            
            # Upsample to 28x28
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            #shape [batch_size,64,28,28]
            # Hout=( Hin−1)⋅stride−2⋅padding+kernel_size= (14-1)*2-2*1+4=28
            # Wout=( Win−1)⋅stride−2⋅padding+kernel_size= (14-1)*2-2*1+4=28
            
            nn.BatchNorm2d(64),
            nn.ReLU(True),


            # Final conv layer to get 1 channel output
            nn.ConvTranspose2d(64, 1, kernel_size=3, stride=1, padding=1),
            #shape [batch_size,1,28,28]
            # Hout=( Hin−1)⋅stride−2⋅padding+kernel_size= (28-1)*1-2*1+3=28
            # Wout=( Win−1)⋅stride−2⋅padding+kernel_size= (28-1)*1-2*1+3=28
            nn.Tanh()  # Output in [-1,1]
        )

    def forward(self, z):
        return self.model(z)

# ----------------------------
# 4. Discriminator
# ----------------------------
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),  # 28x28 -> 14x14

            # Hout=( Hin+2*padding-(Kernel_size-1)-1)/stride+1
            # Wout=( Win+2*padding-(Kernel_size-1)-1)/stride+1
            # Hout=( 28+2*1-(4-1)-1)/2+1=14
            # Wout=( 28+2*1-(4-1)-1)/2+1=14
            # output shape [batch_size,64,14,14]
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # 14x14 -> 7x7
            # Hout=( 14+2*1-(4-1)-1)/2+1
            # Wout=( 14+2*1-(4-1)-1)/2+1    
            # output shape [batch_size,128,7,7]
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), # 7x7 -> 4x4
            # Hout=( 7+2*1-(3-1)-1)/2+1=4
            # Wout=( 7+2*1-(3-1)-1)/2+1=4
            # output shape [batch_size,256,4,4]
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Flatten(),
            # output shape [batch_size,256*4*4]
            nn.Linear(256*4*4, 1),
            nn.Sigmoid()
        )

    def forward(self, img):
        return self.model(img)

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
    for i, (real_imgs, _) in enumerate(dataloader):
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
        outputs_real = discriminator(real_imgs)
        d_loss_real =  criterion(outputs_real, real_labels)
        
        # Fake images
        z = torch.randn(batch_size_curr, latent_dim).to(device) #[128,100]
        fake_imgs    =  generator(z)
        outputs_fake =  discriminator(fake_imgs.detach())
        d_loss_fake  =  criterion(outputs_fake, fake_labels)

        d_loss = d_loss_real + d_loss_fake
        d_loss.backward()
        optimizer_D.step()

        # ---------------------
        # Train Generator
        # ---------------------
        optimizer_G.zero_grad()
        outputs_fake_for_G = discriminator(fake_imgs)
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
        z = torch.randn(16, latent_dim).to(device)
        fake_imgs = generator(z)
        fake_imgs = (fake_imgs + 1) / 2  # rescale to [0,1]

        grid_img = make_grid(fake_imgs, nrow=4)
        plt.figure(figsize=(4,4))
        plt.imshow(grid_img.permute(1,2,0).cpu())
        plt.axis('off')
        plt.show()
