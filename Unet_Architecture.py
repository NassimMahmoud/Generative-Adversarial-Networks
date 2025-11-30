import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms





class Down(nn.Module):

    #downsampling with 4x4 strided conv
    def __init__(self, in_c, out_c, norm=True):
        super().__init__()
        layers = [nn.Conv2d(in_c, out_c, 4, 2, 1)]
        if norm: layers.append(nn.BatchNorm2d(out_c))
        layers.append(nn.LeakyReLU(0.2, True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class Up(nn.Module):
    def __init__(self, in_c, out_c, dropout=False):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_c, out_c, 4, 2, 1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(True)
        ]
        if dropout:
            layers.append(nn.Dropout(0.5))
        self.block = nn.Sequential(*layers)

    def forward(self, x, skip):
        x = self.block(x)
        return torch.cat([x, skip], 1)

class Bottleneck(nn.Module):
    def __init__(self, in_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, in_c, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_c, in_c, 3, padding=1),
            nn.ReLU(True)
        )

    def forward(self, x):
        return self.block(x)

class Unet(nn.Module):
    def __init__(self,in_c, out_c):
        super().__init__()

        self.d1 = Down(in_c, 64, norm=False)
        self.d2 = Down(64, 128)
        self.d3 = Down(128, 256)
        self.d4 = Down(256, 512)
        self.d5 = Down(512, 512)
        self.d6 = Down(512, 512)
        self.d7 = Down(512, 512)
        self.d8 = Down(512, 512, norm=False)


        #bottleneck
        self.bottleneck = Bottleneck(512)


        self.u1 = Up(512, 512, dropout=True)
        self.u2 = Up(1024, 512, dropout=True)
        self.u3 = Up(1024, 512, dropout=True)
        self.u4 = Up(1024, 512)
        self.u5 = Up(1024, 256)
        self.u6 = Up(512, 128)
        self.u7 = Up(256, 64)

        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_c, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):

        #downsampling
        d1 = self.d1(x)  #shape=(batch_size,64,128,128)
        d2 = self.d2(d1) #shape=(batch_size,128,64,64)
        d3 = self.d3(d2) #shape=(batch_size,256,32,32)
        d4 = self.d4(d3) #shape=(batch_size,512,16,16)
        d5 = self.d5(d4) #shape=(batch_size,512,8,8)
        d6 = self.d6(d5) #shape=(batch_size,512,4,4)
        d7 = self.d7(d6) #shape=(batch_size,512,2,2)
        d8 = self.d8(d7) #shape=(batch_size,512,1,1)
        
        #bottleneck
        b = self.bottleneck(d8) #shape=(batch_size,512,1,1)

        #upsampling
        u1 = self.u1(b, d7) #shape = (batch_size,1024,2,2)
        u2 = self.u2(u1, d6) #shape=(batch_size,512,4,4)+(batch_size,512,4,4)=(batch_size,1024,4,4)
        u3 = self.u3(u2, d5) #shape=(batch_size,512,8,8)+(batch_size,512,8,8)=(batch_size,1024,8,8)
        u4 = self.u4(u3, d4) #shape=(batch_size,512,16,16)+(batch_size,512,16,16)=(batch_size,1024,16,16)
        u5 = self.u5(u4, d3) #shape=(batch_size,256,32,32)+(batch_size,256,32,32)=(batch_size,512,32,32)
        u6 = self.u6(u5, d2) #shape=(batch_size,128,64,64)+(batch_size,128,64,64)=(batch_size,256,64,64)
        u7 = self.u7(u6, d1) #shape=(batch_size,64,128,128)+(batch_size,64,128,128)=(batch_size,128,128,128)
        
        return self.final(u7) #shape=(batch_size,3,256,256) same as input



if __name__ == "__main__":
    # 1. Create a dummy input tensor
    # Format: (Batch Size, Channels, Height, Width)
    # Using 160x160 (divisible by 16)
    x = torch.randn(10,3,512,512)
    
    # 2. Initialize Model
    # Binary segmentation (1 class output)
    model = Unet(in_c=3, out_c=10)
    
    # 3. Forward Pass
    preds = model(x)
    
    print(f"Input Shape:  {x.shape}")
    print(f"Output Shape: {preds.shape}")