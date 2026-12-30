import argparse
import numpy as np
import torch
import torch.nn as nn
import h5py # library for reading binary files
import torch.optim as optim

'''
Transposed convolution -> the inverse convolution from [H, W] input we get [2H, 2W]
we have C1 channels and want to get C2 channels - so we will have C2 filters and and for 
each pixel we apply the kernel and from [p] -> we get [[w11.p, w12.p], [w21.p, w22.p]]
and if we want from 32 to get 16 channels - for each of the 16th filters we sum the p values
for the previous 32 channels and the sum we multiply it by the kernel
'''
def ConvTranspose(matrix, kernel):
    # matrix - [N, C, H, W], kernel - [C, C1, 2, 2], the same shapes as in nn.ConvTranspose2d with stride=2
    N, C, H, W = matrix.shape
    C1 = kernel.shape[1]
    new_matrix = np.zeros([N, C1, 2*H, 2*W])
    for n in range(N):
        for i in range(H):
            for j in range(W):
                # each input channel multiplies its own kernel and we sum over the input channels
                block = np.tensordot(matrix[n, :, i, j], kernel, axes=1) # [C1, 2, 2]
                new_matrix[n, :, 2*i:2*i+2, 2*j:2*j+2] = block
    return new_matrix

''' 
U-Net architecture to capture also the finer details
but also capture the big picture - we can test two architectures
one with skip connections and one without
'''
# First model - without skip connections
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=3, padding=1),
            nn.ReLU(),        
            nn.AvgPool2d(kernel_size=2),
        
            nn.Conv2d(6, 4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2)
                )
        
    def forward(self, x):
        return self.encoder(x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear',align_corners=True),        
            nn.Conv2d(4, 6, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear',align_corners=True), 
            nn.Conv2d(6, 1, kernel_size=3, padding=1), # one channel - the depth
            nn.ReLU()
                )
        
    def forward(self, x):
        return self.decoder(x)

class DepthNet1(nn.Module):
    def __init__(self, encoder : nn.Module, decoder : nn.Module):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        
    def forward(self, x):
        out = self.encoder(x)
        out = self.decoder(out)
        return out


# Second model - a smaller network, the skip connections are switched off
class DepthNet2(nn.Module):
    def __init__(self):
        super().__init__()
        
        # ENCODER PART
        self.conv1 = nn.Conv2d(3, 6, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()      
        self.avg1 = nn.AvgPool2d(kernel_size=2)
                
        self.conv2 = nn.Conv2d(6, 4, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.avg2 = nn.AvgPool2d(kernel_size=2)

        # DECODER PART
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear',align_corners=True)      
        self.conv3 = nn.Conv2d(4, 6, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear',align_corners=True)
        self.conv4 = nn.Conv2d(6, 1, kernel_size=3, padding=1)
        self.relu4 = nn.ReLU()

    def forward(self, x):
        out1 = self.relu1(self.conv1(x))
        out2 = self.relu2(self.conv2(self.avg1(out1)))

        # the skip connections would be here
        out3 = self.up1(self.avg2(out2)) # + out2
        out = self.up2(self.relu3(self.conv3(out3))) # + out1
        out = self.relu4(self.conv4(out))
        
        return out
'''
We use U-Net architecture to keep the smallest details - it is often used to combine the information from the 
big picture/from the previous encoder layers/ and combine it with the decoded information which has smaller spatial resolution
so to the net will know not only the finer details from the bottleneck, but also the borders and the textures of objects from
the high spatial resolution - and when we concat them - we preserve the textures and add the finer details

'''
class DepthNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder block 1
        self.encoder1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU()
        )
        
        self.pool1 = nn.MaxPool2d(kernel_size=2)

        # Encoder block 2
        self.encoder2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU()
        )

        self.pool2 = nn.MaxPool2d(kernel_size=2)
        
        # Bottleneck - where the resolution is the lowest
        self.bottle = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU()
            )
        
        # Decoder block 1
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU()
            )

        # Decoder block 2
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        '''
        We use ConvTranspose because the weights are modifying during the training, so to upsmaple with 
        the best accuracy but if we use just Upsample function - it uses interpolatoin formula which is fixed 
        and it does not change during the process
        '''
        # the kernel size is 2 - we have a kernel 2x2 - because we want from H, W we want to get 2H, 2W -> we increase the size two times
        # we have stride - 2 so to iterate through each block 2x2 block - so the stride gives us the offset between the different blocks
        # if we have stride = 2 - means put the multiplied by weights block after two positions, otherwise if the stride was one the  blocks would be combined
        
        self.dec2 = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU()
            )
        self.final = nn.Conv2d(32, 1, 3, padding=1)

    def forward(self, x):
        out1 = self.encoder1(x)
        out2 = self.pool1(out1)
        out2 = self.encoder2(out2)

        out3 = self.pool2(out2)
        out3 = self.bottle(out3)

        out = torch.cat([self.up1(out3), out2], dim=1)
        # we concat by the first dimension because we want to combine the information from the encoders 
        # with the upscaled information from the decoders - and we just combine them in the channel dimension
        out = self.dec1(out)
        out = torch.cat([self.up2(out), out1], dim=1)
        '''
        Here we concat the output of the decoder with the encoder part before
        the max pooling because we want the dimensions of H, W to match Conv -> H, W -> max_pooler -> H/2, W/2 .... -> upscale with convTranspose -> H, w
        so we would want toconcat it with the output after the Conv before the Maxpooling and after that we apply 
        '''
        out = self.dec2(out)
        final = self.final(out)
        return final

def train_model(model: nn.Module, file_path, model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with h5py.File(file_path, "r") as f:
        images = torch.from_numpy(f['images'][:]).float() # [:] - means get all the data from the file
        depths = torch.from_numpy(f['depths'][:]).float()

        depths = depths.unsqueeze(1) # means add one dimension on the first index from [N,W,H] -> we get [N,1,W,H] - h5py reverses the MATLAB dimensions
                                    # so the output size will match the ConvLayer output which is [N,C,H,W] just the depth
                                    # map will have one channel

    # we also need to normalize the images if they are bigger than 1 -> to make the calculations easier
    if images.max() > 1:
        images = images / 255.0

    # model = DepthNet() # upload the model to the cuda
    model.to(device)
    model.train() # we put the model in training mode

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001) 
    # Adam optimizer uses mt - momentum and vt, so mt tells us the direction of change[past gradients] and vt tells us the speed of change 

    for epoch in range(50):
        total_loss = 0.0
        for x, y in zip(images, depths):
            x = x.unsqueeze(0).to(device) # we add one dimension to match the [N,C,H,W] input for Conv Layers
            y = y.unsqueeze(0).to(device) # and add the data to the device
            
            optimizer.zero_grad()
            y1 = model(x)
            loss = criterion(y, y1)
            loss.backward() # it calculates all the gradients
            optimizer.step() # it then updates the weights using Adam optimizer
            
            total_loss += loss.item()

            all_photos = len(images)
        print(f"Epoch {epoch + 1}: {(total_loss/all_photos):.3f}")
    torch.save(model, model_path)

# training: python models.py nyu_depth_v2_labeled.mat new_model.pt
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DepthNet on NYU Depth V2")
    parser.add_argument("dataset", help="path to nyu_depth_v2_labeled.mat")
    parser.add_argument("model_path", help="where to save the trained model")
    args = parser.parse_args()
    train_model(DepthNet(), args.dataset, args.model_path)
