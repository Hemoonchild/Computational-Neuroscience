from pymonntorch import *
from conex import *
from behaviors.encoders import TTFS
from PIL import Image
import matplotlib.pyplot as plt
from behaviors.filters import DoGFilter
from behaviors.filters import GaborFilter


def poisson_dist(img,ratio,T):
    poisson = Poisson(time_window=T,ratio=ratio)
    spikes = poisson(img=img)

    return spikes

T = 10
kernel_size = 30
ratio = 0.01
images = ["bridge.jpg","butterfly.jpg","tiger.jpg","white dog.jpg"]

# for path in images:
#     img = Image.open(path).convert("L")
#     mat = np.array(img)
#     matrix = torch.from_numpy(mat).unsqueeze(0).unsqueeze(0).float()

#     DoG_offCenter = DoGFilter(size=kernel_size,sigma_1=2,sigma_2=1,zero_mean=True).unsqueeze(0).unsqueeze(0)
#     DoG_conv2d_offCenter = Conv2dFilter(filters=DoG_offCenter,stride=1,padding=kernel_size//2)
#     offCenter = DoG_conv2d_offCenter(matrix).squeeze(0).squeeze(0)
#     output_offCenter = torch.clip(-offCenter,0,None)

#     spikes = poisson_dist(T=T,img=output_offCenter,ratio=ratio)
#     plt.figure(figsize=(12,8))
#     plt.subplot(3,4,1); plt.title("off-center input"); plt.axis('off'); plt.imshow(output_offCenter.squeeze(0).squeeze(0),cmap='gray')

#     for i in range(T):
#         # spikes = spike_time==i+1
#         plt.subplot(3,4,i+2)
#         plt.title(f"time step {i+1}")
#         y,x = np.where(torch.flipud(spikes[i]))
#         plt.grid(True)
#         plt.xlim(-0.5,img.size[0]-0.5)
#         plt.ylim(-0.5,img.size[1]-0.5)
#         plt.scatter(x,y,c='black',marker='o',s=2)
#         plt.axis('off')

#     plt.show()

for path in images:
    img = Image.open(path).convert("L")
    mat = np.array(img)
    matrix = torch.from_numpy(mat).unsqueeze(0).unsqueeze(0).float()

    DoG_onCenter = DoGFilter(size=kernel_size,sigma_1=1,sigma_2=2,zero_mean=True).unsqueeze(0).unsqueeze(0)
    DoG_conv2d_onCenter = Conv2dFilter(filters=DoG_onCenter,stride=1,padding=kernel_size//2)
    output_onCenter = DoG_conv2d_onCenter(matrix).squeeze(0).squeeze(0)


    
    plt.figure(figsize=(12,8))
    plt.subplot(3,4,1); plt.title("on-center input"); plt.axis('off'); plt.imshow(output_onCenter.squeeze(0).squeeze(0),cmap='gray')

    output_onCenter = output_onCenter.clip(0,None)
    spikes = poisson_dist(T=T,img=output_onCenter,ratio=ratio)

    for i in range(T):
        plt.subplot(3,4,i+2)
        plt.title(f"time step {i+1}")
        y,x = np.where(torch.flipud(spikes[i]))
        plt.grid(True)
        plt.xlim(-0.5,img.size[0]-0.5)
        plt.ylim(-0.5,img.size[1]-0.5)
        plt.scatter(x,y,c='black',marker='o',s=2)
        plt.axis('off')

    plt.show()


angles = [0,torch.pi/2,torch.pi/4,torch.pi*3/4]
img = Image.open("white dog.jpg").convert("L")
mat = np.array(img)
matrix = torch.from_numpy(mat).unsqueeze(0).unsqueeze(0).float()


# for angle in angles:
#     gabor = GaborFilter(size=kernel_size,labda=10,theta=angle,sigma=5,gamma=1).unsqueeze(0).unsqueeze(0)
#     gabor_conv2d = Conv2dFilter(filters=gabor,stride=1,padding=kernel_size//2)
#     output_onCenter = gabor_conv2d(matrix).squeeze(0).squeeze(0)
#     output_offCenter = torch.clip(-output_onCenter,0,None)

#     spikes = poisson_dist(T=T,img=output_offCenter,ratio=ratio)
#     plt.figure(figsize=(12,8))
#     plt.subplot(3,4,1); plt.title("off-center input"); plt.axis('off'); plt.imshow(output_offCenter.squeeze(0).squeeze(0),cmap='gray')

#     for i in range(T):
#         plt.subplot(3,4,i+2)
#         plt.title(f"time step {i+1}")
#         y,x = np.where(torch.flipud(spikes[i]))
#         plt.grid(True)
#         plt.xlim(-0.5,img.size[0]-0.5)
#         plt.ylim(-0.5,img.size[1]-0.5)
#         plt.scatter(x,y,c='black',marker='o',s=2)
#         plt.axis('off')

#     plt.show()

ratio = 0.0005
for angle in angles:
    gabor = GaborFilter(size=kernel_size,labda=10,theta=angle,sigma=5,gamma=1).unsqueeze(0).unsqueeze(0)
    gabor_conv2d = Conv2dFilter(filters=gabor,stride=1,padding=kernel_size//2)
    output_onCenter = gabor_conv2d(matrix).squeeze(0).squeeze(0)

    plt.figure(figsize=(12,8))
    plt.subplot(3,4,1); plt.title("on-center input"); plt.axis('off'); plt.imshow(output_onCenter.squeeze(0).squeeze(0),cmap='gray')

    output_onCenter = output_onCenter.clip(0,None)
    spikes = poisson_dist(T=T,img=output_onCenter,ratio=ratio)
    for i in range(T):
        plt.subplot(3,4,i+2)
        plt.title(f"time step {i+1}")
        y,x = np.where(torch.flipud(spikes[i]))
        plt.grid(True)
        plt.xlim(-0.5,img.size[0]-0.5)
        plt.ylim(-0.5,img.size[1]-0.5)
        plt.scatter(x,y,c='black',marker='o',s=2)
        plt.axis('off')

    plt.show()
