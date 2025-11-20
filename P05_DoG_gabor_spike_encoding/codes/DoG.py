from pymonntorch import *
from conex import *
import matplotlib.pyplot as plt
from PIL import Image
from filters import *

images = ["bridge.png","butterfly.jpg","tiger.jpg","white dog.jpg"]
kernel_sizes = [5,15,30]
maxk = max(kernel_sizes)
sizes = 3
count = 1

for path in images:
    img = Image.open(path).convert("L")
    mat = np.array(img)
    matrix = torch.from_numpy(mat).unsqueeze(0).unsqueeze(0).float()
    count = 1
    for size in kernel_sizes:
        DoG_onCenter = DoGFilter(size=size,sigma_1=1,sigma_2=2,zero_mean=True).unsqueeze(0).unsqueeze(0)
        DoG_conv2d_onCenter = Conv2dFilter(filters=DoG_onCenter,stride=1,padding=size//2)
        output_onCenter = DoG_conv2d_onCenter(matrix).squeeze(0).squeeze(0)

        DoG_offCenter = DoGFilter(size=size,sigma_1=2,sigma_2=1,zero_mean=True).unsqueeze(0).unsqueeze(0)
        DoG_conv2d_offCenter = Conv2dFilter(filters=DoG_offCenter,stride=1,padding=size//2)
        offCenter = DoG_conv2d_offCenter(matrix).squeeze(0).squeeze(0)
        output_offCenter = torch.clip(-offCenter,0,None)

        plt.subplot(sizes,4,count)
        plt.imshow(img,cmap='gray')
        if count==1:
            plt.title("input")
        plt.axis('off')
        count+=1

        plt.subplot(sizes,4,count)
        plt.imshow(DoG_onCenter.squeeze(0).squeeze(0),cmap='gray')
        # plt.xlim(0,maxk)
        # plt.ylim(0,maxk)
        if count==2:
            plt.title("DoG filter")
        plt.axis('off')
        count+=1

        plt.subplot(sizes,4,count)
        plt.imshow(output_onCenter,cmap='gray')
        if count==3:
            plt.title("output(on-center)")
        plt.axis('off')
        count+=1

        plt.subplot(sizes,4,count)
        plt.imshow(output_offCenter,cmap='gray')
        if count==4:
            plt.title("output(off-center)")
        plt.axis('off')
        count+=1

    plt.tight_layout()
    plt.show()

        



