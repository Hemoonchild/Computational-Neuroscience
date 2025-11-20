from pymonntorch import *
from conex import *
import matplotlib.pyplot as plt
from PIL import Image
from behaviors.filters import *
import cv2
import torch.nn

img = Image.open("5.png").convert("L")
mat = np.array(img)
matrix = torch.from_numpy(mat).unsqueeze(0).unsqueeze(0).float()
print(matrix.shape)


kernel_size = 5
dog = DoGFilter(kernel_size,2,4).unsqueeze(0).unsqueeze(0)
print(dog.shape)


conv = torch.nn.Conv2d(in_channels=1,out_channels=1,kernel_size=5,padding="same",bias=False)
conv.weight = torch.nn.Parameter(dog)

output = conv(matrix)

print(output)
output_np = output.detach().numpy()
plt.imshow(output_np)
