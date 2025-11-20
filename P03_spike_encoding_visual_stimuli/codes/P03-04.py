from pymonntorch import *
from conex import *
import matplotlib.pyplot as plt
from PIL import Image
from behavoirs.encoders import PoissonDist

img = Image.open("horizontal.jpg").convert('L')
mat = np.array(img)
matrix = torch.from_numpy(mat)
T = 100
ratio = 0.001
print(matrix)
print(torch.sort(matrix.view(-1),descending=True))
net = Network(tag="net",behavior=prioritize_behaviors([TimeResolution(dt=1)]))
ng = NeuronGroup(size=matrix.numel(), net=net, behavior=prioritize_behaviors([
    SimpleDendriteStructure(),
    SimpleDendriteComputation(),
    LIF(
        R= 10,
        threshold= -40,
        tau = 5,
        v_reset=-70,
        v_rest=-65,
        init_v = -65
    ),
    Fire(),
    NeuronAxon()
]) | {
    300 : PoissonDist(T=T,img=matrix,ratio=ratio),
    600 : Recorder(["v"]),
    601 : EventRecorder(["spikes"]),
    602 : Recorder(["I"])
})

itr = T
net.initialize()
net.simulate_iterations(itr)

plt.title("Spikes Raster Plot")
plt.xlabel("time")
plt.ylabel("neurons")
plt.scatter(ng["spikes.t",0],ng["spikes.i",0])
plt.show()