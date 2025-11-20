from pymonntorch import *
from conex import *
import matplotlib.pyplot as plt
from PIL import Image
from behavoirs.encoders import RepresentingNumbers
from behavoirs.encoders import normal

number = 4.7
T = 100
sigma = 1
net = Network(tag="net",behavior=prioritize_behaviors([TimeResolution(dt=1)]))
ng = NeuronGroup(size=10, net=net, behavior=prioritize_behaviors([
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
    300 : RepresentingNumbers(T=T,N=number,sigma=sigma),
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
plt.ylim(-1,10)
plt.scatter(ng["spikes.t",0],ng["spikes.i",0])
plt.show()

x = np.linspace(-5, 15, 1000)

for i in range(10):
    plt.plot(x, normal(x, i, sigma=sigma)) 
plt.xlim(-5,15)   
plt.ylabel("normal(x) with mean=i and std="+str(sigma))
plt.xlabel("x")
plt.show()