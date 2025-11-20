from pymonntorch import *
from conex import *
import torch
from izhikevich import Izhikevich
import matplotlib.pyplot as plt
from noisy_current import NoisyCurrent

net = Network(behavior=prioritize_behaviors([TimeResolution(dt = 1)]))
ng = NeuronGroup(net=net, size=1, behavior=prioritize_behaviors([
    SimpleDendriteStructure(),
    SimpleDendriteComputation(),
    Fire(),
    NeuronAxon()
]) | {
    250 : NoisyCurrent(I = 15),
    260 : Izhikevich(
        a = 0.02,
        b = 0.2,
        c = -65,
        d = 8,
        v_reset = 30,
        v_init = -65
    ),
    600 : Recorder(["v"]),
    601 : Recorder(["I"])
})

net.initialize()
net.simulate_iterations(100)

plt.plot(net["v",0])
plt.xlabel("Time")
plt.ylabel("Membrane Potential")
plt.title("RS - Low noise")
plt.show()


plt.plot(net["I",0])
plt.ylabel("I(t)")
plt.title("Current with Low Noise ")
plt.ylim(-10,50)
plt.show()

