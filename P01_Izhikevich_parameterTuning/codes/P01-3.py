from pymonntorch import *
from conex import *
import torch
from izhikevich import Izhikevich
import matplotlib.pyplot as plt
from constant_current import ConstantCurrent

net = Network(behavior=prioritize_behaviors([TimeResolution(dt = 1)]))
ng = NeuronGroup(net=net, size=1, behavior=prioritize_behaviors([
    SimpleDendriteStructure(),
    SimpleDendriteComputation(),
    Fire(),
    NeuronAxon()
]) | {
    250 : ConstantCurrent(I = 10),
    260 : Izhikevich(
        a = 0.02,
        b = 0.2,
        c = -65,
        d = 8,
        v_reset = 30,
        v_init = -65
    ),
    338 : Recorder(["v"]),
    339: Recorder(["I"]),
    337: EventRecorder(["spikes"])
})

net.initialize()
net.simulate_iterations(200)

plt.plot(net["v",0])
plt.xlabel("Time")
plt.ylabel("Membrane Potential")
plt.title("RS")
plt.show()

plt.plot(net["I",0])
plt.ylabel("I(t)")
plt.title("RS Current")
plt.show()

plt.scatter(net["spikes.i",0], net["spikes.t",0])
plt.show()

print("number of spikes:",net["spikes.t"])
