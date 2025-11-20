from pymonntorch import *
from conex import *
import torch
from izhikevich import Izhikevich
import matplotlib.pyplot as plt
from constant_current import ConstantCurrent

F = []
I = []
for i in range(0,50,5):
    net = Network(behavior=prioritize_behaviors([TimeResolution(dt = 1)]))
    ng = NeuronGroup(net=net, size=1, behavior=prioritize_behaviors([
        SimpleDendriteStructure(),
        SimpleDendriteComputation(),
        Fire(),
        NeuronAxon()
    ]) | {
        250 : ConstantCurrent(I = i),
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
    net.simulate_iterations(100)

    I.append(i)
    F.append(net["spikes.t"][0].size(0))
    
print(net["spikes"])
plt.plot(I,F)
plt.xlabel("I(t)")
plt.ylabel("Frequency")
plt.show()
