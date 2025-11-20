from pymonntorch import *
from conex import *
import torch
from izhikevich import Izhikevich
import matplotlib.pyplot as plt
from constant_current import ConstantCurrent
from pulse_current import PulsCurrent
from linear_current import LinearCurrent
from inhibition_current import InhibitionCurrent
from Resonator_curr import ResonatorCurrent

net = Network(behavior=prioritize_behaviors([TimeResolution(dt = 1)]))
ng = NeuronGroup(net=net, size=25, behavior=prioritize_behaviors([
    SimpleDendriteStructure(),
    SimpleDendriteComputation(),
    Fire(),
    NeuronAxon()
]) | {
    # 250 : ConstantCurrent(I = 5),
    # 250 : PulsCurrent(I=1),
    # 250 : LinearCurrent(slope=0.1),
    # 250 : InhibitionCurrent(I=-10,range= (20,60)),
    250 : ResonatorCurrent(I=0.1),
    260 : Izhikevich(
        a = 0.1,
        b = 0.26,
        c = -65,
        d = 2,
        v_reset = 30,
        v_init = -65
    ),
    338 : Recorder(["v"]),
    339: Recorder(["I"])
})

net.initialize()
net.simulate_iterations(200)

plt.plot(net["v",0])
plt.xlabel("Time")
plt.ylabel("Membrane Potential")
plt.title("Resonator")
plt.show()


plt.plot(net["I",0])
plt.ylabel("I(t)")
plt.title("Resonatur current")
plt.ylim(-1,6)
plt.show()

