from pymonntorch import *
from conex import *
import torch
import matplotlib.pyplot as plt
from behaviors.synapses.specs import RandomConnection
from behaviors.currents.specs import NoisyCurrent
import numpy as np

net = Network(tag="Balanced", behavior=prioritize_behaviors([TimeResolution(dt=1)]))
exc_ng = NeuronGroup(size=800, net=net,tag="excitatory", behavior=prioritize_behaviors([
    SimpleDendriteStructure(),
    SimpleDendriteComputation(),
    LIF(
        R= 10,
        threshold= -40,
        tau = 10,
        v_reset= -70,
        v_rest= -65,
        init_v = -65
    ),
    SpikeTrace(tau_s=20),
    Fire(),
    NeuronAxon()
]) | {
    # 250 : PulseCurrent(I=9),
    250 : NoisyCurrent(I=2.8),
    600 : Recorder(["v"]),
    601 : EventRecorder(["spikes"],tag="exc"),
    602 : Recorder(["I"])
})

inh_ng = NeuronGroup(tag="inhibitory", net=net, size=200, behavior=prioritize_behaviors([
    SimpleDendriteStructure(),
    SimpleDendriteComputation(),
    LIF(
        R= 10,
        threshold= -40,
        tau = 10,
        v_reset=-70,
        v_rest=-65,
        init_v = -65
    ),
    SpikeTrace(tau_s=20),
    # InherentNoise(scale = 5),
    Fire(),
    NeuronAxon()
]) | {
    # 250 : PulseCurrent(I=0),
    600 : Recorder(["v"]),
    601 : EventRecorder(["spikes"]),
    602 : Recorder(["I"])
})

EE_sg = SynapseGroup(net=net, src=exc_ng, dst=exc_ng, behavior=prioritize_behaviors([
    SynapseInit(),
    SimpleDendriticInput()
]) | {
    3 : RandomConnection(mode="normal(1,0.2)", p=0.2)
}, tag = "Proximal")

EI_sg = SynapseGroup(net=net, src=exc_ng, dst=inh_ng, behavior=prioritize_behaviors([
    SynapseInit(),
    SimpleDendriticInput()
]) | {
    3 : RandomConnection(mode="normal(10,0.3)", p=0.5)
}, tag = "Proximal")

IE_sg = SynapseGroup(net=net, src=inh_ng, dst=exc_ng, behavior=prioritize_behaviors([
    SynapseInit(),
    SimpleDendriticInput()
]) | {
    3 : RandomConnection(mode="normal(-50,15)", p=0.8)
}, tag = "Proximal")

II_sg = SynapseGroup(net=net, src=inh_ng, dst=inh_ng, behavior=prioritize_behaviors([
    SynapseInit(),
    SimpleDendriticInput()
]) | {
    3 : RandomConnection(mode="normal(-12,4)", p=0.3)
}, tag = "Proximal")


iterations = 60
net.initialize()
net.simulate_iterations(iterations)

plt.subplot(3,1,1)
plt.title("I(t)")
plt.plot(net["I",0][:,:1])
plt.ylim(-5,15)
plt.show()

plt.subplot(3,1,2)
plt.title("Spikes")
plt.plot(exc_ng["spikes.t",0],exc_ng["spikes.i",0],'o')
plt.plot(inh_ng["spikes.t",0],inh_ng["spikes.i",0]+800,'o')
plt.show()


exc_spike = np.array(exc_ng["spikes.t"][0])
inh_spike = np.array(inh_ng["spikes.t"][0])
population_activity = np.zeros(iterations+1)
itr , counts = np.unique(exc_spike,return_counts=True)
population_activity[itr] = counts
itr , counts = np.unique(inh_spike,return_counts=True)
population_activity[itr] += counts

plt.subplot(3,1,3)
plt.title("Population Activity")
plt.plot(population_activity/(exc_ng.size+inh_ng.size))
plt.ylim(0,1)
plt.show()