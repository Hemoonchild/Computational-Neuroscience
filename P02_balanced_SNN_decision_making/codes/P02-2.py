from pymonntorch import *
from conex import *
import torch
import matplotlib.pyplot as plt
from behaviors.synapses.specs import RandomConnection
from behaviors.currents.specs import NoisyCurrent
from behaviors.currents.specs import PulseWithNoiseInBackground
import numpy as np


net = Network(tag="Decision Making",behavior=prioritize_behaviors([TimeResolution(dt=1)]))
exc_ngs = []
inh_ngs = []
for i in range(10):
    if i==0:
        exc_ng = NeuronGroup(size=800, net=net,tag="excitatory", behavior=prioritize_behaviors([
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
            Fire(),
            NeuronAxon()
        ]) | {
            # 250 : PulseCurrent(I=9),
            250 : NoisyCurrent(I=2.5),
            # 250 : PulseWithNoiseInBackground(I=3.1),
            601 : EventRecorder(["spikes"],tag="exc"),
            602 : Recorder(["I"])
        })
    else:
        exc_ng = NeuronGroup(size=800, net=net,tag="excitatory", behavior=prioritize_behaviors([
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
            Fire(),
            NeuronAxon()
        ]) | {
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
        Fire(),
        NeuronAxon()
    ]) | {
        601 : EventRecorder(["spikes"]),
        602 : Recorder(["I"])
    })

    EE_sg = SynapseGroup(net=net, src=exc_ng, dst=exc_ng, behavior=prioritize_behaviors([SynapseInit(), SimpleDendriticInput()]) | {
        3 : RandomConnection(mode="normal(25,0.2)", p=0.7)
    }, tag = "Proximal")

    EI_sg = SynapseGroup(net=net, src=exc_ng, dst=inh_ng, behavior=prioritize_behaviors([SynapseInit(), SimpleDendriticInput()]) | {
        3 : RandomConnection(mode="normal(10,0.3)", p=0.5)
    }, tag = "Proximal")

    IE_sg = SynapseGroup(net=net, src=inh_ng, dst=exc_ng, behavior=prioritize_behaviors([SynapseInit(), SimpleDendriticInput()]) | {
        3 : RandomConnection(mode="normal(-100,15)", p=0.8)
    }, tag = "Proximal")

    II_sg = SynapseGroup(net=net, src=inh_ng, dst=inh_ng, behavior=prioritize_behaviors([SynapseInit(), SimpleDendriticInput()]) | {
        3 : RandomConnection(mode="normal(-12,4)", p=0.3)
    }, tag = "Proximal")

    exc_ngs.append(exc_ng)
    inh_ngs.append(inh_ng)

for i in range(1,10):
    outEE = SynapseGroup(net=net, src=exc_ngs[i-1], dst=exc_ngs[i], behavior=prioritize_behaviors([SynapseInit(), SimpleDendriticInput()]) | {
        3 : RandomConnection(mode="normal(25,0.7)",p=0.1)
    }, tag="Proximal")


iterations = 250
net.initialize()
net.simulate_iterations(iterations)

plt.title("I(t)")
plt.plot(net["I",0][:,:1])
plt.ylim(-5,15)
plt.show()

for i in range(10):
    plt.subplot(5,2,i+1)
    plt.plot(exc_ngs[i]["spikes.t",0],exc_ngs[i]["spikes.i",0],'o')
    plt.plot(inh_ngs[i]["spikes.t",0],inh_ngs[i]["spikes.i",0]+800,'o')
    plt.xlim(0,iterations)
plt.suptitle("Spikes-t")
plt.tight_layout()
plt.show()



for i in range(10):
    exc_spike = np.array(exc_ngs[i]["spikes.t"][0])
    inh_spike = np.array(inh_ngs[i]["spikes.t"][0])
    population_activity = np.zeros(iterations+1)
    itr , counts = np.unique(exc_spike,return_counts=True)
    population_activity[itr] = counts
    itr , counts = np.unique(inh_spike,return_counts=True)
    population_activity[itr] += counts
    plt.subplot(5,2,i+1)
    plt.ylim(0,1.2)
    plt.plot(population_activity/(exc_ngs[i].size+inh_ngs[i].size))

plt.suptitle("A(t)")
plt.tight_layout()
plt.show()


for i in range(10):
    exc_spike = np.array(exc_ngs[i]["spikes.t"][0])
    inh_spike = np.array(inh_ngs[i]["spikes.t"][0])
    population_activity = np.zeros(iterations+1)
    itr , counts = np.unique(exc_spike,return_counts=True)
    population_activity[itr] = counts
    itr , counts = np.unique(inh_spike,return_counts=True)
    population_activity[itr] += counts
    plt.ylim(0,1.2)
    plt.plot(population_activity/(exc_ngs[i].size+inh_ngs[i].size))

plt.suptitle("All in One(Balanced Network Activities Based on Time)")
plt.show()

