from pymonntorch import *
from conex import *
import torch
import matplotlib.pyplot as plt
from behaviors.synapses.specs import RandomConnection
from behaviors.currents.specs import *
import numpy as np

net = Network(tag="net A",behavior=prioritize_behaviors([TimeResolution(dt=1)]))
exc_A = []
inh_A = []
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
            250 : NoisyCurrent(I=4),
            # 250 : PulseWithNoiseInBackground(I=3.1),
            # 250 : NoisyThenLinear(I=4),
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
        3 : RandomConnection(mode="normal(25,0.2)", p=0.8)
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

    exc_A.append(exc_ng)
    inh_A.append(inh_ng)


exc_B = []
inh_B = []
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
            250 : NoisyCurrent(I=4),
            # 250 : NoisyThenLinear(I=4),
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
        3 : RandomConnection(mode="normal(25,0.2)", p=0.8)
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

    exc_B.append(exc_ng)
    inh_B.append(inh_ng)

for i in range(9):
    outEI1 = SynapseGroup(net=net, src=exc_A[i], dst=inh_B[i],behavior=prioritize_behaviors([SynapseInit(), SimpleDendriticInput()]) | {
        3 : RandomConnection(mode="normal(5,0.7)",p=0.1)
    }, tag="Proximal")
    outEI2 = SynapseGroup(net=net, src=exc_B[i], dst=inh_A[i],behavior=prioritize_behaviors([SynapseInit(), SimpleDendriticInput()]) | {
        3 : RandomConnection(mode="normal(5,0.7)",p=0.1)
    }, tag="Proximal")
    outEI3 = SynapseGroup(net=net, src=exc_A[i], dst=inh_B[i+1],behavior=prioritize_behaviors([SynapseInit(), SimpleDendriticInput()]) | {
        3 : RandomConnection(mode="normal(5,0.7)",p=0.1)
    }, tag="Proximal")
    outEI4 = SynapseGroup(net=net, src=exc_B[i], dst=inh_A[i+1],behavior=prioritize_behaviors([SynapseInit(), SimpleDendriticInput()]) | {
        3 : RandomConnection(mode="normal(5,0.7)",p=0.1)
    }, tag="Proximal")

for i in range(1,10):
    outEE = SynapseGroup(net=net, src=exc_A[i-1], dst=exc_A[i], behavior=prioritize_behaviors([SynapseInit(), SimpleDendriticInput()]) | {
        3 : RandomConnection(mode="normal(25,0.7)",p=0.5)
    }, tag="Proximal")
for i in range(1,10):
    outEE = SynapseGroup(net=net, src=exc_B[i-1], dst=exc_B[i], behavior=prioritize_behaviors([SynapseInit(), SimpleDendriticInput()]) | {
        3 : RandomConnection(mode="normal(25,0.7)",p=0.5)
    }, tag="Proximal")


iterations = 200  
net.initialize()
net.simulate_iterations(iterations)

plt.title("I(t)")
plt.ylim(-5,15)
fig, ax = plt.subplots()
ax.plot(exc_A[0]["I",0][:,:1],label="A current")
ax.plot(exc_B[0]["I",0][:,:1],label="B current")
legend = ax.legend(loc=0)
plt.ylim(-5,15)
plt.show()

for i in [0,9]:
    exc_spike = np.array(exc_A[i]["spikes.t"][0])
    inh_spike = np.array(inh_A[i]["spikes.t"][0])
    population_activity = np.zeros(iterations+1)
    itr , counts = np.unique(exc_spike,return_counts=True)
    population_activity[itr] = counts
    itr , counts = np.unique(inh_spike,return_counts=True)
    population_activity[itr] += counts
    plt.subplot(2,1,i%2+1)
    if i==0:
        plt.title("First Balanced Network of A")
    else:
        plt.title("Last Balanced Network of A")
    plt.ylim(0,1.2)
    plt.plot(population_activity/(exc_A[i].size+inh_A[i].size))
plt.suptitle("A(t) - Sequence A")
plt.tight_layout()
plt.show()

for i in [0,9]:
    exc_spike = np.array(exc_B[i]["spikes.t"][0])
    inh_spike = np.array(inh_B[i]["spikes.t"][0])
    population_activity = np.zeros(iterations+1)
    itr , counts = np.unique(exc_spike,return_counts=True)
    population_activity[itr] = counts
    itr , counts = np.unique(inh_spike,return_counts=True)
    population_activity[itr] += counts
    plt.subplot(2,1,i%2+1)
    if i==0:
        plt.title("First Balanced Network of B")
    else:
        plt.title("Last Balanced Network of B")
    plt.ylim(0,1.2)
    plt.plot(population_activity/(exc_B[i].size+inh_B[i].size))
plt.suptitle("A(t) - Sequence B")
plt.tight_layout()
plt.show()
