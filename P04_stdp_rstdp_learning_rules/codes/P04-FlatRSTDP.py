from pymonntorch import *
from conex import *
from behavoirs.learning import *
from behavoirs.network import *
import matplotlib.pyplot as plt
from behavoirs.payoff import PayoffUpdate
from behavoirs.metrics import *

ratio = 0.001
T = 1000
per = 40
dec = 5

net = Network(behavior=prioritize_behaviors([
    TimeResolution(dt=1),
    Payoff(initial_payoff=0),
    Dopamine(tau_dopamine=15,initial_dopamine_concentration=0)
    ]) |  {
    342: PayoffUpdate(a_plus=0.4,a_minus=-0.001),
    600 : Recorder(["dopamine"])
    })
src = NeuronGroup(net=net,size=10, behavior=prioritize_behaviors([
    SimpleDendriteStructure(),
    SimpleDendriteComputation(),
    LIF(
        R = 5,
        threshold=-40,
        tau=5,
        v_reset=-70,
        v_rest=-65,
        init_v=-65
    ),
    Fire(),
    NeuronAxon(),
]) | {
    299 : RandomSelection(p=0.5,ratio=ratio,T=T,base=0,period=per),
    600 : Recorder(["v"]),
    601 : EventRecorder(["spikes"]),
    602 : Recorder(["I"])
})

dst = NeuronGroup(net=net,size=2, behavior=prioritize_behaviors([
    SimpleDendriteStructure(),
    SimpleDendriteComputation(),
    LIF(
        R = 5,
        threshold=-40,
        tau=5,
        v_reset=-70,
        v_rest=-65,
        init_v=-65
    ),
    Fire(),
    NeuronAxon(),
    KWTA(k=1)
]) | {
    341 : DecisionMaker(window=dec),
    600 : Recorder(["v"]),
    601 : EventRecorder(["spikes"]),
    602 : Recorder(["I"])
})

syn = SynapseGroup(net=net,src=src,dst=dst,behavior=prioritize_behaviors([
    SynapseInit(),
    SimpleDendriticInput(),
    WeightInitializer(mode="normal(7.5,0.75)"),
    WeightClip(w_min=2,w_max=10)

]) | {
    400: FlatRSTDP(a_plus=0.0005,a_minus=-0.0002,window=dec,tau_c=150,init_c="normal(0,0)"),
    401: CosineSimilarity(),
    402: ConvergenceRate(),
    600: Recorder(["weights"]),
    601: Recorder(["cs"]),
    602: Recorder(["cr"])

}, tag = "Proximal")


net.initialize()
net.simulate_iterations(T)


plt.title("src spikes")
plt.xlabel("time")
plt.ylabel("neurons")
plt.scatter(src["spikes.t",0],src["spikes.i",0])
plt.show()

plt.title("dst spikes")
plt.xlabel("time")
plt.xlim(0,T+5)
plt.ylabel("neurons")
plt.scatter(dst["spikes.t",0],dst["spikes.i",0])
plt.show()


fig, ax = plt.subplots()
weights = syn["weights", 0][:, :, 0] 

for i in range(weights.shape[1]):
    ax.plot(weights[:, i], label=f"weight({i+1},1)")

legend = ax.legend(loc=0)
plt.tight_layout()
plt.show()

fig, ax = plt.subplots()
weights = syn["weights", 0][:, :, 1] 

for i in range(weights.shape[1]):
    ax.plot(weights[:, i], label=f"weight({i+1},2)")

legend = ax.legend(loc=0)
plt.tight_layout()
# ax.legend()
plt.show()


plt.title("Cosine Similarity")
plt.plot(syn["cs",0])
plt.show()


plt.title("Convergence Rate")
plt.plot(syn["cr",0])
plt.show()