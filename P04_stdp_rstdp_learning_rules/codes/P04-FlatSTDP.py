from pymonntorch import *
from conex import *
from behavoirs.learning import *
from behavoirs.encoders import PoissonDist
from behavoirs.network import *
import matplotlib.pyplot as plt
from behavoirs.metrics import *


ratio = 0.01
T = 200

net = Network(behavior=prioritize_behaviors([TimeResolution(dt=1)]))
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
    NeuronAxon()
]) | {
    299 : RandomSelection(p=0.5,ratio=ratio,T=T,base=0),
    # 300 : PoissonDist(T=T,ratio=ratio),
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
    NeuronAxon()
]) | {
    600 : Recorder(["v"]),
    601 : EventRecorder(["spikes"]),
    602 : Recorder(["I"])
})

syn = SynapseGroup(net=net,src=src,dst=dst,behavior=prioritize_behaviors([
    SynapseInit(),
    SimpleDendriticInput(),
    WeightInitializer(mode="normal(2,0.5)"),
    # WeightClip(w_min=0,w_max=5)
]) | {
    401: CosineSimilarity(),
    402: ConvergenceRate(),
    400: FlatSTDP(a_plus=0.05,a_minus=-0.05,window=5),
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

# print(dst["spikes"])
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