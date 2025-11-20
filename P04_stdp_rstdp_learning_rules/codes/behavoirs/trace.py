from pymonntorch import *
from conex import *


class PreSpikeCatcher(Behavior):
    """
    Get the spikes from pre synaptic neuron group and set as src_spike attribute for the synapse group.

    Note: Axon should be added to pre synaptice neuron group
    """
    initialize_last = True

    def initialize(self, synapse):
        synapse.pre_spike = synapse.src.axon.get_spike(synapse.src, synapse.src_delay)

    def forward(self, synapse):
        synapse.pre_spike = synapse.src.axon.get_spike(synapse.src, synapse.src_delay)


class PostSpikeCatcher(Behavior):
    """
    Get the spikes from post synaptic neuron group and set as dst_spike attribute for the synapse group.

    Note: Axon should be added to post synaptice neuron group
    """
    initialize_last = True

    def initialize(self, synapse):
        synapse.post_spike = synapse.dst.axon.get_spike(synapse.dst, synapse.dst_delay)

    def forward(self, synapse):
        synapse.post_spike = synapse.dst.axon.get_spike(synapse.dst, synapse.dst_delay)
        # print(synapse.post_spike)


class PreTrace(Behavior):
    """
    Calculates the pre synaptic spike trace.

    Note : should be placed after spike catcher behavior.

    Args:
        tau_s (float): decay term for spike trace. The default is None.
        spike_scale (float): the increase effect of spikes on the trace.
    """

    def __init__(self, tau_s, *args, spike_scale=1.0, **kwargs):
        super().__init__(*args, tau_s=tau_s, spike_scale=spike_scale, **kwargs)

    def initialize(self, synapse):
        """
        Sets the trace attribute for the neural population.
        """
        self.tau_s = self.parameter("tau_s", None, required=True)
        self.spike_scale = self.parameter("spike_scale", 1.0)
        synapse.pre_trace = synapse.src.vector(0.0)

        # print("hello world!")

    def forward(self, synapse):
        """
        Calculates the spike trace of each neuron by adding current spike and decaying the trace so far.
        """
        synapse.pre_trace += synapse.pre_spike * self.spike_scale
        synapse.pre_trace -= (synapse.pre_trace / self.tau_s) * synapse.network.dt


class PostTrace(Behavior):
    """
    Calculates the post synaptic spike trace.

    Note : should be placed after spike catcher behavior.

    Args:
        tau_s (float): decay term for spike trace. The default is None.
        spike_scale (float): the increase effect of spikes on the trace.
    """

    def __init__(self, tau_s, *args, spike_scale=1.0, **kwargs):
        super().__init__(*args, tau_s=tau_s, spike_scale=spike_scale, **kwargs)

    def initialize(self, synapse):
        """
        Sets the trace attribute for the neural population.
        """
        self.tau_s = self.parameter("tau_s", None, required=True)
        self.spike_scale = self.parameter("spike_scale", 1.0)
        synapse.post_trace = synapse.dst.vector(0.0)

    def forward(self, synapse):
        """
        Calculates the spike trace of each neuron by adding current spike and decaying the trace so far.
        """
        synapse.post_trace += synapse.post_spike * self.spike_scale
        synapse.post_trace -= (synapse.post_trace / self.tau_s) * synapse.network.dt



class DoublePreTrace(Behavior):
    """
    Calculates the pre synaptic spike trace.

    Note : should be placed after spike catcher behavior.

    Args:
        tau_s (float): decay term for spike trace. The default is None.
        spike_scale (float): the increase effect of spikes on the trace.
    """

    def __init__(self, tau_s1,tau_s2, *args, spike_scale1=1.0, **kwargs):
        super().__init__(*args, tau_s1=tau_s1, tau_s2=tau_s2, spike_scale1=spike_scale1, **kwargs)

    def initialize(self, synapse):
        """
        Sets the trace attribute for the neural population.
        """
        self.tau_s1 = self.parameter("tau_s1", None, required=True)
        self.spike_scale1 = self.parameter("spike_scale1", 1.0)

        self.tau_s2 = self.parameter("tau_s2", None, required=True)
        self.spike_scale2 = self.parameter("spike_scale2", 1.0)

        synapse.pre_trace1 = synapse.src.vector(0.0)
        synapse.pre_trace2 = synapse.src.vector(0.0)

        # print("hello world!")

    def forward(self, synapse):
        """
        Calculates the spike trace of each neuron by adding current spike and decaying the trace so far.
        """
        synapse.last_pre_tr1 = synapse.pre_trace1
        synapse.last_pre_tr2 = synapse.pre_trace2 

        synapse.pre_trace1 += synapse.pre_spike * self.spike_scale1
        synapse.pre_trace1 -= (synapse.pre_trace1 / self.tau_s1) * synapse.network.dt

        synapse.pre_trace2 += synapse.pre_spike * self.spike_scale2
        synapse.pre_trace2 -= (synapse.pre_trace2 / self.tau_s2) * synapse.network.dt



class DoublePostTrace(Behavior):
    # def __init__(self, tau_s, *args, spike_scale=1.0, **kwargs):
    #     super().__init__(*args, tau_s=tau_s, spike_scale=spike_scale, **kwargs)

    def initialize(self, synapse):
        """
        Sets the trace attribute for the neural population.
        """
        self.tau_s1 = self.parameter("tau_s1", None, required=True)
        self.spike_scale1 = self.parameter("spike_scale1", 1.0)
        self.tau_s2 = self.parameter("tau_s2", None, required=True)
        self.spike_scale2 = self.parameter("spike_scale2", 1.0)
        synapse.post_trace1 = synapse.dst.vector(0.0)
        synapse.post_trace2 = synapse.dst.vector(0.0)

    def forward(self, synapse):
        """
        Calculates the spike trace of each neuron by adding current spike and decaying the trace so far.
        """
        # print(synapse.dst.network.iteration)
        synapse.last_post_tr1 = synapse.post_trace1
        synapse.last_post_tr2 = synapse.post_trace2

        synapse.post_trace1 += synapse.post_spike * self.spike_scale1
        synapse.post_trace1 -= (synapse.post_trace1 / self.tau_s1) * synapse.network.dt
        # print(synapse.post_trace1)

        synapse.post_trace2 += synapse.post_spike * self.spike_scale2
        synapse.post_trace2 -= (synapse.post_trace2 / self.tau_s2) * synapse.network.dt
        # print(synapse.post_trace2)
        # print("\n")

        