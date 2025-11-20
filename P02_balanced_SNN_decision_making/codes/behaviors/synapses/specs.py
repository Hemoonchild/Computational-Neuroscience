from conex import *

class RandomConnection(WeightInitializer):
    def __init__(self, *args, mode=None, scale=1, offset=0, function=None, density=1, true_sparsity=True, weight_shape=None, kernel_shape=None, weights=None, prob = 0.8, **kwargs):
        super().__init__(*args, mode=mode, scale=scale, offset=offset, function=function, density=density, true_sparsity=true_sparsity, weight_shape=weight_shape, kernel_shape=kernel_shape, weights=weights, prob = prob, **kwargs)
    
    def initialize(self, synapse):
        self.p = self.parameter("p",0.8)
        super().initialize(synapse)

        synapse.weights[torch.rand(synapse.weights.shape)>self.p] = 0
