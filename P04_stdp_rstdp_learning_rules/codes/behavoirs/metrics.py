from pymonntorch import *
from conex import *
import torch.nn.functional as F

class CosineSimilarity(Behavior):
    def initialize(self, synapse):
        super().initialize(synapse)


    def forward(self,synapse):
        cs = F.cosine_similarity(synapse.weights[:,0].unsqueeze(0),synapse.weights[:,1].unsqueeze(0)).item()
        synapse.cs = torch.tensor([cs])

class ConvergenceRate(Behavior):
    def initialize(self, synapse):
        super().initialize(synapse)
        self.n  = synapse.weights.numel()

    def forward(self,synapse):
        weights = (synapse.weights - torch.min(synapse.weights))/(torch.max(synapse.weights)-torch.min(synapse.weights))
        sum = torch.sum(weights)
        # for i in range(synapse.src.size):
        #     for j in range(synapse.dst.size):
        #         w = synapse.weights[i][j]
        #         sum += w*(1-w)

        synapse.cr = torch.tensor([sum/self.n])