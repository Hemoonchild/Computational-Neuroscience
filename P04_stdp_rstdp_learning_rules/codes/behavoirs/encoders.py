from pymonntorch import *
from conex import *
import math

class TTFS(Behavior):

    def initialize(self,neurons):
        self.T = self.parameter("T",default=None)
        self.img = self.parameter("img",default=None)

        epsilon = 1e-4
        self.spike_time = 1/(self.img+epsilon+1)
        maxm = torch.max(self.spike_time)

        self.spike_time *= (self.T/maxm)
        self.spike_time = torch.round(self.spike_time)

    def forward(self,neurons):
        itr = neurons.network.iteration

        spikes = self.spike_time==itr
        neurons.v[spikes.view(-1)] = 0 

def normal(x, mu, sigma):
    return np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))

class RepresentingNumbers(Behavior):
    def initialize(self,neurons):
        self.T = self.parameter("T",default=None)
        self.N = self.parameter("N",default=None)
        self.sigma = self.parameter("sigma",default=None)

        self.spike_time = [(normal(self.N,i,self.sigma)) for i in range(10)]
        self.spike_time = torch.tensor(self.spike_time)
        self.spike_time[self.spike_time < 0.1] = 0

        temp = torch.tensor([1/i if i>0 else 0 for i in self.spike_time])
        self.spike_time = temp

        maxm = torch.max(self.spike_time)
        self.spike_time *= (self.T/maxm)
        self.spike_time = torch.round(self.spike_time)

    def forward(self,neurons):
        itr = neurons.network.iteration

        spikes = self.spike_time==itr
        neurons.v[spikes] = 0


class PoissonDist(Behavior):
    def initialize(self,neurons):
        self.T = self.parameter("T",default=None)
        self.img = self.parameter("img",default=None)
        self.ratio = self.parameter("ratio",default=None)
        self.poisson = Poisson(time_window=self.T,ratio=self.ratio)
        self.spikes = self.poisson(img=self.img)


    def forward(self,neurons):
        itr = neurons.network.iteration-1
        neurons.v[self.spikes[itr].view(-1)]  = 0
