from pymonntorch import *
from conex import *

class LinearCurrent(Behavior):
    def initialize(self,neurons):
        self.slope = self.parameter("slope",None,required=True)
        neurons.I = neurons.vector(0)
    
    def forward(self,neurons):
        if neurons.network.iteration >= 10:
            neurons.I = neurons.vector(neurons.network.iteration*self.slope)
