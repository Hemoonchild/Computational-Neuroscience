from conex import *
from pymonntorch import *

class InhibitionCurrent(Behavior):
    def initialize(self,neurons):
        self.current = self.parameter("I",None,required=True)
        self.r = self.parameter("range",None,required=True)
        neurons.I = neurons.vector(0)
        
    def forward(self,neurons):
        if neurons.network.iteration>=self.r[0] and neurons.network.iteration<=self.r[1]:
            neurons.I = neurons.vector(self.current)
