from conex import *
from pymonntorch import *

class ConstantCurrent(Behavior):
    def initialize(self,neurons):
        self.constant_current = self.parameter("I",None,required=True)
        neurons.I = neurons.vector(0)
        
    def forward(self,neurons):
        if neurons.network.iteration >= 25:
            neurons.I = neurons.vector(self.constant_current)
