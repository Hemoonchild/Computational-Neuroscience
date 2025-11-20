from pymonntorch import *
from conex import *
import torch

class Izhikevich(Behavior):

    def initialize(self,neurons):
        neurons.a = self.parameter("a",0.02)
        neurons.b = self.parameter("b",0.2)
        neurons.c = self.parameter("c",-65)
        neurons.d = self.parameter("d",2)
        neurons.v_reset = self.parameter("v_reset",30)
        neurons.v_init = self.parameter("v_init",-65)

        neurons.v = neurons.vector(mode = neurons.v_init)
        neurons.u = neurons.vector(mode = neurons.b*neurons.v_init)

        neurons.spikes = (neurons.v >= neurons.v_reset)
        
        neurons.spiking_neuron = self

    def Fire(self,neurons):
        neurons.spikes = (neurons.v >= neurons.v_reset)
        neurons.v[neurons.spikes] = neurons.c
        neurons.u[neurons.spikes] += neurons.d
    
    def _du(self,neurons):
        return neurons.network.dt * neurons.a * (neurons.b * neurons.v - neurons.u)
    
    def _dv(self,neurons):
        return neurons.network.dt * (0.04*neurons.v*neurons.v + 5*neurons.v +140 -neurons.u + neurons.I)
        
    def forward(self,neurons):
        dv = self._dv(neurons)
        du = self._du(neurons)
        neurons.v += dv
        neurons.u += du
