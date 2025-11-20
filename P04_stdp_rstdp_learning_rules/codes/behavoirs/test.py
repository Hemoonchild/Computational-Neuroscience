import torch

# Parameters
w = 3  # time window
n_neurons = 10  # number of neurons

# Initialize spike matrix: each row is one neuron's spike train
spike_matrix = torch.zeros((n_neurons, 0), dtype=torch.int32)
print(spike_matrix)

for t in range(5):  # simulate 20 time steps
    # Example spike vector at current time (random 0s and 1s)
    spike_vector = torch.randint(0, 2, (n_neurons,), dtype=torch.int32).unsqueeze(1)  # shape [n_neurons, 1]
    
    # Append the new spike column
    spike_matrix = torch.cat((spike_matrix, spike_vector), dim=1)  # concat along time axis
    
    # Trim to the last `w` time steps
    if spike_matrix.shape[1] > w:
        spike_matrix = spike_matrix[:, 1:]  # remove first column (oldest time step)
    
    print(f"Time {t}:")
    print(spike_matrix)
    print("-----")
