import copy
from .wavenet import wavenet

class wavenet_fish(wavenet):
    def reset_weights(self, weights):
        self.load_state_dict(copy.deepcopy(weights))