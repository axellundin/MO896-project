import numpy as np
import os
from settings import *

class ReplayBuffer:
    def __init__(self, size, x_dim, u_dim):
        self.size = size
        self.x_dim = x_dim
        self.u_dim = u_dim
        self.ptr = 0
        self.full = False

        self.x = np.zeros((size, x_dim), dtype=np.float32)
        self.u = np.zeros((size, u_dim), dtype=np.float32)
        self.r = np.zeros((size, 1), dtype=np.float32)
        self.x_next = np.zeros((size, x_dim), dtype=np.float32)
        self.done = np.zeros((size, 1), dtype=np.float32)

    def add(self, x, u, r, x_next, done):
        idx = self.ptr
        # Convert to numpy arrays, handling both numpy arrays and torch tensors
        self.x[idx] = np.asarray(x, dtype=np.float32).flatten()
        self.u[idx] = np.asarray(u, dtype=np.float32).flatten()
        # r and done are scalars, convert to float32
        self.r[idx] = np.float32(r)
        self.x_next[idx] = np.asarray(x_next, dtype=np.float32).flatten()
        self.done[idx] = np.float32(done)

        self.ptr = (self.ptr + 1) % self.size
        if self.ptr == 0:
            self.full = True

    def sample(self, batch_size):
        max_i = self.size if self.full else self.ptr
        idxs = np.random.randint(0, max_i, size=(batch_size,))

        return (
            self.x[idxs],
            self.u[idxs],
            self.r[idxs],
            self.x_next[idxs],
            self.done[idxs]
        )

    def save(self, filename):
        filepath = os.path.join(cache_dir, filename)
        dirname = os.path.dirname(filepath)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        
        np.savez_compressed(
            filepath,
            x=self.x,
            u=self.u,
            r=self.r,
            x_next=self.x_next,
            done=self.done,
            size=self.size,
            x_dim=self.x_dim,
            u_dim=self.u_dim,
            ptr=self.ptr,
            full=self.full
        )

    def load(self, filename):
        try:
            filepath = os.path.join(cache_dir, filename)
            data = np.load(filepath, allow_pickle=False)
            
            # Restore metadata
            self.size = int(data['size'])
            self.x_dim = int(data['x_dim'])
            self.u_dim = int(data['u_dim'])
            self.ptr = int(data['ptr'])
            self.full = bool(data['full'])
            
            # Restore arrays
            self.x = data['x'].astype(np.float32)
            self.u = data['u'].astype(np.float32)
            self.r = data['r'].astype(np.float32)
            self.x_next = data['x_next'].astype(np.float32)
            self.done = data['done'].astype(np.float32)
            
            data.close()
        except Exception: 
            pass

class ReplayBufferWithLogProb:
    def __init__(self, size, x_dim, u_dim):
        self.size = size
        self.x_dim = x_dim
        self.u_dim = u_dim
        self.ptr = 0
        self.full = False

        self.x = np.zeros((size, x_dim), dtype=np.float32)
        self.u = np.zeros((size, u_dim), dtype=np.float32)
        self.u_logprob = np.zeros((size, 1), dtype=np.float32)
        self.r = np.zeros((size, 1), dtype=np.float32)
        self.x_next = np.zeros((size, x_dim), dtype=np.float32)
        self.done = np.zeros((size, 1), dtype=np.float32)

    def add(self, x, u, u_logprob, r, x_next, done):
        idx = self.ptr
        self.x[idx] = np.asarray(x, dtype=np.float32).flatten()
        self.u[idx] = np.asarray(u, dtype=np.float32).flatten()
        self.u_logprob[idx] = np.float32(u_logprob)
        self.r[idx] = np.float32(r)
        self.x_next[idx] = np.asarray(x_next, dtype=np.float32).flatten()
        self.done[idx] = np.float32(done)

        self.ptr = (self.ptr + 1) % self.size
        if self.ptr == 0:
            self.full = True

    def sample(self, batch_size):
        max_i = self.size if self.full else self.ptr
        idxs = np.random.randint(0, max_i, size=(batch_size,))

        return (
            self.x[idxs],
            self.u[idxs],
            self.u_logprob[idxs],
            self.r[idxs],
            self.x_next[idxs],
            self.done[idxs]
        )

    def save(self, filename):
        filepath = os.path.join(cache_dir, filename)
        dirname = os.path.dirname(filepath)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        
        np.savez_compressed(
            filepath,
            x=self.x,
            u=self.u,
            u_logprob=self.u_logprob,
            r=self.r,
            x_next=self.x_next,
            done=self.done,
            size=self.size,
            x_dim=self.x_dim,
            u_dim=self.u_dim,
            ptr=self.ptr,
            full=self.full
        )

    def load(self, filename):
        filepath = os.path.join(cache_dir, filename)
        data = np.load(filepath, allow_pickle=False)
        
        # Restore metadata
        self.size = int(data['size'])
        self.x_dim = int(data['x_dim'])
        self.u_dim = int(data['u_dim'])
        self.ptr = int(data['ptr'])
        self.full = bool(data['full'])
        
        # Restore arrays
        self.x = data['x'].astype(np.float32)
        self.u = data['u'].astype(np.float32)
        self.u_logprob = data['u_logprob'].astype(np.float32)
        self.r = data['r'].astype(np.float32)
        self.x_next = data['x_next'].astype(np.float32)
        self.done = data['done'].astype(np.float32)
        
        data.close()

    