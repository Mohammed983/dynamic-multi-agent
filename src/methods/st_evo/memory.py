"""Training-only trajectory admission; evaluation retrieval never mutates memory."""
import math
import torch


class TrajectoryMemory:
    def __init__(self, capacity=20, items=None):
        if type(capacity) is not int or capacity < 1:
            raise ValueError('Memory capacity must be positive.')
        self.capacity, self.items = capacity, list(items or [])
        if len(self.items) > capacity:
            raise ValueError('Memory exceeds capacity.')

    @staticmethod
    def retention(item):
        return (1 + math.log(item['access_count'] + 1)) / (item['tokens'] * abs(item['uncertainty']) + 1e-6)

    def retrieve(self, key):
        if not self.items:
            return None
        # Match torch.topk tie behavior; no popularity mutation, matching copied cache execution.
        index = torch.topk(torch.stack([x['key'] for x in self.items]) @ key, 1).indices.item()
        return self.items[index]['latents']

    def admit(self, key, latents, tokens, uncertainty, *, split, correct, source_id):
        if split != 'train':
            raise ValueError('Only training trajectories can enter ST-EVO memory.')
        if not correct:
            return
        if (type(tokens) is not int or tokens < 0 or not math.isfinite(uncertainty) or uncertainty < 0
                or not torch.isfinite(key).all() or any(not torch.isfinite(x).all() for x in latents)):
            raise ValueError('Invalid training trajectory.')
        item = dict(key=key.detach().clone(), latents=[x.detach().clone() for x in latents],
                    tokens=tokens, uncertainty=uncertainty, access_count=0, source_id=source_id)
        if len(self.items) < self.capacity:
            self.items.append(item)
        else:
            i = min(range(len(self.items)), key=lambda j: self.retention(self.items[j]))
            if self.retention(item) > self.retention(self.items[i]):
                self.items[i] = item
