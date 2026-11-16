"""Valid-element counts for globally normalized ARPG objectives under DDP."""
import torch


def arpg_loss_counts(future_validity,decoded_validity,latent_dim):
    token_validity=future_validity.bool().any(-1)
    action_validity=decoded_validity.bool()
    return torch.stack((token_validity.sum()*latent_dim,action_validity.sum(),
        (action_validity[:,1:] & action_validity[:,:-1]).sum())).float()


def arpg_loss_scales(local_counts,global_counts,world):
    values=world*local_counts/global_counts.clamp_min(1)
    return dict(flow=values[0],repa=values[0],decode=values[1],smooth=values[2])
