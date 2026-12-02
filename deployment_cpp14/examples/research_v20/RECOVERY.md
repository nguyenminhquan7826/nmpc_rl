# Reconstruct the v20 evaluation initialization

Original branch commit: b03e8027482b9460c756c674149959d56dd839fd.

Each critic_adapt_seed0_source.npz is the exact Git blob at
nmpc_casadi/eval_heldout_v20/<route>/seed_0/critic_adapt/checkpoint_after.npz.
Do not pass those files directly as original training checkpoints.
Critic-only updates do not mutate Actor; all eight compressed actor NPY
members were checked byte-for-byte equal across the four saved archives.
The final Critic P differs and must not be reused. The reconstruction tool
validates metadata and tensor equality, restores the initial P and resets heads.
This is an evaluation initialization, not recovery of original frozen bytes,
trained output heads, training optimizer or original trained Critic.
