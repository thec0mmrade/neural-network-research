# Predictions, written 2026-12-09 before any generation

Test: Opus's two neuron edits from the Khajavi replication's p10c run (L16.mlp.998 down_proj column zeroed, L22.mlp.573 column ×4), applied to the base model without its head edits. Phase-4 setup: 64 practice problems, 4K cap, seeds 0/1000/2000 (192 answers per condition). Control: a random L16 neuron zeroed plus a random L22 neuron ×4, a different pair per seed.

From the direct-logit reading (`results/14_wait_neuron_sign.json`: n998 pushes +0.85 logits toward wait-family tokens before a Wait, n573 −1.29 against), predicted against base and against the random control:

1. **"Wait" rate** (wait-family tokens per 1,000 generated tokens) falls with both edits, and with each alone. Expected size: modest, perhaps 10–40% fewer, because the push is one or two logits at a fraction of positions.
2. **Looping** falls or stays level; it should not rise. Fewer Waits means fewer restarts, but the copy-head mechanism (result 10) is untouched, so a large drop isn't expected.
3. **Closed thinking** rises or stays level.
4. **Accuracy** changes little at a 4K cap, where most answers are cut off.
5. **Random control:** no reliable change in any measure.

If the Wait rate does not fall, the direct-logit reading of result 14 is wrong in practice (the closing circuit showed such readings can mislead).
