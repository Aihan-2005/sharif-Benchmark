# Recommended experiment order

1. **Environment smoke test**: clone upstream at pinned commit, install Fairseq, import `SHubertModel`.
2. **Feature audit**: inspect at least 20 videos; confirm four shapes, finite values, timestamps and consistent frame indexing.
3. **Signer split**: assign signer-disjoint train/valid/test before fitting K-means.
4. **Manifest smoke test**: create short windows from a few training videos and validate the five-column TSV.
5. **K-means pilot**: fit four 256-centroid MiniBatchKMeans models on training frames only.
6. **Pseudo-label audit**: verify one label per frame, range `[0,255]`, no empty/constant stream.
7. **SHuBERT smoke training**: 10 updates, one GPU, small `max_tokens`. Confirm loss is finite and checkpoint is written.
8. **Local pilot**: 10k updates as a starting budget; monitor loss, GPU memory, throughput and cluster usage.
9. **Compare scratch vs continued pretraining**: only if a compatible full Fairseq checkpoint is available; log both as different initializations.
10. **Downstream translation**: build VTT JSONL and train a separate decoder/translation head after the pretraining pipeline is stable.

The paper trained on approximately 1,000 hours of ASL. A 50-hour Persian dataset is a different scale and language domain; report it as adaptation/low-resource experimentation rather than exact reproduction.
