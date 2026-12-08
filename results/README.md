# Results figures

The PNGs in this folder visualize the values printed in Table I of the supplied paper PDF. They are **not independently reproduced experiments** and must not be presented as such.

- `paper_reported_metrics.png`: MSE, PSNR, MAE, and reported accuracy for ESRGAN, DnCNN, RCAN, DIP, and MIRNet.
- `psnr_range_check.png`: the PSNR implied by each printed MSE under data ranges 1 and 255, compared with the printed PSNR.

The paper's printed PSNR values match `10 * log10(255^2 / MSE)` to rounding. This verifies internal arithmetic for that assumed range, not dataset provenance, model execution, reference alignment, or the claimed underwater-domain results. The table does not define its accuracy formula.

Regenerate with Python and Matplotlib:

```powershell
python .\results\plot_paper_reported_results.py
```

The plotting script embeds the transcription of Table I so these figures can be regenerated. See [LITERATURE.md](../LITERATURE.md) and [MEMORY.md](../MEMORY.md) for the claim audit and review scope.
