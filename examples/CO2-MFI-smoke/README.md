# CO2 in MFI — smoke test

Single-framework GCMC for CO2 adsorption in silicalite-1 (MFI) at 298 K, 1 bar.
Mainly here to verify a correctly-built `nvc_main.x`.

## Run

```
./run.sh
```

(or, equivalently, `../../src/nvc_main.x` from this directory.)

## Expected output

About 5 seconds on an RTX 4090. The terminal ends with something like:

```
System 0, Temperature: 298.00000, Pressure: 100000.00000, Loading 80
Cycle: 4000, BlockSize: 800, Average: 66.47875, Errorbar: 1.17822
Cycle: 4000, BlockSize: 800, Average: 67.00000, Errorbar: 0.00000
Cycle: 4000, BlockSize: 800, Average: 69.83000, Errorbar: 2.93162
Cycle: 4000, BlockSize: 800, Average: 74.04250, Errorbar: 2.10542
Cycle: 4000, BlockSize: 800, Average: 77.48750, Errorbar: 2.77477
Overall: Average: 70.96775, ErrorBar: 8.44511
GPU Took ~5 secs
```

So ~71 ± 8 CO2 per cell — the right equilibrium loading at this state point.

Detailed per-block move statistics and a CPU-vs-GPU energy drift check land in
`Result/MFI-2x2x2-P1/System_0_298.00K_100000.00Pa/output.txt`. The drift
should be sub-kJ/mol (≈ 4×10⁻⁶ relative).

## Files

| File | Source |
| --- | --- |
| `simulation.input` | Stripped-down version of the original HTC `simulation.input` |
| `CO2.def` | Original HTC snapshot (TraPPE CO2) |
| `pseudo_atoms.def`, `force_field_mixing_rules.def` | Original HTC snapshot (UFF) |
| `mof_dir/MFI-2x2x2-P1.cif` | [snurr-group/gRASPA](https://github.com/snurr-group/gRASPA), `Examples/CO2-MFI/`. MIT-licensed. |
