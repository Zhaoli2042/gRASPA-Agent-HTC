# BUGFIX: shared-memory layout collision in `SwapMove`

The original HTC code ran correctly on Zhao's development box (RTX 3090, NVIDIA HPC SDK 22.5) but produced wrong results, NaN positions, or segfaults on every other machine — including newer HPC SDK installations on the same 3090. This document walks through the diagnosis and the one-line fix.

## Symptom

End-of-simulation, the program crashes inside the post-run sanity check:

```
Thread 1 "nvc_main.x" received signal SIGSEGV, Segmentation fault.
0x0000000000416f41 in CPU_Calculate_Total_Energy at main.cpp:365
365     VDW(Host_Atoms.ForceField[TypeA * FFsize + TypeB], rr_dot, 1.0, result);
  #1 Process_Output at write_data.h:273
  #2 main at main.cpp:854
```

`compute-sanitizer --tool memcheck` reports **zero CUDA errors**. The crash is on the host, but it's reading state that came back from the GPU.

## Diagnostic chain

### 1. Bounds-check the indexing

Wrapping the OOB site to log inputs:

```
[DBG] BAD TypeA=-1062245538 at compi=1 i=0 (FFsize=4)
```

The first adsorbate atom's `Type` is `-1062245538` — pure garbage. Adsorbate atom types should be small remapped indices in `[0, 4)` after `Eliminate_Unused_PseudoAtoms`.

### 2. Locate the corruption

Round-tripping right after `cudaMemcpy(... HostToDevice)`:

```
[DBG] sys 0: Template_Type[1] (Molsize=3) before copy: 3 2 3
[DBG] sys 0: device Type[NFW..NFW+7] after copy: 3 2 3 0 0 0 0 0
```

Correct on the device immediately after upload.

Reading the same range after the first `SwapMove` kernel returns:

```
[DBG] after SwapMove iter 0: TotalAdsorbateMolecules=1
[DBG] device Type[NFW..NFW+11] = -1062245538 -1066184594 -1069130933 0 0 0 0 0 0 0 0 0
[DBG] device pos[NFW..NFW+3]   = (-4545.782, 5010.529, -2022.801) ...
```

So the kernel **inserted one molecule and wrote garbage** at the new slot. Position is wildly outside the ~40 Å MFI cell. One insertion was accepted out of 85 attempts.

### 3. Find the write

Greping every write to `Sim.Type[...]` in the kernel turns up exactly one:

```cpp
// AcceptInsertion, VDW_Coulomb.cuh
Sim.Type[AtomLocation + i] = share_New[i].Type;
```

So `share_New[i].Type` was already garbage at the moment of the write. Adding a device-side `printf` inside `AcceptInsertion` confirmed it:

```
[KDBG] AcceptInsertion#1: SelectedMolecule=1 AtomLocation=2304 Molsize=3
[KDBG]   share_New[0]: pos=(-4545.782,5010.529,-2022.801)
                       charge=1313.771 MolID=4024923930 Type=-1062245538
[KDBG]   Sim.Type[NFW+0]=3 (was) ; Sim.Type at dest before write=3
```

The clincher: **every field** of `share_New[0]` was garbage — `pos`, `charge`, `MolID`, and `Type`. If only `Type` had been wrong, struct alignment or signed-vs-unsigned would have been the obvious suspect. With the whole 40-byte struct corrupted, what we're seeing is a wholesale overwrite of the shared-memory range.

### 4. Find the wholesale-overwriter

`share_New[i]` is only written inside `if(thread == 0)` blocks via `PrepareInsertionPositions` et al., so concurrent threads weren't racing on it.

The only **wholesale parallel write to shared memory** anywhere in `SwapMove` is the reduction setup:

```cpp
sdata[thread] = dE;   // line 647
```

128 threads × 8 bytes each = exactly 1024 contiguous bytes written in parallel.

### 5. Confirm with addresses

`sdata` is declared `extern __shared__ double sdata[]`; `share_New` and the other Monte-Carlo bookkeeping are declared as static `__shared__` variables in the same kernel. Printing the addresses at the top of the kernel:

```
&sdata[0]      = 0x...000000     ← extern __shared__
&share_New[0]  = 0x...000010     ← 16 bytes (= sdata[2]) into the dynamic region
&TotalE        = 0x...0001a0
&Newsize       = 0x...0001aa
&Overlap       = 0x...0001b0
```

`sdata[0..127]` covers bytes 0..1023. `share_New[0..9]` covers bytes 16..415. `TotalE`, `Newsize`, `Overlap`, and friends sit between bytes 416 and 432. **Every static `__shared__` variable in the kernel sits inside the address range that 128 threads stomp on every cycle.**

### 6. The order of disaster

Per step inside `SwapMove`:

1. Thread 0 writes `share_New[]` with the proposed move's positions and types (via `PrepareInsertionPositions`).
2. All 128 threads compute VDW energies and write `sdata[thread] = dE`, **clobbering `share_New`, `Newsize`, `TotalE`, etc.**
3. `Parallel_Reduction(sdata)` writes more into the same range.
4. Thread 0 calls `Judge_the_move`, which calls `AcceptInsertion`, which **reads the now-garbage `share_New`** and copies it into `Sim.pos`, `Sim.charge`, `Sim.Type`, `Sim.MolID`.

After enough steps, an "accepted" insertion lands at the new-molecule slot with random pos / charge / type — which is why `CPU_Calculate_Total_Energy` later indexes off the end of `ForceField`.

## Why the original setup hid the bug

CUDA's specification places all `extern __shared__` arrays at the same base address, but the location of *static* `__shared__` variables relative to that base is **implementation-defined**. NVIDIA HPC SDK 22.5 happened to place the static variables in a region that didn't overlap the dynamic `sdata`. HPC SDK ≥ 23.x changed the layout so they alias starting at offset 0. The code was always undefined behavior — it just got lucky on Zhao's development box.

## The fix

In `src/VDW_Coulomb.cuh`, change the dynamic shared array into a static one of fixed size, and drop the (silently-ignored, hence UB) initializers on the other `__shared__` declarations:

```diff
- extern __shared__ double sdata[];
+ __shared__ double sdata[128];
  ...
- __shared__ unsigned short Newsize = 0;
- __shared__ unsigned short Oldsize = 0;
- __shared__ bool   Overlap = false;
- __shared__ double TotalE = 0.0;
- __shared__ bool   Accept  = false;
- __shared__ unsigned short offset = 0;
- __shared__ unsigned short totaloffset = 0;
+ __shared__ unsigned short Newsize;
+ __shared__ unsigned short Oldsize;
+ __shared__ bool   Overlap;
+ __shared__ double TotalE;
+ __shared__ bool   Accept;
+ __shared__ unsigned short offset;
+ __shared__ unsigned short totaloffset;
  ...
  if(thread == 0) {
    Sims[block].totalvec = (Sims[block].kmax.x + 1) * ...;
    Sims[block].cycle = 0;
+   TotalE = 0.0;
  }
```

And in `src/main.cpp`, drop the dynamic shared-memory argument from the launch:

```diff
- SwapMove<<<NBlock, NThread, NThread * sizeof(double)>>>(Sims, device_E, runcycle);
+ SwapMove<<<NBlock, NThread>>>(Sims, device_E, runcycle);
```

After this, all the static `__shared__` variables get their own non-overlapping space, and the 1024-byte reduction lives in its own.

## Result

20,000 production cycles for CO2 in MFI at 298 K, 1 bar finish in ~5 s on an RTX 4090 with loading converging to **~70 molecules/cell** and a GPU-vs-CPU energy drift of **1.27 K out of -326,886 K** (≈ 4 × 10⁻⁶ relative).

## Other latent issues spotted in passing (not fixed)

These didn't block the bug above but are worth flagging for anyone touching this code:

- **`SelectMove` ignores user-configured move probabilities.** The dispatch uses hard-coded 0.34 / 0.5 splits instead of `TranslationProbability` / `SwapProbability` from `simulation.input`.
- **`AcceptDeletion` only swaps `pos`**, not `charge` / `Type` / `MolID`. Fine for single-component rigid adsorbates like CO2; broken for mixtures.
- `__shared__` initializers in CUDA are silently ignored at runtime — every `__shared__ T name = value;` in this codebase was UB. Fixed in the patch above for `SwapMove`; the same pattern may appear elsewhere.
