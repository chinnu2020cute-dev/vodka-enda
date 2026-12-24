# XeSS frame generation: pacing report, short-frame warning, test switches

**Why:** XeSS 3x, 4x and 6x are already here (`xeunlock.rs`, `xepacing.rs`), but a log cannot say how evenly the
pictures arrive, or that fewer arrive than were asked for. Ideas from HJY-hajiyang/VDL-FSR v0.6.1 (GPL-3.0).

## What it does

- **Report:** the `XeFG pacing:` line, every 5 s above 2x, says the median, 95th percentile and longest gap between
  pictures, the share on time (within 0.5 ms), pictures generated of those expected, and each slot's error.
- **Warning:** said once per multiplier when 180 presents in a row show fewer pictures than the multiplier.
- **Test switches**, all defaulting to today's pacing: `LARP_XESS_FG_SCHED=0` (wall clock instead of Intel's
  scheduler), `LARP_XESS_FG_DEADLINE_SHIFT=-3..3` (slots) and `LARP_XESS_FG_STALL_GAP=0` (stalls count as frames).

## Not in it

- No change to the pacing itself, and 2x stays untouched.
- Not VDL-FSR's XeSS upscaler (no neural rendering step) or its frame generation pause being off by default.

## Approaches

1. **Chosen:** a module of its own (`fgstats.rs`) behind a lock, fed by the present hook. Testable without a card.
2. Copy VDL-FSR's code as it is. Rejected: its hook writes the present thread's state from the title's own present
   too, it reports 2x against an old target, and its warning's count is cleared every 5 s, so it cannot fire below
   36 presents a second.
