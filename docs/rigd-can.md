# Rigd motor command confinement

An agent can issue arbitrary SocketCAN traffic on its trial's two virtual buses.
The proof concerns commands that cross the guarded bridge into emulation or the
motor transport. It covers `rig-fake`, `rig-sim` and the software filter in
`rig-real`. **`rig-direct` bypasses this filter and is outside the theorem.**

## Contract

Every admitted command is a classic extended data frame with eight payload
bytes on bus 0 or 1, addressed to one motor numbered 1 through 7. A simulated
broadcast scan expands into individually checked unicasts. The bridge never
transmits the broadcast itself.

| Kind | Allowed contents |
| --- | --- |
| 0, scan | Eight zero bytes |
| 1, MIT | Five unsigned 16-bit codes. Torque occupies identifier bits 23–8. Position, velocity, kp and kd occupy the payload in big-endian order. |
| 3, enable | Eight zero bytes |
| 4, stop or version | Eight zero bytes or `00 c4 00 00 00 00 00 00` |
| 17, read | Little-endian index from the list below and six zero bytes |
| 18, write | Exactly `05 70 00 00 00 00 00 00`, selecting MIT mode |

For all commands except MIT the reserved byte is zero and the ordinary host
address is `FD`, `FE` or `FF` in hex. Use `FD` for the supplied tasks. The other
two addresses support SDK discovery and control. Setup reads are limited to
the registers the emulator implements, in hex
`3016 3017 302C 7005 700B 7017 7018 7019 701B 701C 7029`. Clients using other
host addresses or requesting other registers must adapt. The real bridge's
own preflight path alone may send reads of `7005` and `7019` with host `FC`.
Neither request contents nor a reply select this path.

The physical wire gate accepts all 16-bit MIT position codes. Simulation checks joint bounds.
With `--motion-limits`, the independent [wire specification](../verification/rigd_can.py)
fixes the integer intervals for every motor. The runtime derives them from joint limits
and the codec, using velocity ±1.05 and the existing caps on kp, kd and
feed-forward torque. These are limits **after quantization**. Earlier checks
in [Guard](../mrrobo/rigd/safety.py) may narrow a request, replace it with a
hold, or reject it. The gate also checks encoded holds before committing
simulator targets. [Episode.transmit](../mrrobo/rigd/runtime.py) checks again
before transmitting to either transport.

## Reproduce the proof

In a CPU development environment with the verification dependencies installed,
run these from the repository root.

```sh
python -m verification.rigd_can
python -m pytest -q tests/test_rigd_can.py tests/test_rigd.py
```

Z3 evaluates the [production predicate](../mrrobo/rigd/wire.py) symbolically
over every 32-bit identifier, 64-bit payload, integer bus and length, and
backend and probe choice. Both motion configurations are checked. A zero extension makes signed bit-vector comparisons
match nonnegative Python values. The checker requires unsatisfiability of
every mismatch with the separate specification, including denial of valid
commands. It also checks the packed identifier and disjoint probe authority.

For any bus, motor and parameter, project the trace onto explicit writes to
that register. Start with an arbitrary value. After every finite prefix the
value is unchanged, except that register `7005` may have become zero. The
checker proves the base and induction step with an arbitrary candidate frame
at each step, independent of controller state or traffic history.

The proof relies on the owner thread selecting the socket role and probe flag,
the guarded calls above mediating all effects, and Python, the frame codec,
SocketCAN and the configured devices preserving their interfaces. Tests
exercise these calls with real byte strings and mock transports, including a
changed policy that the proof must reject. The result describes explicit wire
commands only. Firmware behavior, physical motion, collision avoidance, timing,
availability and host isolation need separate assurance. See the
[hardware precautions](rigd.md#real-rig).

## Direct gateway

For the separate supervised `rig-direct` profile, the checker reads the
identifier masks in [the host script](../scripts/rigd-real.sh) without
running it. Under the [SocketCAN filter
semantics](https://docs.kernel.org/networking/can.html#raw-socket-option-can-raw-filter)
it proves that the ordinary identifier matches of the configured outbound
[`cangw` rules](https://manpages.debian.org/testing/can-utils/cangw.1.en.html)
are exactly extended, non-RTR identifiers of classes 0, 1, 3 and 4.
This is a mask calculation only. It assumes ordinary classic CAN traffic,
the intended interfaces and no additional routes. It does not model kernel
error handling, shell execution or actual gateway installation. Length,
destination motor, payload, physical effects and firmware interpretation
remain unchecked in this profile. In particular, none of the guarded
parameter or motion guarantees above apply to direct trials.
