<p align="center"><img src="assets/banner.svg" alt="WildSense" width="100%"></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-ff8a3d?style=for-the-badge&logo=python&logoColor=0a140f&labelColor=1f2a1a" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-ff8a3d?style=for-the-badge&logo=pytorch&logoColor=0a140f&labelColor=1f2a1a" alt="PyTorch">
  <img src="https://img.shields.io/badge/Raspberry_Pi-8be28f?style=for-the-badge&logo=raspberrypi&logoColor=0a140f&labelColor=1f2a1a" alt="Raspberry Pi">
  <img src="https://img.shields.io/badge/FastAPI-8be28f?style=for-the-badge&logo=fastapi&logoColor=0a140f&labelColor=1f2a1a" alt="FastAPI">
  <img src="https://img.shields.io/badge/License-MIT-ffffff?style=for-the-badge&labelColor=1f2a1a" alt="MIT">
</p>

<p align="center"><img src="assets/stats.svg" alt="WildSense at a glance" width="100%"></p>

<h3 align="center">A modular edge-AI platform that detects wildfire risk conditions on a Raspberry Pi.</h3>

WildSense reads temperature and humidity on a low-power edge node and decides **on the device** whether what it just measured is an unusual fire-risk condition. It then names the kind of event, and it learns from a fleet of peer nodes without any of them shipping raw readings anywhere.

| | |
|---|---|
| **Compute** | Raspberry Pi 3 / 4 / Zero 2 W, or Pi 5 |
| **Sensor** | DHT22 temperature and humidity, three wires, GPIO4 |
| **Detector** | Adaptive statistical baseline, then a 6,500-parameter PyTorch event classifier |
| **Learning** | Federated averaging across peer nodes |
| **No hardware?** | Full synthetic mode. The whole pipeline and test suite run with nothing attached |

---

## No hardcoded temperature

A fixed rule like `if temp > 35: alert` is wrong in both directions. It fires all summer in a desert and stays silent through a real 12 °C excursion in an alpine valley that never reaches 35 °C. WildSense keeps a rolling baseline, an exponentially weighted mean and variance per channel, and flags a reading when it departs from **its own recent history**.

<p align="center"><img src="assets/adaptive-baseline.png" alt="The same detector adapting to a desert node and an alpine node" width="100%"></p>

<sub>Illustrative synthetic traces scored by the shipped <code>EwmaBaseline</code>. The orange line is the fixed 35 °C rule. The green band is what the node has learned is normal.</sub>

Push a node's normal operating point from 20 °C to 28 °C and it fires once at the transition, then goes quiet, because 28 °C is now simply what that place is like. A small classifier then names the event: a sudden heat spike, a sudden humidity drop, or a gradual drying drift. The statistical stage always gates the model, so a missing model file degrades the label, never the detection.

---

## Architecture

```mermaid
flowchart TB
    subgraph edge["Edge node — Raspberry Pi"]
        direction TB
        S["sensors/<br/><b>BaseSensor</b><br/>DHT22Sensor · SyntheticEnvSensor"]
        D["detectors/<br/><b>BaseDetector</b><br/>EWMA baseline → z-score<br/>+ MLP event classifier"]
        C["context/<br/>risk level → polling interval<br/><i>2s high-risk · 60s low-risk</i>"]
        S -- "Reading" --> D
        D -- "Event" --> C
        C -- "interval" --> S
    end

    subgraph fed["federation/ — simulated peer fleet"]
        direction LR
        N1["node-coastal<br/>LocalTrainer"]
        N2["node-arid<br/>LocalTrainer"]
        N3["node-alpine<br/>LocalTrainer"]
        AVG(["FederatedAverager<br/>weighted FedAvg"])
        N1 -- weights --> AVG
        N2 -- weights --> AVG
        N3 -- weights --> AVG
    end

    D -- "Event" --> CL["cloud/<br/>S3 JSON snapshots<br/><i>optional, non-fatal</i>"]
    D -- "Reading + Event" --> DASH["dashboard/<br/>FastAPI + live page"]
    C -- "risk" --> DASH
    AVG -- "averaged weights<br/>hot-swapped into the live detector" --> D
    AVG -- "round metrics" --> DASH

    CFG[["config.yaml<br/>picks which packs are active"]] -.-> S
    CFG -.-> D
    CFG -.-> C
    CFG -.-> fed
```

### Modules

| Module | Responsibility |
|---|---|
| `core/` | Data contracts (`Reading`, `Event`), config loading, the pack registry. Imports nothing from the other modules — the dependency arrow points inward only. |
| `sensors/` | `BaseSensor` + `DHT22Sensor` (GPIO4 via Blinka, retry-hardened) + `DHT22KernelSensor` (same pin via the kernel's IIO driver, for the Pi 5) + `SyntheticEnvSensor` (believable series with injected anomalies). |
| `detectors/` | `BaseDetector` + `EnvAnomalyDetector`: EWMA z-score gate, then a ~6.5K-parameter MLP over a 32-reading window for event type. |
| `federation/` | `LocalTrainer` (fits on a node's own readings) + `FederatedAverager` (sample-weighted FedAvg) + a 3-node concurrent simulation. |
| `cloud/` | S3 event snapshots over a bounded queue. Degrades to local files with one clear log line if credentials are absent. |
| `context/` | Risk level → polling interval, clamped to the sensor's hardware floor. |
| `dashboard/` | FastAPI app serving one live page: temperature and humidity charts, a fire-risk gauge, a scrolling event log. |

### Why it is genuinely modular

`config.yaml` names packs; the pipeline builds them from a registry. `pipeline.py`
never imports a concrete sensor or detector. Adding a thermal-camera pack is:

1. write `sensors/thermal.py` with `@register_sensor("thermal")`
2. add `sensors.thermal` to `packs.discover` in `config.yaml`
3. set `sensor.active: thermal`

No core file changes. There is a test that does exactly this
(`test_a_future_sensor_pack_is_a_config_change_only`) so the claim stays true.

---

## Quick start

```bash
git clone https://github.com/karamh5/WildSense.git
cd WildSense

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Train the event classifier on synthetic sequences (~30 seconds, CPU).
python -m detectors.train

# 2. Run the whole pipeline: sensor -> detector -> federation -> dashboard.
python run.py
```

Then open **<http://127.0.0.1:8000>**.

For a short recording that is guaranteed to contain every event type:

```bash
python run.py --demo --interval 2
```

`--demo` injects a spike, a drop and a drift on a timer, because real weather
does not cooperate with a two-minute screen capture.

### Useful flags

| Flag | Effect |
|---|---|
| `--sensor dht22` | real hardware, Pi 3 / 4 / Zero 2 W (Blinka bit-bang) |
| `--sensor dht22_kernel` | real hardware, Pi 5 (kernel IIO driver) |
| `--interval 2` | pin every risk level to a 2 s poll (still clamped by the sensor floor) |
| `--duration 120` | stop after two minutes |
| `--cycles 500` | stop after 500 read cycles |
| `--no-dashboard` | run headless |
| `--no-federation` | skip the simulated peer fleet |
| `--no-cloud` | skip event snapshotting |
| `--demo` | inject one of each event type on a timer |
| `--log-level DEBUG` | verbose logging |

### Tests

```bash
pytest -q
```

All tests pass with no hardware attached. The DHT22 driver tests inject fake
`board` / `adafruit_dht` modules, so the retry logic is exercised on a laptop —
which is the only practical way to test it, since you cannot ask a real sensor to
fail on demand.

---

---

## Results

All figures are from real runs on synthetic data (Python 3.13, torch 2.13, CPU).

<p align="center"><img src="assets/results.png" alt="Detector recall and federated learning accuracy" width="100%"></p>

| Event classifier | |
|---|---|
| Parameters | 6,500 |
| Validation accuracy | **0.999** on 1,280 held-out windows across 4 climates |
| Per class | none 0.997 · spike 1.000 · drop 1.000 · drift 1.000 |
| Training time | about 10 s on CPU |

| Detector against ground truth (5 seeds, 22,538 quiet samples, 516 injected episodes) | |
|---|---|
| False alarms | **0.18%** of quiet samples |
| Debouncing | **2.8× fewer** false alerts (0.52% → 0.18%) with identical recall |
| Tuning | `drift_z_threshold` 3.5 → 4.0 trades to 0.15% false alarms in one config line |
| Event type, scored across the whole episode | 97% spike · 98% drop · 87% drift |

**Federated learning** with 3 nodes in 3 distinct climates reaches **0.908** global accuracy by round 8 from a random start, and stays in the 0.93 to 0.96 band when seeded from the trained artifact.

---

## Running with the real DHT22

> **Never wired a sensor to a Pi before?** Follow
> [docs/hardware.md](docs/hardware.md) instead — it covers the same ground
> step by step, with physical pin numbers, a copy-paste test script, and
> troubleshooting. About 15 minutes. The summary below assumes you have done
> this sort of thing before.

### Wiring

A 3-wire DHT22 module (with the pull-up resistor already on board):

```
   DHT22 module            Raspberry Pi
   ------------            ---------------------
   VCC  / +      -------->  3V3    (pin 1)
   DATA / OUT    -------->  GPIO4  (pin 7)   = board.D4
   GND  / -      -------->  GND    (pin 6)
```

This is a **one-wire protocol, not I2C**. There is nothing to find with
`i2cdetect` and no address to set. A bare 4-pin DHT22 would need a 10 kΩ pull-up
between VCC and DATA; the 3-wire module already has one.

### Install and run on the Pi

```bash
git clone https://github.com/karamh5/WildSense.git ~/projects/WildSense
cd ~/projects/WildSense
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m detectors.train        # or copy artifacts/ over from your dev machine
```

**On a Pi 3 / Pi 4 / Pi Zero 2 W** — install the hardware drivers (Raspberry Pi
only; they will not build on Windows/macOS), then run:

```bash
pip install adafruit-circuitpython-dht adafruit-blinka
python run.py --sensor dht22
```

**On a Pi 5** — no Python hardware drivers are needed. Enable the kernel's own
DHT driver by adding one line to `/boot/firmware/config.txt`:

```
dtoverlay=dht11,gpiopin=4
```

Reboot, then run:

```bash
python run.py --sensor dht22_kernel
```

The overlay is named `dht11` but covers the DHT22, and `gpiopin=4` is the same
GPIO4 the wiring above already uses — nothing on the board moves.

To view the dashboard from another machine on the network, set
`dashboard.host: 0.0.0.0` in `config.yaml`, then browse to
`http://<pi-address>:8000`.

### Why the Pi 5 needs a different pack

`adafruit_dht` reads this sensor by toggling and timing the GPIO pin from
userspace, microsecond by microsecond. It reaches the pin through Blinka, which
drives the Broadcom GPIO block directly. The Pi 5 moved GPIO onto a separate
RP1 south bridge, so Blinka does not recognise the board and the timing path
never completes — the symptom is `Timed out waiting for PulseIn message`,
regardless of wiring.

`DHT22KernelSensor` sidesteps the problem by not doing the timing in Python at
all. The Linux `dht11` IIO driver, enabled by the device-tree overlay above,
does the bit-banging in kernel space and publishes two files:

```
/sys/bus/iio/devices/iio:device0/in_temp_input             23400  ->  23.4 °C
/sys/bus/iio/devices/iio:device0/in_humidityrelative_input 41200  ->  41.2 %RH
```

Reading two files is the whole driver. It needs no `board`, no Blinka, and no
`gpio` group membership. It also means this pack — unlike the Blinka one — is
testable in full on a laptop: the test suite points it at a directory of fake
sysfs files and exercises discovery, milli-unit scaling and the retry loop for
real, rather than through injected fake modules.

The device number is not stable across boots when other IIO devices are
present, so the pack discovers its device by looking for the one publishing a
humidity channel rather than trusting `iio:device0`.

### Two DHT22 quirks the code handles for you

1. **Reads fail routinely.** The DHT22 is bit-banged with microsecond timing from
   a non-realtime OS, so scheduling jitter corrupts the pulse train often enough
   that `adafruit_dht` raises `RuntimeError` on a large fraction of reads
   (`Checksum did not validate`, `A full buffer was not returned`). This is
   normal, not a fault. `DHT22Sensor` retries with a configurable budget and only
   gives up on the cycle — never on the run. The kernel driver hits the same
   failures and reports them as `OSError`/`EIO`; `DHT22KernelSensor` retries them
   identically.
2. **Reads must be ≥ 2 seconds apart.** The part needs that long to re-sample.
   `BaseSensor.min_interval_s` enforces the gap, `retry_delay_s` applies it
   between retries too, and `PollingPolicy` clamps every risk level against it —
   so no config value and no risk provider can out-run the hardware.

---

## How the pieces work

### Detection: adaptive statistics, then a model

**Stage 1 — should we care at all?** An EWMA mean and variance per channel
(O(1) memory, two floats, which matters on a Pi), at **two timescales**. Each
reading is scored against the baseline *before* it is absorbed, so an anomaly
cannot dilute the baseline it is being judged by. A variance floor
(`temp_min_std`, just above the DHT22's 0.1 °C resolution) stops a very flat
stretch from manufacturing huge z-scores.

Two details here are not decoration — both were added after measuring the
detector fail without them:

- **The baseline update is winsorised.** An observation can move the baseline by
  at most `clip_z` standard deviations, while the *reported* z-score is left
  untouched. Without this, one 10 °C spike puts a `diff²` term of 100 into the
  variance recursion, inflating the standard deviation by an order of magnitude
  for a hundred-plus samples — during which the detector is blind to everything
  that follows. Measured: temperature std went to 4.19 on a stream whose true
  noise is 0.2, and three consecutive injected anomalies went undetected.
- **There is a slow baseline as well as a fast one.** A single fast EWMA is
  structurally incapable of seeing a gradual drift, because it is built to
  *follow* its input — it absorbs the ramp and every individual z-score stays
  near zero. Measured: a 31-sample humidity ramp produced z-scores under 1.0 for
  its entire duration. The slow baseline (~500-sample memory vs ~39) is what
  makes the `drift` class detectable at all.
- **Detections are debounced.** An ongoing condition is one event, not one per
  reading — the slow baseline stays displaced for hundreds of samples after a
  real drift, so without a refractory period a single episode emitted a
  detection, and an S3 snapshot, on every cycle (36 events for 4 real episodes
  in one 230-second run). A long-running condition still re-reports on a timer
  rather than going silent.

**Stage 2 — what kind of event, and how sure?** A 4-class MLP over the last 32
readings. Features are standardised *within the window*, so the model sees the
**shape** of recent history rather than absolute values. That is what makes it
climate-agnostic — a model trained on desert nodes transfers to alpine ones — and
it is also what makes federated averaging across dissimilar nodes coherent. Two
extra magnitude features keep it from being blind to amplitude.

Exported to TorchScript so edge inference needs no dependency beyond torch.

### Federation: real FedAvg, simulated deployment

Only one physical node exists, so the peers are simulated. What is simulated is
the *deployment*, not the learning. Each node has its own sensor, its own climate,
its own accumulated readings, its own model copy, and trains concurrently in its
own worker thread. Each round:

1. every node adopts the current global weights
2. every node pulls fresh readings from its own sensor  *(concurrent)*
3. every node runs a few local epochs on its own buffer  *(concurrent)*
4. every node submits `(weights, sample count)` to the averager
5. the coordinator merges by sample-weighted FedAvg and scores the result on a
   held-out set spanning **all** climates

Step 5 is the number worth watching: the shared model getting better at climates
no single node ever saw is the only reason to federate at all. Readings never
leave a node — only weights move.

The averaged weights are hot-swapped into the live detector, so the fleet's
learning actually improves the node that is detecting, rather than training in a
vacuum beside it.

### Contextual adaptation

A risk provider (mocked external feed — a real deployment would call a
fire-danger API or a satellite hotspot service) produces a risk level; the
polling policy turns it into an interval. High risk polls at the DHT22's 2 s
floor, low risk backs off to 60 s. On a solar-powered node that difference is the
difference between surviving the night and not.

The event-feedback half of the provider is genuinely closed-loop: detections
raise the risk, the raised risk shortens the interval, the shorter interval
produces more readings. Only the ambient forecast is fake.

### Cloud sync

Optional and non-fatal by design. A field node that dies because an S3 bucket was
misconfigured is worse than one that quietly keeps detecting. Uploads go through
a bounded queue drained by a daemon thread, so a stalled network never blocks the
sensor loop. With no bucket or no credentials, WildSense logs one clear line and
writes snapshots to `events/` locally instead.

Credentials are **never** read from `config.yaml` — boto3 resolves them from the
environment, so nothing secret can be committed by accident.

---

## Configuration

`config.yaml` is the single control surface. The keys that matter most:

```yaml
sensor:
  active: synthetic         # or dht22 (Pi 3/4/Zero 2 W) or dht22_kernel (Pi 5)

detector:
  packs:
    env_anomaly:
      alpha: 0.05              # fast EWMA forgetting factor (~39-sample memory)
      z_threshold: 3.5         # deviations from the FAST baseline -> spike/drop
      drift_z_threshold: 3.5   # deviations from the SLOW baseline -> drift
      slow_alpha_ratio: 0.08   # slow baseline = alpha * this (~500 samples)
      clip_z: 4.0              # cap on how far one reading may move a baseline
      warmup_samples: 40       # no detections before this many readings

context:
  intervals:                # seconds per risk level; clamped by the sensor floor
    low: 60.0
    extreme: 2.0

federation:
  enabled: true
  round_interval_s: 20.0
```

---

---

## Project layout

```
WildSense/
├── config.yaml        which packs are active
├── run.py             entry point
├── pipeline.py        the loop that wires everything together
├── core/              contracts, config, registry, logging
├── sensors/           base, dht22, dht22_kernel, synthetic
├── detectors/         base, baseline, model, train, env_anomaly
├── federation/        local_trainer, averager, simulation
├── cloud/             s3_sync
├── context/           risk
├── dashboard/         FastAPI app and live page
├── tests/             pytest suite, no hardware required
├── docs/              hardware.md, website.md
└── assets/            README images
```

Generated at runtime and git-ignored: `artifacts/` (trained model and TorchScript export) and `events/` (local snapshot fallback).

## License

MIT. See [LICENSE](LICENSE).
