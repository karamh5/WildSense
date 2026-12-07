<p align="center"><img src="assets/banner.svg" alt="WILDSENSE" width="100%"></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-8be28f?style=for-the-badge&logo=python&logoColor=0b0d10&labelColor=14181d" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-8be28f?style=for-the-badge&logo=pytorch&logoColor=0b0d10&labelColor=14181d" alt="PyTorch">
  <img src="https://img.shields.io/badge/Raspberry_Pi-8be28f?style=for-the-badge&logo=raspberrypi&logoColor=0b0d10&labelColor=14181d" alt="Raspberry Pi">
  <img src="https://img.shields.io/badge/FastAPI-8be28f?style=for-the-badge&logo=fastapi&logoColor=0b0d10&labelColor=14181d" alt="FastAPI">
</p>

<h3 align="center">An edge node that decides on the device whether what it just measured is a fire-risk condition.</h3>

<p align="center"><img src="assets/adaptive-baseline.png" alt="The same detector adapting to a desert node and an alpine node" width="100%"></p>

WildSense reads temperature and humidity on a low-power node and flags a reading when it departs from **that place's own recent history**, not from a fixed threshold. A small classifier then names the event, and peer nodes learn from each other without sharing raw readings.

## What makes it different

- **No hardcoded temperature.** A desert node and an alpine node each learn what normal means for them.
- **Decides on the device.** Detection and labelling run on the Pi. A missing model file degrades the label, never the detection.
- **Federated by design.** Nodes share model updates, not sensor data.
- **Works with no hardware.** A full synthetic mode runs the whole pipeline and test suite with nothing attached.

## See it

<p align="center"><img src="assets/results.png" alt="WildSense detection results" width="100%"></p>

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m detectors.train        # train the event classifier on synthetic data
python run.py --demo             # sensor -> detector -> federation -> dashboard
```

Open <http://127.0.0.1:8000>. To run on real hardware, see [`docs/hardware.md`](docs/hardware.md).

## Go deeper

[Full technical README](DETAILS.md) · [Hardware guide](docs/hardware.md)

MIT licensed.
