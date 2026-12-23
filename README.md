# Breathing Stone · HumanBrainDT

**An industrial-design and software research prototype exploring multisensory feedback for everyday stress regulation.**

![Research prototype](https://img.shields.io/badge/status-research%20prototype-83d3c0) ![Public model](https://img.shields.io/badge/public%20model-10%20regions-blue) ![Runtime channels](https://img.shields.io/badge/runtime-12%20exported%20channels-blueviolet) ![Python](https://img.shields.io/badge/Python-NumPy-3776AB)

This repository pairs a simplified brain-network simulator with an ESP32-oriented software bridge. It is part of an independent product-design study by Peiyi Gu, inspired by the open-source [CHIMERA](https://github.com/caparison1234/chimera) project.

> **Research prototype — not a medical device.** The simulation uses abstract model parameters and synthetic inputs, not an individually measured brain. It does not diagnose anxiety, predict clinical outcomes, or establish that the proposed device is effective or safe. Hardware assembly and end-to-end device validation are still pending.

<p align="center">
  <img src="docs/media/breathing-stone-design.jpg" alt="CAD rendering of the translucent lattice Breathing Stone concept with yellow-green internal components" width="720">
</p>
<p align="center"><em>Breathing Stone enclosure and internal arrangement — original CAD concept render, October 2026. Not a photo of an assembled prototype.</em></p>

## Project overview

Breathing Stone investigates how a hand-held object might support sensory self-regulation through pressure, thermal sensation and rhythmic feedback. The work connects human-centered design, physical prototyping and computational visualization rather than treating a simulation as proof of therapeutic benefit.

| Workstream | Current state |
| --- | --- |
| Physical design | Form and material studies; scan-to-CAD iterations; lattice enclosure and internal-layout concept |
| Electronics | PCB layout study and planned sensor/actuator integration |
| HumanBrainDT | Simplified region-based LIF (leaky integrate-and-fire) simulation; synthetic text-input experiments |
| Software bridge | ESP32-oriented sensor-to-model/feedback data interface and synthetic demo; physical integration pending |
| Evaluation | Five-stage HRV comparison protocol designed; participant outcomes and clinical efficacy not established here |

## Design process

<table>
<tr>
<td width="56%" valign="top">
<img src="docs/media/scan-reconstruction.jpg" alt="Six views of an early polygon mesh from scan reconstruction"><br>
<strong>01 / Form exploration</strong><br>
Early scan-registration and mesh-reconstruction study. This low-poly reconstruction was an intermediate experiment, not the production shell.
</td>
<td width="44%" valign="top">
<img src="docs/media/pcb-layout-study.jpg" alt="Circular 29 mm PCB layout study with ESP32 component positions and signal-group legend"><br>
<strong>02 / Electronics integration</strong><br>
Circular PCB top-layer layout study, from the December hardware handoff. Design documentation, not assembled board validation.
</td>
</tr>
</table>

The hardware design study considers structure, grip, sensor routing and packaging together with the software architecture. The CAD, board layout and experiment plan are separate design artifacts; they do not establish an operational device.

## Software architecture

![Software architecture showing the synthetic model flow and proposed ESP32 integration](docs/media/software-architecture.png)

The software translates example stimuli into channels, routes them through randomized but structured model regions, and reports simulated firing, conduction paths and abstract state scores. The bridge is intended to connect sensor readings such as contact, temperature or grip to the simulation. Any generated feedback values require independent engineering and safety verification before being used with hardware.

## Results / reproducible demonstration

![Regional spike-count outputs for danger, deep pressure and breathing text examples](docs/media/simulation-smoke-test.png)

<p align="center">
  <img src="docs/media/simulation-cases.gif" alt="Animated comparison of three separate synthetic stimulus case snapshots" width="760">
</p>

A repeatable smoke-test procedure initializes a fresh model for each of three text inputs and runs 200 simulation steps per case. The displayed values are outputs from one actual software run; they may vary on repeated initialization. The GIF switches between independent case snapshots, not a time series or a device recording.

In this run, the model reported the amygdala, parietal cortex and frontal cortex as the dominant regions for `danger`, `deep pressure` and `breathing` respectively. These are behaviors of the implemented routing and network model, not demonstrated human neurological responses. The charts contain no participant data.

## Version and execution status

The checked public snapshot is commit [d030596](https://github.com/peiyigu97-ops/breathing-stone-brain/tree/d03059615b4a5f2dfb95d149959d33dd16a5d6b4) (reviewed 23 December 2026).

| Model revision | Evidence and scope |
| --- | --- |
| Public nested source | 10 modeled regions, 690 model neurons. The source declares 20 sensory channels initially, but a later duplicate definition replaces the exported list with 12 at runtime. The chart uses this publicly available behavior. |
| Expanded research version | A separate 16-region / 28-channel model exists in local committed development history. It is not the current public runnable implementation and should not be inferred from the top-level documentation. |
| Desktop work in progress | PyQt6 / QWebChannel + Three.js visualization was developed locally. It is not provided as an unpacked runnable `v4/` directory at the reviewed public commit. |

The duplicate definitions and nested repository layout are outstanding release-cleanup issues. The next release should choose one authoritative model implementation before updating its version claims and packaging.

## Quick start

The current public code is inside the nested `breathing-stone-brain/` directory, so run commands from there, not the outer checkout root.

```bash
git clone https://github.com/peiyigu97-ops/breathing-stone-brain.git
cd breathing-stone-brain/breathing-stone-brain
python -m pip install numpy
python -c "from HumanBrainDT import HumanBrain; b=HumanBrain(); s=b.stimulate('deep pressure', steps=200); print(s.dominant_region, s.total_spikes)"
```

This is a minimal headless smoke test using the same model API as the result figure. It uses synthetic text, not a connected device. The matching local model sources were executed successfully; installation from a fresh remote clone has not been rerun.

To try the browser viewer, install the listed viewer dependencies and launch on the loopback interface:

```bash
python -m pip install fastapi "uvicorn[standard]" websockets numpy
python -m uvicorn HumanBrainDT.viewer.server:app --host 127.0.0.1 --port 7860
```

Open <http://127.0.0.1:7860> in a browser. The entry point and package paths were checked in the public snapshot; browser launch itself has not been re-tested in this review. Explore with sample inputs only. The app also has data/log routes, so do not expose it on a public network or use it with personal records.

The `stone_bridge.py` module contains a synthetic demo and serial/BLE integration scaffolding. See its source and `jetson_requirements.txt` for implementation details. Use only synthetic data for a software demonstration until the actual device, logging behavior and safety limits have been independently tested.

## Repository map

| Public source | Role |
| --- | --- |
| [HumanBrainDT/brain.py](breathing-stone-brain/HumanBrainDT/brain.py) | Text-to-channel parser and top-level model |
| [HumanBrainDT/core/lif_engine.py](breathing-stone-brain/HumanBrainDT/core/lif_engine.py) | LIF simulation, routing and state calculations |
| [HumanBrainDT/regions/builder.py](breathing-stone-brain/HumanBrainDT/regions/builder.py) | Region populations and connectivity templates |
| [HumanBrainDT/viewer/server.py](breathing-stone-brain/HumanBrainDT/viewer/server.py) | Local FastAPI / WebSocket viewer |
| [stone_bridge.py](breathing-stone-brain/stone_bridge.py) | Sensor mapping and feedback-parameter interface |
| [Acknowledgments](ACKNOWLEDGMENTS.md) / [Changelog](CHANGELOG.md) | Research references and development history |

## Research limitations and next steps

- Clean up the duplicated model declarations and consolidate root/nested packaging into a clearly versioned release.
- Independently verify the hardware assembly, electrical and thermal safety, firmware interface and physical feedback behavior.
- Audit and separate any existing session logs, raw biosignal-like data, participant records and development artifacts before publishing additional data.
- Treat modeled HRV/cortisol/anxiety or feedback scores as simulation variables rather than measured physiology.
- Evaluate the experimental protocol separately; no efficacy claim is made by this README or these figures.

## Attribution

This research extends the approach of upstream [CHIMERA](https://github.com/caparison1234/chimera), which uses the *Drosophila* larval connectome. See Winding et al., [*The connectome of an insect brain*](https://doi.org/10.1126/science.add9330), *Science* (2023), and the [source acknowledgment document](ACKNOWLEDGMENTS.md) for the data, visualizer libraries and neuroscience references. HumanBrainDT is a simplified, separate region model; the fly connectome is not human-brain ground truth.

Code and third-party assets remain subject to their respective licenses. The reviewed public snapshot does not expose a standalone root `LICENSE` file; license metadata should be clarified before the next code release.
