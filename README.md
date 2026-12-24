# Fiber Pulse Simulator

**Build a pulsed fiber laser on the screen and watch the light run through it.** A construction kit for
linear lasers and rings with semiconductor optical amplifiers (BOA/SOA), long fibers, couplers, fiber Bragg
gratings (FBG), photodiodes, optical spectrum analyzers (OSA) and an oscilloscope.

![A pulse runs round a ring laser while the oscilloscope and the OSA draw what arrives](docs/images/animation.gif)

*One round trip in a ring laser with 10 m of fiber, in extreme slow motion. The followed 1550 nm pulse leaves the
amplifier (BOA); a part goes to the photodiode, the oscilloscope and the OSA, the rest runs over the circulator to its
grating and back to the amplifier.*

> **This is a beta version.** Expect errors, and check important results against your own calculation or measurement.
> All results are simulated, not measured. Found a mistake or something that looks wrong? Reports are very welcome as a
> [GitHub issue](https://github.com/SamOne25/fiber-pulse-simulator/issues).
>
> **No nonlinear effects in the fiber so far** (no Kerr effect, self- or cross-phase modulation, four-wave mixing, Raman
> or Brillouin scattering). Included are loss and group velocity dispersion, which are linear effects, and the
> gain saturation of the amplifier.

## Origin

The idea came up at the Pontifical Catholic University of Rio de Janeiro (PUC-Rio), as part of the author's master's
thesis. In the lab you see only what arrives at the photodiode and
at the OSA. This program shows what happens in between: where every pulse is, how strong it is, and why one
wavelength wins. It is a private project of the author, not an official product of the university.

## What you can do with it

| Question | Where to look |
| --- | --- |
| Which drive frequency fits my cavity? | *Function generator* > *Follows the resonance*, page *Round trips* |
| Where is the pulse at this moment? | *Follow wavelength*, then *Play* |
| How strong, long and energetic is the pulse here? | Page *Pulse power*, or rest the mouse on a port |
| Which wavelength wins, and after how many round trips? | *Until steady*, page *Build-up* |
| What would a frequency scan look like? | Page *Simulate measurement* |
| Where do reflections run into the main pulse? | *Reflect mode*, page *Reflections* |
| How far have the wavelengths drifted apart by dispersion? | Click a fiber, page *Along the fiber* |
| What do the photodiode and the OSA show? | Pages *Photodiode*, *Oscilloscope* and *OSA* |

## Features

### Construction kit

![A ring laser with a grating array on the bench, the photodiode signal below](docs/images/main.png)

- **Templates** for linear lasers, rings and a single pulse through a fiber, or an empty bench.
- **Parts**: amplifier (BOA/SOA), mirror, fiber and fiber spool, coupler, circulator, isolator, polarization
  controller, connector, single gratings and grating arrays, band-pass filter, laser source, photodiode, OSA,
  function generator and oscilloscope. Drag from port to port to connect them.
- **Known devices** of several makers with values from data sheets or product lists. The source is linked at every
  part; please check the values before you rely on them.
- **Free wavelengths**: type any wavelengths from 1200 to 1700 nm into gratings, filters and sources. The light
  between them is simulated as amplified spontaneous emission (ASE) of the amplifier.
- **Function generator** with pulse shape (also a measured one), width, edges, several pulses per period, harmonics
  and an offset from the resonance.
- **Real fibers**: lines from several reels, import of OTDR traces (`.sor` or text), temperature of every part.
- Own setups and parts are stored on your computer.

![A ring laser with a band-pass filter and the spectrum on the OSA](docs/images/ring.png)

![A linear laser between two gratings; the light leaves through the right one](docs/images/linear.png)

### Watch the light

- **Follow** one or several wavelengths round the loop, with the real length of the pulse, the time since the
  drive pulse, its peak power, and the light that leaves at couplers and gratings.
- **Speed** from 1/50× to 50×, or pulse by pulse until the steady state. *Focus* slows down only at one part;
  *Time window* plays a few nanoseconds forwards and backwards.
- **Magnifier**: rest the mouse on a photodiode, OSA, oscilloscope, fiber or grating to see it large and with
  axes, also while the animation runs.

![The magnifier over the fiber spool shows the pulses of all wavelengths](docs/images/magnifier_fiber.png)

### Pulse power

Peak power, duration (FWHM), energy and mean power of the pulse in every connection and direction. The main numbers
are also written at the amplifier and at the photodiodes.

![The page Pulse power and the magnifier at the photodiode](docs/images/magnifier.png)

### Simulated measurement

A frequency scan around the resonances of all gratings. Move the mouse over the curve to see the spectrum and the
photodiode pulse at that frequency, coloured by wavelength.

*Test a reflection at* compares the scan with and without light thrown back at one connector or coupler. It shows
where a bad connector would let the wrong wavelength win.

![Frequency scan with spectrum and photodiode pulse](docs/images/scan.png)

### Reflections and harmonics

*Reflect mode* shows all pulses that are in the line at the same time, with the reflections at connectors and
couplers. An orange ring marks places where a reflection runs together with a stronger pulse.

![Reflect mode at the fifth harmonic](docs/images/reflect.png)

### Instruments

- **Photodiode** with bandwidth, single pulse, build-up or a train of pulses.
- **OSA** with the light of this moment beside the average that a real OSA shows, and stored snapshots.
- **Oscilloscope** with the drive pulse and all photodiodes on one time axis, cable delays and cursors. *Draw live*
  draws the signals while they arrive.

## Installation

Requires Python 3.11 or newer.

```bash
git clone https://github.com/SamOne25/fiber-pulse-simulator.git
cd fiber-pulse-simulator
python -m pip install -e .
```

## Start

```bash
pulssim
```

A short guide opens at the first start; *Help* > *Guide* shows it again. There is also a
[guide in German](docs/anleitung.md).

First steps:

1. Choose *Ring laser with FBG array* in the list of templates (tab *Parts*).
2. Choose a wavelength under *Follow wavelength* and press *Play*.
3. Press *Until steady* to see how the laser builds up from noise.
4. Click a part to change its values. The simulation runs again by itself.
5. Open the page *Pulse power* for the numbers, or *Simulate measurement* for a frequency scan.

## Model and limits

Formulas and assumptions are in [docs/calculations.md](docs/calculations.md). The most important limits:

- Power only, without the optical phase: no interference, no polarization, no Rayleigh scattering.
- The fiber is linear: loss and group velocity dispersion only. Nonlinear effects such as Kerr effect, Raman and
  Brillouin scattering are not included so far. The program shows a warning when the peak power in a fiber of 1 km or
  more reaches 10 mW: from there on the Kerr effect can make the line wider and the real power lower.
- The gain of the amplifier is homogeneous and comes from data sheet values at 900 mA. Gain, saturation and
  carrier lifetime at your pulse current are free parameters: fit them to your own measurement before you rely on
  absolute powers.
- Values of the fiber types, temperature coefficients and connector losses are typical values.

## Own start values

`local_setup.json` in the program folder can hold your own wavelengths, losses and fiber lengths for the
templates (format: see [`pulssim/local.py`](pulssim/local.py)). This file, `my_setups/` and `my_parts.json` are in
`.gitignore`.

## Development

```bash
python -m pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
```

The program was written with the help of an AI assistant (Claude).

## License

[PolyForm Noncommercial 1.0.0](LICENSE): free for personal use, research, teaching and non-profit
organisations; any commercial use, including selling the software, is not permitted without a separate licence
from the authors.
